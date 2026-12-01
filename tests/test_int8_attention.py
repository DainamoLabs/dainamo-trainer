"""comfy-kitchen's INT8 attention (``engine.int8_attention``): the kernel against PyTorch's SDPA on the GPU, when to
use it (renders only, never under grad or with a mask that drops tokens), the checkpoint hints that ask for it, and
MiniMax H3's attention layers switched on by them.

    .venv/bin/python -m pytest tests/test_int8_attention.py -v
"""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from dainamo.engine import comfy_io
from dainamo.engine import int8_attention as I
from dainamo.engine.families.minimax_h3.driver import MinimaxH3Driver
from dainamo.engine.families.minimax_h3.transformer import (
    MiniMaxH3Attention, MiniMaxH3Transformer, MiniMaxH3TransformerParams,
)

GPU = torch.device("cuda", torch.cuda.device_count() - 1) if torch.cuda.is_available() else None
kernel = pytest.mark.skipif(GPU is None or bool(I.unavailable_reason(GPU)),
                            reason=f"needs comfy-kitchen's INT8 kernel ({I.unavailable_reason(GPU) if GPU else 'no GPU'})")


def hint_blob(conf) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)


@pytest.fixture
def fake_kernel(monkeypatch):
    """A stand-in kernel that records its calls, on any device."""
    calls = []

    def run(q, k, v):
        calls.append(q.shape)
        return torch.full_like(q, 7.0)

    monkeypatch.setitem(I._state, "loaded", True)
    monkeypatch.setitem(I._state, "module", SimpleNamespace(int8_attention=run))
    monkeypatch.setitem(I._state, "failed", False)
    monkeypatch.setattr(I, "unavailable_reason", lambda device=None: "")
    return calls


@kernel
@pytest.mark.parametrize("seq", [1024, 4096, 6144])
def test_kernel_matches_sdpa(seq):
    """[B, H, S, D] bf16 in MiniMax H3's layout (heads split off a [B, S, H*D] projection, so strided): the INT8
    kernel lands within a few percent of SDPA, as its quantization allows."""
    torch.manual_seed(0)
    b, h, d = 1, 8, 128
    q, k, v = (torch.randn(b, seq, h, d, device=GPU, dtype=torch.bfloat16).transpose(1, 2) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v).float()
    with torch.no_grad(), I.rendering():
        out = I.attend(q, k, v)
    assert out is not None and out.shape == ref.shape and out.dtype == torch.bfloat16
    out = out.float()
    rel = ((out - ref).norm() / ref.norm()).item()
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert rel < 0.03, rel
    assert cos > 0.999, cos


def test_only_inside_a_render_without_grad(fake_kernel):
    q = k = v = torch.randn(1, 2, 16, 8)
    with torch.no_grad():
        assert I.attend(q, k, v) is None  # not a render: validation, the Validator, anything else
    with I.rendering():
        with torch.enable_grad():
            assert I.attend(q, k, v) is None  # a gradient is being taken
        with torch.no_grad():
            assert I.attend(q, k, v) is not None
            with I.rendering():
                pass
            assert I.attend(q, k, v) is not None  # a nested render leaves the outer one on
    with torch.no_grad():
        assert I.attend(q, k, v) is None
    assert len(fake_kernel) == 2


def test_not_with_a_mask_that_drops_tokens(fake_kernel):
    q = k = v = torch.randn(1, 2, 16, 8)
    drops = torch.ones(1, 1, 1, 16, dtype=torch.bool)
    drops[..., -3:] = False
    with torch.no_grad(), I.rendering():
        assert I.attend(q, k, v, drops) is None
        assert I.attend(q, k, v, torch.zeros(1, 1, 1, 16)) is None  # an additive float mask
        assert I.attend(q, k, v, torch.ones(1, 1, 1, 16, dtype=torch.bool)) is not None  # all True: no mask
    assert len(fake_kernel) == 1


def test_a_failing_kernel_falls_back_for_the_rest_of_the_run(monkeypatch, capsys):
    def broken(q, k, v):
        raise RuntimeError("boom")

    monkeypatch.setitem(I._state, "loaded", True)
    monkeypatch.setitem(I._state, "module", SimpleNamespace(int8_attention=broken))
    monkeypatch.setitem(I._state, "failed", False)
    monkeypatch.setattr(I, "unavailable_reason", lambda device=None: "")
    q = torch.randn(1, 2, 16, 8)
    with torch.no_grad(), I.rendering():
        assert I.attend(q, q, q) is None
        assert not I.active()
    assert capsys.readouterr().out.count("failed") == 1


def test_missing_package_is_named(monkeypatch):
    monkeypatch.setitem(I._state, "loaded", True)
    monkeypatch.setitem(I._state, "module", None)
    monkeypatch.setitem(I._state, "error", "comfy-kitchen isn't installed")
    assert I.unavailable_reason("cuda") == "comfy-kitchen isn't installed"
    line = I.notice(50, "cuda")
    assert "50 attention layers ask for" in line and "comfy-kitchen isn't installed" in line


def test_loader_reads_hints_and_keeps_them_out_of_the_weights(tmp_path):
    path = str(tmp_path / "dit.safetensors")
    save_file({
        "model.diffusion_model.blocks.0.attn.qkv_proj.weight": torch.zeros(6, 2),
        "model.diffusion_model.blocks.0.attn.comfy_attention.config": hint_blob([{"attention": I.HINT}]),
        "model.diffusion_model.blocks.1.attn.comfy_attention.config": hint_blob({"attention": "other"}),
        "model.diffusion_model.blocks.2.attn.comfy_attention.config": hint_blob("not a dict"),
    }, path)
    loaded = comfy_io.load_state_dict(path, strip_prefix="model.diffusion_model.")
    assert list(loaded.tensors) == ["blocks.0.attn.qkv_proj.weight"]
    assert loaded.hints == {"blocks.0.attn": {"attention": I.HINT}, "blocks.1.attn": {"attention": "other"},
                            "blocks.2.attn": {}}


def tiny_h3() -> MiniMaxH3Transformer:
    p = MiniMaxH3TransformerParams(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2,
                                   attention_head_dim=128, ffn_hidden_size=64, text_dim=32, time_embed_hidden_size=32,
                                   time_embed_dim=16, adaln_t_table_size=11, pdd_steps=1, audio_enabled=False)
    return MiniMaxH3Transformer(p)


def test_h3_hints_switch_on_the_blocks_attention_only():
    model = tiny_h3()
    logs = []
    hints = {"blocks.0.attn": {"attention": I.HINT}, "blocks.1.attn": {"attention": "other"},
             "token_refiner.blocks.0.attn": {}, "blocks.9.attn": {"attention": I.HINT}}  # no block 9: ignored
    MinimaxH3Driver.apply_runtime_hints(SimpleNamespace(log=logs.append, device=torch.device("cpu")), model, hints)
    on = sorted(n for n, m in model.named_modules() if isinstance(m, MiniMaxH3Attention) and m.int8_attention)
    assert on == ["blocks.0.attn"]
    assert len(logs) == 1 and "1 attention layer " in logs[0]
    MinimaxH3Driver.apply_runtime_hints(SimpleNamespace(log=logs.append, device=None), tiny_h3(), {})
    assert len(logs) == 1  # no hints: nothing said


def test_h3_attention_uses_the_kernel_only_when_flagged(fake_kernel):
    attn = MiniMaxH3Attention(64, 2, 32, 1e-5)
    x = torch.randn(1, 10, 64)
    with torch.no_grad(), I.rendering():
        plain = attn(x)
        attn.int8_attention = True
        flagged = attn(x)
        drops = torch.ones(1, 1, 1, 10, dtype=torch.bool)
        drops[..., -2:] = False
        masked = attn(x, attn_mask=drops)
    assert len(fake_kernel) == 1
    assert not torch.equal(plain, flagged)
    assert torch.equal(masked, attn(x, attn_mask=drops))  # the masked call ran SDPA, as outside a render


@kernel
def test_h3_forward_with_int8_attention_stays_close():
    """A small MiniMax H3 DiT on the GPU, its blocks flagged: a render's forward with the kernel against without."""
    torch.manual_seed(0)
    model = tiny_h3().to(GPU, torch.bfloat16)
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=0.05)
    from dainamo.engine.families.minimax_h3 import packing as P

    text = torch.ones(32, dtype=torch.long)
    layout = P.build_packed_sequence(text_token_tags=text, num_latent_frames=1, latent_height=64, latent_width=96,
                                     num_audio_latents=0)
    pos, tags, vid, aud, txt, _ = P.pad_layouts_to_batch([layout])
    args = dict(hidden_states=torch.randn(1, int(vid.shape[0]), 96, device=GPU),
                audio_hidden_states=torch.zeros(1, 0, 32, device=GPU),
                encoder_hidden_states=torch.randn(1, int(txt.shape[0]), 32, device=GPU),
                row_timesteps=torch.full(tuple(tags.shape), 0.5, device=GPU), token_tags=tags.to(GPU),
                position_ids=pos.to(GPU), video_indices=vid.to(GPU), audio_indices=aud.to(GPU),
                text_indices=txt.to(GPU))
    with torch.no_grad(), I.rendering():
        ref = model(**args)[0].float()
        for name, m in model.named_modules():
            if isinstance(m, MiniMaxH3Attention) and name.startswith("blocks."):
                m.int8_attention = True
        out = model(**args)[0].float()
    assert not torch.equal(out, ref)
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.02, rel
