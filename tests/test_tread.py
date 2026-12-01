"""TREAD token routing on MiniMax H3 clip steps (``transformer.tread_rows``, ``settings.tread``), checked with a tiny
randomly initialised MiniMaxH3Transformer on the CPU.

    .venv/bin/python -m pytest tests/test_tread.py -v
"""

import pytest
import torch

from dainamo.engine.families import get_family
from dainamo.engine.families.minimax_h3 import packing as P
from dainamo.engine.families.minimax_h3.driver import MinimaxH3Driver
from dainamo.engine.families.minimax_h3.transformer import (
    TREAD_END, TREAD_START, MiniMaxH3Transformer, MiniMaxH3TransformerParams, tread_rows,
)
from dainamo.engine.lora import LoRANetwork

CPU = torch.device("cpu")
DEPTH, ROUTED = 8, (2, 6)  # a tiny model's blocks, and the ones its clip steps route past (2-46 of H3's 50, scaled)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    p = MiniMaxH3TransformerParams(hidden_size=32, num_layers=DEPTH, token_refiner_num_layers=1, num_attention_heads=2,
                                   attention_head_dim=32, ffn_hidden_size=64, timestep_input_dim=16,
                                   time_embed_hidden_size=32, time_embed_dim=16, rope_inv_freq_len=4)
    return MiniMaxH3Transformer(p).eval()


def driver(variant="fl2va"):
    d = MinimaxH3Driver({"variant": variant}, CPU)
    d.dtype = torch.float32
    return d


class Capture(torch.nn.Module):
    """Runs the model on what the driver gives it (a routed step routes the tiny model's ``ROUTED`` blocks), keeping
    the inputs and outputs."""

    def __init__(self, model, blocks=ROUTED):
        super().__init__()
        self.model, self.blocks, self.calls, self.outs = model, blocks, [], []

    def forward(self, **kw):
        self.calls.append(dict(kw))
        if "route_rows" in kw and self.blocks is not None:
            kw["route_blocks"] = self.blocks
        out = self.model(**kw)
        self.outs.append(out)
        return out


def text_cond(n=7, vision=0):
    tags = torch.cat([torch.zeros(vision, dtype=torch.long), torch.ones(n, dtype=torch.long)])
    return {"embeds": torch.randn(n + vision, 5120).bfloat16(), "tags": tags}


def clip(frames=22, h=4, w=6, first=False, refs=0):
    p = {"video": torch.randn(24, P.video_latent_num_frames(frames), h, w), "frames": frames,
         "audio": torch.randn(P.audio_latent_num_frames(frames) * P.AUDIO_CHANNELS, 32)}
    if first:
        p["first"] = torch.randn(24, 1, h, w)
    if refs:
        p["refs"] = [torch.randn(24, 1, h, w) for _ in range(refs)]
    return p


class AlwaysLow:
    def random(self):
        return 0.0


class SubsetBlock(torch.nn.Module):
    """The reference: a block that runs each item's kept rows on their own (plain indexing, one item at a time) and
    leaves every other row as it came in."""

    def __init__(self, block, rows):
        super().__init__()
        self.block, self.rows = block, rows

    def forward(self, x, temb, adaln, rotary, mask=None):
        out = x.clone()
        cos, sin = rotary
        for b, r in enumerate(self.rows):
            m = None if mask is None else mask[b:b + 1, :, :, r]
            out[b, r] = self.block(x[b:b + 1, r], temb, adaln[b:b + 1, r], (cos[b:b + 1, r], sin[b:b + 1, r]), m)[0]
        return out


def reference(model, kw, start, end):
    """The forward with the rows outside ``kw["route_rows"]`` skipping blocks ``start``..``end - 1``: those blocks
    swapped for SubsetBlocks, and the model run without routing."""
    rows = list(kw["route_rows"])
    kw = {k: v for k, v in kw.items() if k not in ("route_rows", "route_blocks")}
    saved = [model.blocks[i] for i in range(start, end)]
    try:
        for i in range(start, end):
            model.blocks[i] = SubsetBlock(saved[i - start], rows)
        return model(**kw)
    finally:
        for i in range(start, end):
            model.blocks[i] = saved[i - start]


def routed_step(variant, payloads, conds, settings=None, **kw):
    d, m = driver(variant), tiny_model()
    cap = Capture(m)
    torch.manual_seed(1)
    loss = d.training_loss(cap, payloads, conds, {"tread": True, **(settings or {})}, sigma=0.5, **kw)
    return d, m, cap, loss


@pytest.mark.parametrize("variant", ["fl2va", "ref2va"])
def test_a_routed_clip_step_matches_its_routed_rows_skipping_the_middle_blocks(variant):
    """Two items with different prompt lengths (pad rows), audio rows, and keyframe (fl2va) or reference (ref2va)
    condition rows at their own timestep: the routed forward equals the reference to float rounding."""
    if variant == "fl2va":
        payloads = [clip(first=True), clip(first=True)]
        conds = [{"text": text_cond(5), "i2v": text_cond(5, vision=9)}, {"text": text_cond(3), "i2v": text_cond(3, vision=9)}]
        _, m, cap, _ = routed_step(variant, payloads, conds, {"i2v_probability": 1.0}, rng=AlwaysLow())
    else:
        payloads = [clip(refs=2), clip(refs=2)]
        conds = [{"text": text_cond(), "ref": text_cond(7, vision=12)}, {"text": text_cond(), "ref": text_cond(2, vision=12)}]
        _, m, cap, _ = routed_step(variant, payloads, conds)
    kw = cap.calls[0]
    assert bool((kw["token_tags"] < 0).any())  # the shorter prompt is padded
    with torch.no_grad():
        want = reference(m, kw, *ROUTED)
        got = m(**kw, route_blocks=ROUTED)
    assert torch.allclose(got[0], want[0], atol=1e-5) and torch.allclose(got[1], want[1], atol=1e-5)
    # and routing changes the result: the routed rows did skip blocks
    with torch.no_grad():
        plain = m(**{k: v for k, v in kw.items() if k != "route_rows"})
    assert not torch.allclose(got[0], plain[0], atol=1e-3)


def test_routing_past_the_last_block_rejoins_before_the_output_heads():
    """The default blocks (2 to 47) on a model shallower than 47 blocks: routed rows rejoin after its last block."""
    _, m, cap, _ = routed_step("fl2va", [clip()], [{"text": text_cond()}])
    kw = cap.calls[0]
    with torch.no_grad():
        want = reference(m, kw, TREAD_START, DEPTH)
        got = m(**kw)  # route_blocks left at (TREAD_START, TREAD_END)
    assert TREAD_END > DEPTH and torch.allclose(got[0], want[0], atol=1e-5)


def test_keeping_every_row_changes_nothing():
    """Positions, timesteps, modality rows and the attention mask go with each kept row."""
    _, m, cap, _ = routed_step("fl2va", [clip(), clip()], [{"text": text_cond(5)}, {"text": text_cond(2)}])
    kw = cap.calls[0]
    every = torch.arange(kw["token_tags"].shape[1]).expand(2, -1)
    with torch.no_grad():
        plain = m(**{k: v for k, v in kw.items() if k != "route_rows"})
        kept = m(**{**kw, "route_rows": every}, route_blocks=ROUTED)
    assert torch.allclose(plain[0], kept[0], atol=1e-6) and torch.allclose(plain[1], kept[1], atol=1e-6)


def test_only_half_of_each_items_target_video_rows_is_routed():
    p = clip(first=True)
    conds = {"text": text_cond(5), "i2v": text_cond(5, vision=9)}
    _, _, cap, _ = routed_step("fl2va", [p, clip(first=True)], [conds, conds], {"i2v_probability": 1.0},
                               rng=AlwaysLow())
    kw = cap.calls[0]
    seq = kw["token_tags"].shape[1]
    per_frame = (4 // 2) * (6 // 2)
    target = kw["video_indices"][per_frame:]  # after the keyframe's rows
    others = sorted(set(range(seq)) - set(target.tolist()))
    rows = kw["route_rows"]
    assert rows.shape == (2, len(others) + round(len(target) * 0.5))
    for r in rows:
        assert torch.equal(r, r.sort().values)
        assert set(others) <= set(r.tolist())  # text, pads, keyframe and audio rows stay
    assert not torch.equal(rows[0], rows[1])  # each item routes its own


def test_photos_validation_and_sampling_never_route():
    photo = {"video": torch.randn(24, 1, 4, 6), "frames": 1}
    _, _, cap, _ = routed_step("fl2va", [photo], [{"text": text_cond()}])
    assert "route_rows" not in cap.calls[0]
    # a validation pass (pinned noise, deterministic) and anything without gradients
    d, cap = driver(), Capture(tiny_model())
    d.training_loss(cap, [clip()], [{"text": text_cond()}], {"tread": True}, sigma=0.5, deterministic=True)
    with torch.no_grad():
        d.training_loss(cap, [clip()], [{"text": text_cond()}], {"tread": True}, sigma=0.5)
    d.training_loss(cap, [clip()], [{"text": text_cond()}], {"tread": False}, sigma=0.5)
    d.sample(cap, text_cond(), None, 96, 64, 2, 0, 7, frames=24)
    assert len(cap.calls) == 5 and not any("route_rows" in c for c in cap.calls)


@pytest.mark.parametrize("blocks", ["*", "[4-7]"])
def test_lora_gradients_flow_through_a_routed_step(blocks):
    """Every LoRA layer gets a gradient, in the routed blocks and the full ones, whichever blocks carry the LoRA."""
    d, m = driver(), tiny_model()
    m.requires_grad_(False)
    net = LoRANetwork(m, [f"blocks.{blocks}.attn.qkv_proj", f"blocks.{blocks}.mlp.fc2"], 4, 4.0)
    cap = Capture(m)
    loss = d.training_loss(cap, [clip()], [{"text": text_cond()}], {"tread": True}, sigma=0.5)
    assert "route_rows" in cap.calls[0]
    loss.backward()
    assert net.modules
    for name, mod in net.modules.items():
        assert mod.lora_B.weight.grad is not None and mod.lora_B.weight.grad.abs().sum() > 0, name


def test_the_loss_covers_every_target_row():
    """Routed or not, every target row reaches the output heads and the loss: each one's input gets a gradient."""
    _, m, cap, _ = routed_step("fl2va", [clip()], [{"text": text_cond()}])
    kw = dict(cap.calls[0])
    hs = kw.pop("hidden_states").clone().requires_grad_(True)
    video, audio = m(hidden_states=hs, **kw, route_blocks=ROUTED)
    assert video.shape[1] == hs.shape[1] and audio.shape[1] == kw["audio_hidden_states"].shape[1]
    (video.pow(2).mean() + audio.pow(2).mean()).backward()
    assert bool((hs.grad.abs().sum(-1) > 0).all())
    # and the driver's loss is over the full prediction
    v_out = cap.outs[0][0]
    assert v_out.shape[1] == cap.calls[0]["hidden_states"].shape[1]


def test_tread_rows_keeps_the_fixed_rows_and_a_share_of_the_routable_ones():
    routable = torch.arange(10, 30)
    rows = tread_rows(40, routable, 3, keep=0.25, generator=torch.Generator().manual_seed(0))
    assert rows.shape == (3, 20 + 5)
    for r in rows:
        assert set(range(10)) | set(range(30, 40)) <= set(r.tolist()) and len(set(r.tolist())) == 25


def test_the_setting_is_on_by_default_for_minimax_h3_only():
    from dainamo.server.routes.jobs import checked_settings
    h3, image = get_family("minimax_h3"), get_family("minimax_h3_image")
    assert h3.info.tread and h3.info.to_json()["tread"] and not image.info.tread
    assert checked_settings(h3, {})["tread"] is True
    assert checked_settings(h3, {"tread": False})["tread"] is False
    assert checked_settings(image, {"tread": True})["tread"] is False
    # an edit of a job from before the setting keeps training without it
    assert checked_settings(h3, {}, {"settings": {"rank": 32}})["tread"] is False
    assert checked_settings(h3, {"tread": True}, {"settings": {"rank": 32}})["tread"] is True


def test_gradient_checkpointing_gives_a_routed_step_the_same_gradients():
    _, m, cap, _ = routed_step("fl2va", [clip(), clip()], [{"text": text_cond(5)}, {"text": text_cond(2)}])
    kw = cap.calls[0]
    m.requires_grad_(False)
    net = LoRANetwork(m, ["blocks.*.mlp.fc2"], 4, 4.0)
    grads = []
    for ckpt in (False, True):
        m.enable_gradient_checkpointing(ckpt)
        for mod in net.modules.values():
            mod.lora_B.weight.grad = None
        video, audio = m(**kw, route_blocks=ROUTED)
        (video.pow(2).mean() + audio.pow(2).mean()).backward()
        grads.append(torch.cat([mod.lora_B.weight.grad.flatten() for mod in net.modules.values()]))
    assert grads[0].abs().sum() > 0 and torch.allclose(grads[0], grads[1], atol=1e-6)
