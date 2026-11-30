"""MOSS-Image: parity with OpenMOSS's reference code and the report's training distribution.

The parity tests import ``pipeline_moss_image.py`` straight from the Hugging Face cache (downloaded
once, ~25 kB) and are skipped when it can't be fetched.

    .venv/bin/python -m pytest tests/test_moss.py -v
"""

import importlib.util
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from dainamo.engine import comfy_io
from dainamo.engine.families.moss_image.driver import (
    PRETRAIN_CUTOFF, PRETRAIN_MU, PRETRAIN_S, PRETRAIN_UNIFORM, T_TRAIN, pack_latents, pretrain_sigmas,
    sampling_sigmas, unpack_latents,
)
from dainamo.engine.families.moss_image.model import MossConfig, MossImageDiT
from dainamo.engine.lora import AdapterStack, LoRANetwork


@pytest.fixture(scope="module")
def reference():
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("OpenMOSS-Team/MOSS-Image-SFT", "pipeline_moss_image.py")
        spec = importlib.util.spec_from_file_location("pipeline_moss_image", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception as e:  # offline, or the reference needs something we don't have
        pytest.skip(f"reference pipeline unavailable: {e}")


SMALL = dict(dim=256, ffn_dim=512, num_heads=4, num_layers=3, text_dim=96, freq_dim=64, latent_channels=128)


def _ours_from_reference(ref_model) -> MossImageDiT:
    """Same weights, with the reference's separate q/k/v fused into proj.qkv = [q; k; v]."""
    sd = dict(ref_model.state_dict())
    sd.pop("rope.bands")
    for i in range(SMALL["num_layers"]):
        p = f"layers.{i}.proj."
        sd[p + "qkv.weight"] = torch.cat([sd.pop(p + n + ".weight") for n in ("q", "k", "v")])
    ours = MossImageDiT(MossConfig(**SMALL))
    ours.compute_dtype = torch.float32
    ours.load_state_dict(sd, strict=True)
    return ours


def _rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def test_dit_matches_reference(reference):
    torch.manual_seed(0)
    ref = reference.MOSSImageTransformer(**SMALL).float().eval()  # default (random) init, nothing zeroed
    ours = _ours_from_reference(ref).eval()
    x = torch.randn(2, 128, 6, 4)
    t = torch.tensor([970.0, 120.0])
    texts = [torch.randn(7, SMALL["text_dim"]), torch.randn(3, SMALL["text_dim"])]
    mask = torch.zeros(2, 7, dtype=torch.bool)
    mask[0, :7], mask[1, :3] = True, True
    padded = torch.zeros(2, 7, SMALL["text_dim"])
    padded[0], padded[1, :3] = texts[0], texts[1]
    with torch.no_grad():
        expected = ref(x, t, padded, mask).sample
        assert _rel(ours(x, t, texts), expected) < 1e-5
        # skipping blocks (the negative branch's uncond skip) matches too
        skipped = ref(x, t, padded, mask, skip_layers=[1]).sample
        assert _rel(ours(x, t, texts, skip_layers=frozenset({1})), skipped) < 1e-5
        assert _rel(skipped, expected) > 1e-2  # and skipping actually changes the output
        # negative control: the comparison is sensitive to the fused q/k/v order
        w = ours.layers[0].proj["qkv"].weight
        d = SMALL["dim"]
        w.data = torch.cat([w[d : 2 * d], w[:d], w[2 * d :]])
        assert _rel(ours(x, t, texts), expected) > 1e-3


@pytest.mark.parametrize("steps", [8, 30, 50])
def test_sampling_sigmas_match_reference_scheduler(reference, steps):
    sched = reference.MOSSImageScheduler()
    sched.set_timesteps(steps)
    assert torch.allclose(sampling_sigmas(steps, 5.0), sched.sigmas.float(), atol=1e-7)
    assert torch.allclose(sampling_sigmas(steps, 5.0)[:-1] * T_TRAIN, sched.timesteps.float(), atol=1e-3)


def test_pretrain_sigmas_follow_report_eq4():
    """Empirical frequencies of the 1000 grid points vs p_j from the report's eq. (4)."""
    n = 2_000_000
    g = torch.Generator().manual_seed(0)
    s = pretrain_sigmas(n, g)
    j = torch.round(s * T_TRAIN).long()
    assert j.min() >= 1 and j.max() <= T_TRAIN
    assert torch.allclose(s, j.double() / T_TRAIN)
    counts = torch.bincount(j, minlength=T_TRAIN + 1)[1:].double()

    def F(x):
        return 1 - 0.5 * math.erfc(-((math.log((1 - x) / x) - PRETRAIN_MU) / PRETRAIN_S) / math.sqrt(2))

    a, rho = PRETRAIN_CUTOFF, PRETRAIN_UNIFORM
    Fa = F(a)
    edges = [0.0] + [F(a * k / T_TRAIN) for k in range(1, T_TRAIN + 1)]
    p = torch.tensor([(1 - rho) * (edges[k] - edges[k - 1]) / Fa + rho / T_TRAIN for k in range(1, T_TRAIN + 1)],
                     dtype=torch.float64)
    assert abs(p.sum().item() - 1) < 1e-9
    # compare in 20 coarse bins (each ~100k samples) to keep sampling noise small
    emp, exp = counts.view(20, 50).sum(1) / n, p.view(20, 50).sum(1)
    assert (emp - exp).abs().max().item() < 2e-3, (emp, exp)


def test_pack_unpack_inverse():
    z = torch.randn(2, 32, 8, 12)
    assert torch.equal(unpack_latents(pack_latents(z)), z)
    packed = pack_latents(z)
    # channel = c * 4 + 2 * dy + dx at pixel (2h + dy, 2w + dx)
    assert packed[0, 3 * 4 + 2 * 1 + 0, 2, 5] == z[0, 3, 2 * 2 + 1, 2 * 5 + 0]


def test_lora_on_fused_qkv_and_comfy_hints_skipped(tmp_path):
    torch.manual_seed(0)
    model = MossImageDiT(MossConfig(**SMALL))
    sd = {k: v for k, v in model.state_dict().items()}
    sd["rope.bands"] = torch.zeros(SMALL["dim"] // SMALL["num_heads"] // 8)  # present in ComfyUI files
    for i in range(SMALL["num_layers"]):
        sd[f"layers.{i}.comfy_attention.config"] = torch.tensor(list(json.dumps({"attention": "x"}).encode()),
                                                                dtype=torch.uint8)
    path = str(tmp_path / "moss.safetensors")
    save_file(sd, path)
    loaded = comfy_io.load_state_dict(path)
    assert not any(k.endswith("comfy_attention.config") for k in loaded.tensors)
    assert "rope.bands" in loaded.tensors  # the driver drops it; RoPE bands are derived in fp32
    net = LoRANetwork(model, ["layers.*.proj.*"], rank=4, alpha=4)
    assert len(net.modules) == 4 * SMALL["num_layers"]
    for m in net.modules.values():
        torch.nn.init.normal_(m.lora_B.weight, std=0.01)
    model.compute_dtype = torch.float32
    model(torch.randn(1, 128, 4, 4), torch.tensor([500.0]), [torch.randn(5, SMALL["text_dim"])]).square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    keys = net.state_dict()
    assert "diffusion_model.layers.0.proj.qkv.lora_A.weight" in keys


def test_extra_layers_add_every_other_linear_of_the_dit_for_a_lora_or_a_lokr():
    """With ``extra_layers`` on, an adapter trains every Linear of the DiT, saved under the module names ComfyUI's
    MOSS-Image model has (its loader maps ``diffusion_model.<module>`` as it is); off, only the blocks'."""
    from dainamo.engine.families.moss_image.driver import MossImageDriver

    assert MossImageDriver.adapter_targets({}) == ["layers.*.proj.*"]
    assert MossImageDriver.info.extra_layers and MossImageDriver.info.to_json()["extra_layers"]["label"]
    linears = {n for n, m in MossImageDiT(MossConfig(**SMALL)).named_modules() if isinstance(m, torch.nn.Linear)}
    extra = {"text_embedder.proj", "time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_embedder",
             "video_head_modulation", "final_linear_video"} | {
        f"text_embedder.blocks.{i}.{p}" for i in range(2) for p in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down")}
    assert {n for n in linears if not n.startswith("layers.")} == extra
    for kind in ("lora", "lokr"):
        torch.manual_seed(0)
        model = MossImageDiT(MossConfig(**SMALL))
        model.compute_dtype = torch.float32
        net = LoRANetwork(model, MossImageDriver.adapter_targets({"extra_layers": True}), rank=4, alpha=4, kind=kind,
                          factor=4)
        assert set(net.modules) == linears
        for m in net.modules.values():  # as if trained: every layer changes something
            torch.nn.init.normal_(m.trainable()[1], std=0.01)
        model(torch.randn(1, 128, 4, 4), torch.tensor([500.0]), [torch.randn(5, SMALL["text_dim"])]).square().mean().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()), kind
        saved = {k.rsplit(".", 2)[0] if kind == "lora" else k.rsplit(".", 1)[0] for k in net.state_dict()
                 if not k.endswith(".alpha")}
        assert {f"diffusion_model.{n}" for n in extra} <= saved, kind
        # the Sandbox applies every layer of the file: the same output as the trained adapter's
        args = (torch.randn(1, 128, 4, 4), torch.tensor([300.0]), [torch.randn(5, SMALL["text_dim"])])
        with torch.no_grad():
            want = model(*args)
            fresh = MossImageDiT(MossConfig(**SMALL))
            fresh.load_state_dict({k.replace(".base.", "."): v for k, v in model.state_dict().items()
                                   if not any(a in k for a in (".lora_", ".lokr_"))})
            fresh.compute_dtype = torch.float32
            stack = AdapterStack(fresh, torch.device("cpu"), torch.float32)
            report = stack.set([("x", net.state_dict(dtype=torch.float32), 1.0)])
            assert report[0]["matched"] == report[0]["total"] == len(linears), kind
            assert torch.allclose(fresh(*args), want, atol=1e-5), kind


# --- the clean-end share ---------------------------------------------------------------------------------------------

def test_the_report_schedule_puts_about_11_percent_at_the_clean_end():
    from dainamo.engine.families.moss_image.driver import clean_share
    assert clean_share() == pytest.approx(0.111, abs=1e-3)


@pytest.mark.parametrize("percent", [1, 11, 40, 75, 99])
def test_a_clean_end_share_moves_the_curve_to_that_share(percent):
    """The share below sigma 0.5, measured on the grid sigmas drawn, is the one asked for."""
    from dainamo.engine.families.moss_image.driver import clean_share, mu_for_clean_share
    mu = mu_for_clean_share(percent)
    assert clean_share(mu) == pytest.approx(percent / 100, abs=1e-9)
    s = pretrain_sigmas(400_000, torch.Generator().manual_seed(percent), mu)
    assert (s < 0.5).double().mean().item() == pytest.approx(percent / 100, abs=3e-3)
    assert s.min() >= 1 / T_TRAIN and s.max() <= 1  # still on the 1000-step grid
    assert torch.allclose(s * T_TRAIN, torch.round(s * T_TRAIN).double())


def test_a_clean_end_share_out_of_reach_is_refused():
    from dainamo.engine.families.moss_image.driver import mu_for_clean_share
    for percent in (0.1, 99.9):
        with pytest.raises(ValueError, match="out of reach"):
            mu_for_clean_share(percent)


def test_the_driver_draws_at_the_jobs_clean_end_share_and_logs_it_once():
    from dainamo.engine.families.moss_image.driver import MossImageDriver
    logged = []
    d = MossImageDriver({}, torch.device("cpu"), logged.append)
    torch.manual_seed(0)
    own = d.sample_timesteps(200_000, (64, 64), {"timestep_sampling": "pretrain"})
    assert (own < 0.5).float().mean().item() == pytest.approx(0.111, abs=4e-3) and not logged
    for _ in range(3):
        moved = d.sample_timesteps(200_000, (64, 64), {"timestep_sampling": "pretrain", "clean_share": 40})
    assert (moved < 0.5).float().mean().item() == pytest.approx(0.40, abs=4e-3)
    assert len(logged) == 1 and "40%" in logged[0]
    # the other modes don't take one
    assert MossImageDriver.info.clean_share_modes == ["pretrain"]


def test_clean_share_settings_are_checked_only_where_the_mode_takes_one():
    from fastapi import HTTPException
    from dainamo.server.validation import check_clean_share
    s = {"timestep_sampling": "pretrain", "clean_share": "40"}
    check_clean_share(s, ["pretrain"])
    assert s["clean_share"] == 40.0
    for bad in (0.5, 100, "x", float("nan")):
        with pytest.raises(HTTPException):
            check_clean_share({"timestep_sampling": "pretrain", "clean_share": bad}, ["pretrain"])
    hidden = {"timestep_sampling": "uniform", "clean_share": 500}  # New job hides it: it can't block the job
    check_clean_share(hidden, ["pretrain"])
    assert hidden["clean_share"] == 0.0
    off = {"timestep_sampling": "pretrain", "clean_share": 0}
    check_clean_share(off, ["pretrain"])
    assert off["clean_share"] == 0.0


# --- the profile: Base to train, SFT to preview, the small VAE ----------------------------------------------------

def test_base_trains_sft_previews_and_the_small_vae_is_recommended():
    from dainamo.engine.families.moss_image.driver import MossImageDriver
    recommended = {d.field: d.path for d in MossImageDriver.downloads if d.recommended}
    assert "_base_" in recommended["diffusion_model"]
    assert "_sft_" in recommended["preview_model"]
    assert recommended["vae"].endswith("flux2-vae_small.safetensors")
    assert not any("_sft_" in d.path for d in MossImageDriver.downloads if d.field == "diffusion_model")
    assert MossImageDriver.preview_field == "preview_model"
    field = next(f for f in MossImageDriver.info.profile_fields if f.key == "preview_model")
    assert not field.required


def _dit_header(path):
    from conftest import header_only_safetensors
    header_only_safetensors(path, {"layers.41.proj.ffn_down.weight": ("BF16", (3072, 8192)),
                                   "text_embedder.proj.weight": ("BF16", (3072, 4096))})
    return str(path)


def test_the_profile_warns_about_sft_to_train_and_base_or_the_same_file_to_preview(tmp_path):
    from dainamo.engine.families.moss_image.driver import MossImageDriver
    base = _dit_header(tmp_path / "moss_image_base_bf16.safetensors")
    sft = _dit_header(tmp_path / "moss_image_sft_int8_convrot.safetensors")

    def check(**profile):
        return {o["field"]: o for o in MossImageDriver.validate_profile(profile)}

    good = check(diffusion_model=base, preview_model=sft)
    assert good["diffusion_model"]["level"] == "ok" and good["preview_model"]["level"] == "ok"
    assert check(diffusion_model=sft)["diffusion_model"]["level"] == "warning"
    assert "Base" in check(diffusion_model=sft)["diffusion_model"]["message"]
    same = check(diffusion_model=base, preview_model=base)["preview_model"]
    assert same["level"] == "warning" and "own file" in same["message"]
    other_base = _dit_header(tmp_path / "moss_image_base_int8.safetensors")
    assert check(diffusion_model=base, preview_model=other_base)["preview_model"]["level"] == "warning"
    assert "preview_model" not in check(diffusion_model=base)  # optional: nothing said when it's blank


def test_the_preview_model_is_none_when_blank_or_the_diffusion_models_own_file(tmp_path):
    from dainamo.engine.families.moss_image.driver import MossImageDriver
    base = _dit_header(tmp_path / "base.safetensors")
    sft = _dit_header(tmp_path / "sft.safetensors")
    cpu = torch.device("cpu")
    assert MossImageDriver({"diffusion_model": base}, cpu).preview_model_path() == ""
    assert MossImageDriver({"diffusion_model": base, "preview_model": base}, cpu).preview_model_path() == ""
    assert MossImageDriver({"diffusion_model": base, "preview_model": sft}, cpu).preview_model_path() == sft
