"""MiniMax H3 Image: the PDD heads, its sigma grid and canvas, and the driver's plumbing around the packed sequence,
checked with stand-in models on the CPU. The real-weights checks need the 37 GB of model files and are run by hand.

    .venv/bin/python -m pytest tests/test_minimax_h3_image.py -v
"""

import pytest
import torch
from PIL import Image

from dainamo.engine.families import get_family
from dainamo.engine.families.minimax_h3 import packing as P
from dainamo.engine.families.minimax_h3.driver import MinimaxH3Driver
from dainamo.engine.families.minimax_h3.transformer import (
    MiniMaxH3FinalLayer, MiniMaxH3Transformer, MiniMaxH3TransformerParams,
)
from dainamo.engine.families.minimax_h3_image import driver as D
from dainamo.engine.families.minimax_h3_image.driver import MinimaxH3ImageDriver

CPU = torch.device("cpu")


def driver(**profile):
    return MinimaxH3ImageDriver({"sample_canvas": False, **profile}, CPU)


class Recorder(torch.nn.Module):
    """Stands in for the DiT: records its inputs (the PDD weights too) and predicts zeros."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, **kw):
        self.calls.append({k: tuple(x.clone() for x in v) if isinstance(v, tuple) else v.detach().clone()
                           for k, v in kw.items()})
        return torch.zeros_like(kw["hidden_states"]), kw["audio_hidden_states"][:, :0]


def text_cond(n=7, vision=0):
    tags = torch.cat([torch.zeros(vision, dtype=torch.long), torch.ones(n, dtype=torch.long)])
    return {"embeds": torch.randn(n + vision, 5120).bfloat16(), "tags": tags}


def sigmas_of(t: torch.Tensor) -> set[int]:
    """Which of the six training sigmas the draws ``t`` are (each must be one, to float32 precision)."""
    k = (t.double().view(-1, 1) - torch.tensor(D.TRAIN_SIGMAS, dtype=torch.float64)).abs().argmin(1)
    assert torch.allclose(t.double(), torch.tensor(D.TRAIN_SIGMAS, dtype=torch.float64)[k], atol=1e-6)
    return set(k.tolist())


def image_payload(h=4, w=6, refs=()):
    p = {"video": torch.randn(24, 1, h, w), "frames": 1}
    if refs:
        p["refs"] = [torch.randn(24, 1, rh, rw) for rh, rw in refs]
    return p


# --- the sigma grid and the PDD heads ------------------------------------------------------------------------------

def test_a_training_sigma_trains_its_own_head_beside_the_full_head():
    for k, s in enumerate(D.TRAIN_SIGMAS):
        w = P.build_pdd_grid_weights([s], D.SIGMAS)[0]
        want = torch.zeros(6)
        want[0] = 1.0
        want[k] = 1.0  # head 0 is the full head; the first interval is it alone
        assert torch.equal(w, want), (k, w)
    # a sigma between grid points uses the interval it's in
    assert P.pdd_grid_span(D.SIGMAS, 0.6) == (3, 4)


def test_a_sampling_step_blends_the_heads_it_spans_by_their_share_of_its_drop():
    w = P.build_pdd_grid_weights([D.SIGMAS[1]], D.SIGMAS, [D.SIGMAS[3]])[0]
    d1, d2 = D.SIGMAS[1] - D.SIGMAS[2], D.SIGMAS[2] - D.SIGMAS[3]
    assert torch.allclose(w, torch.tensor([1.0, d1 / (d1 + d2), d2 / (d1 + d2), 0, 0, 0]))
    # one interval: that head at 1
    w = P.build_pdd_grid_weights([D.SIGMAS[4]], D.SIGMAS, [D.SIGMAS[5]])[0]
    assert torch.equal(w, torch.tensor([1.0, 0, 0, 0, 1.0, 0]))


def test_six_steps_run_the_grid_itself_and_other_counts_read_it_evenly():
    assert torch.allclose(P.resample_sigma_grid(D.SIGMAS, 6), torch.tensor(D.SIGMAS))
    three = P.resample_sigma_grid(D.SIGMAS, 3)
    assert torch.allclose(three, torch.tensor([D.SIGMAS[0], D.SIGMAS[2], D.SIGMAS[4], 0.0]))
    twelve = P.resample_sigma_grid(D.SIGMAS, 12)
    assert len(twelve) == 13 and torch.allclose(twelve[1], torch.tensor((D.SIGMAS[0] + D.SIGMAS[1]) / 2))


def test_small_images_are_generated_on_a_4mp_canvas_of_their_shape():
    assert P.generation_canvas(1024, 1024, D.MIN_GENERATION_AREA) == (2048, 2048)
    assert P.generation_canvas(4096, 4096, D.MIN_GENERATION_AREA) == (4096, 4096)
    w, h = P.generation_canvas(1344, 768, D.MIN_GENERATION_AREA)
    assert w * h >= 2048 * 2048 * 0.98 and w % 32 == 0 and h % 32 == 0 and abs(w / h - 1344 / 768) < 0.03
    assert P.generation_canvas(1000, 600, 1) == (992, 608)  # off: only snapped to 32
    on, off = driver(sample_canvas=True), driver()
    assert on.canvas(512, 512) == (2048, 2048) and off.canvas(512, 512) == (512, 512)
    assert MinimaxH3ImageDriver({}, CPU).canvas(512, 512) == (2048, 2048)  # on by default


def test_references_keep_their_own_size_inside_1024_to_2048():
    assert P.bound_short_edge_size(512, 768, 1024, 2048) == (1536, 1024)  # (height, width): scaled up
    assert P.bound_short_edge_size(4000, 3000, 1024, 2048) == (2048, 2720)  # scaled down
    assert P.bound_short_edge_size(1600, 1200, 1024, 2048) == (1216, 1600)  # kept (snapped to 32)
    img = Image.new("RGB", (3000, 2000))
    assert D.vision_copy(img).size == (1536, 1024) and D.vae_copy(img).size == (3008, 1984)  # 62.5 rows round to even


# --- the transformer ------------------------------------------------------------------------------------------------

def test_the_checkpoint_shapes_say_pdd_heads_and_no_audio():
    shapes = {"blocks.0.attn.qkv_proj.weight": [21504, 5376], "blocks.49.mlp.fc2.weight": [5376, 14336],
              "adaln_t_table": [1001, 8], "final_layer.video_out.weight": [576, 5376]}
    p = MiniMaxH3Transformer.config_from_shapes(shapes)
    assert (p.pdd_steps, p.audio_enabled, p.num_layers) == (6, False, 50)
    video = MiniMaxH3Transformer.config_from_shapes({**shapes, "final_layer.video_out.weight": [96, 5376],
                                                     "audio_patch_proj.weight": [5376, 32]})
    assert (video.pdd_steps, video.audio_enabled) == (1, True)


def test_the_final_layer_blends_its_heads_and_has_no_audio_rows():
    p = MiniMaxH3TransformerParams(hidden_size=16, time_embed_dim=8, adaln_t_table_size=11, pdd_steps=3,
                                   audio_enabled=False)
    layer = MiniMaxH3FinalLayer(p)
    assert layer.audio_out is None and layer.video_out.out_features == 96 * 3
    x, temb = torch.randn(2, 5, 16), torch.randn(1, 8)
    idx = torch.zeros(2, 5, dtype=torch.long)
    w = torch.tensor([[1.0, 0.5, 0.5], [1.0, 0.0, 1.0]])
    video, audio = layer(x, temb, idx, torch.tensor([1, 3]), torch.tensor([], dtype=torch.long), (w, w))
    assert video.shape == (2, 2, 96) and audio.shape == (2, 0, 32)
    with pytest.raises(ValueError):
        layer(x, temb, idx, torch.tensor([1, 3]), torch.tensor([], dtype=torch.long))
    # by hand: every head over the rows, weighted
    shift, scale = layer.adaln_proj(temb)
    h = layer.norm(x) * (1 + scale[idx]) + shift[idx]
    heads = layer.video_out(h[:, [1, 3]]).view(2, 2, 3, 96)
    assert torch.allclose(video, (heads * w[:, None, :, None]).sum(2), atol=1e-5)


# --- training ---------------------------------------------------------------------------------------------------

def test_each_step_trains_one_of_the_six_sigmas_through_its_head():
    d = driver()
    m = Recorder()
    torch.manual_seed(0)
    d.training_loss(m, [image_payload() for _ in range(64)], [{"text": text_cond()}] * 64, {})
    call = m.calls[0]
    sv = 1 - call["row_timesteps"][:, call["video_indices"][0]]
    assert sigmas_of(sv) == set(range(6))  # each of the six, and nothing else
    wv, wa = call["pdd_weights"]
    assert torch.equal(wv, P.build_pdd_grid_weights(sv.tolist(), D.SIGMAS)) and torch.equal(wv, wa)
    assert call["audio_hidden_states"].shape[1] == 0  # no audio stream
    assert call["hidden_states"].shape[1] == 2 * 3  # the target's rows only


def test_the_noise_range_picks_which_heads_train():
    d = driver()
    assert sigmas_of(d.timesteps(256, None, {"timestep_min": 0.5, "timestep_max": 0.9})) == {2, 3, 4}
    assert sigmas_of(d.timesteps(256, None, {})) == set(range(6))
    with pytest.raises(ValueError, match="none is in the noise range"):
        d.timesteps(4, None, {"timestep_min": 0.1, "timestep_max": 0.2})


def test_the_clean_end_share_puts_that_many_steps_on_the_last_level():
    said = []
    d = driver()
    d.log = said.append
    torch.manual_seed(0)
    n = 20_000
    t = d.timesteps(n, None, {"clean_share": 75})
    last = (t == D.TRAIN_SIGMAS[-1]).float().mean().item()
    assert abs(last - 0.75) < 0.015 and sigmas_of(t) == set(range(6))
    # the rest evenly over the five above
    for s in D.TRAIN_SIGMAS[:-1]:
        assert abs((t == s).float().mean().item() - 0.05) < 0.01
    assert len(said) == 1 and "75%" in said[0]
    d.timesteps(64, None, {"clean_share": 75})
    assert len(said) == 1  # said once
    # 0: the model's own, 1 in 6
    t = d.timesteps(n, None, {"clean_share": 0})
    assert abs((t == D.TRAIN_SIGMAS[-1]).float().mean().item() - 1 / 6) < 0.015
    # a noise range without the last level, or with only it, leaves nothing to share
    assert sigmas_of(d.timesteps(256, None, {"clean_share": 75, "timestep_min": 0.5})) == {0, 1, 2, 3, 4}
    assert sigmas_of(d.timesteps(64, None, {"clean_share": 75, "timestep_max": 0.3})) == {5}


def test_the_clean_end_share_and_the_recipe_defaults_pass_the_server():
    from dainamo.server.routes.jobs import checked_settings
    F = get_family("minimax_h3_image")
    assert F.info.clean_share_modes == ["pdd"] and F.info.clean_share_own == {"pdd": 16.7}
    s = checked_settings(F, {"clean_share": 60})
    assert (s["clean_share"], s["timestep_sampling"], s["optimizer"], s["learning_rate"], s["ema_enabled"],
            s["ema_decay"]) == (60.0, "pdd", "automagic3", 2.8e-4, True, 0.98)
    with pytest.raises(Exception, match="1 to 99"):
        checked_settings(F, {"clean_share": 100})


def test_edits_pack_their_references_ahead_of_the_target_at_their_own_size():
    d = driver()
    m = Recorder()
    items = [image_payload(refs=[(6, 4)]), image_payload(), image_payload(refs=[(6, 4)])]
    conds = [{"text": text_cond(), "ref": text_cond(7, vision=12)}, {"text": text_cond()},
             {"text": text_cond(), "ref": text_cond(7, vision=12)}]
    loss = d.training_loss(m, items, conds, {}, sigma=0.75)
    assert len(m.calls) == 2  # the two edits together, then the text-to-image item
    edit, t2i = m.calls
    assert edit["hidden_states"].shape[:2] == (2, 3 * 2 + 2 * 3)  # a 6x4 reference's rows, then the target's
    assert edit["encoder_hidden_states"].shape[1] == 19 and t2i["encoder_hidden_states"].shape[1] == 7
    rt = edit["row_timesteps"][0][edit["video_indices"]]
    assert torch.allclose(rt[:6], torch.tensor(P.KEYFRAME_NOISE_AUG_T)) and torch.allclose(rt[6:], torch.tensor(0.25))
    assert torch.equal(edit["pdd_weights"][0], torch.tensor([[1.0, 0, 0, 1, 0, 0]] * 2))
    assert 1.5 < loss.item() < 2.5  # zero prediction: E[(x0 - noise)^2]


def test_masks_weight_the_loss():
    d = driver()
    p = image_payload()
    p["mask"] = torch.zeros(4, 6, dtype=torch.float16)
    p["mask"][:, :3] = 1
    g = lambda: torch.Generator().manual_seed(0)
    plain = d.training_loss(Recorder(), [p], [{"text": text_cond()}], {}, sigma=0.5, generator=g())
    masked = d.training_loss(Recorder(), [p], [{"text": text_cond()}], {"masked_loss": True, "mask_min_weight": 0},
                             sigma=0.5, generator=g())
    assert not torch.isclose(plain, masked)


# --- sampling ---------------------------------------------------------------------------------------------------

class Oracle(torch.nn.Module):
    """Predicts the exact velocity toward fixed clean target rows, reading sigma from the row times."""

    def __init__(self, x0):
        super().__init__()
        self.x0, self.weights = x0, []

    def forward(self, hidden_states, row_timesteps, video_indices, pdd_weights, audio_hidden_states, **kw):
        self.weights.append(pdd_weights[0])
        n = self.x0.shape[1]
        sv = 1 - row_timesteps[0, video_indices[-1]]
        target = hidden_states[:, -n:].float()
        v = torch.zeros_like(hidden_states, dtype=torch.float32)
        v[:, -n:] = (self.x0 - target) / sv
        return v, audio_hidden_states[:, :0]


def test_sampler_runs_the_grid_blending_one_head_a_step_and_lands_on_the_clean_latent():
    d = driver()
    d.dtype = torch.float32
    x0 = torch.randn(1, 2 * 3, 96)
    m = Oracle(x0)
    out = d.sample(m, text_cond(), None, 96, 64, 6, 1, 3)
    assert torch.allclose(P.patchify_video_latents(out["video"]), x0, atol=1e-4)
    assert out["size"] == (96, 64) and out["video"].shape == (1, 24, 1, 4, 6)
    assert len(m.weights) == 6
    for k, w in enumerate(m.weights):
        want = torch.zeros(1, 6)
        want[0, 0] = want[0, k] = 1.0
        assert torch.equal(w, want), k


def test_an_edit_sample_packs_its_references(tmp_path):
    d = driver()
    d.video_vae = object()  # the encode is stubbed
    d._encode_keyframe = lambda px: torch.randn(1, 24, 1, px.shape[-2] // 16, px.shape[-1] // 16)
    paths = []
    for i, size in enumerate([(1024, 1024), (512, 1024)]):
        Image.new("RGB", size).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    prompt, vision = d.sample_condition({"prompt": "<Picture 1> in <Picture 2>", "images": paths})
    assert [v.size for v in vision] == [(1024, 1024), (1024, 2048)]  # short edge 1024 for Qwen
    m = Recorder()
    d.sample(m, text_cond(), None, 64, 64, 2, 1, 7, images=paths)
    refs = 32 * 32 + 32 * 64  # 1024x1024 and 1024x2048 at 32 px a row
    assert m.calls[0]["hidden_states"].shape[1] == refs + 2 * 2
    with pytest.raises(ValueError):
        d.sample(m, text_cond(), None, 64, 64, 2, 1, 7, init=torch.zeros(1))


def test_a_canvas_sample_is_resized_back_to_the_size_asked():
    d = driver()

    class VAE:
        @staticmethod
        def decode(z):
            return torch.zeros(1, 3, 1, z.shape[-2] * 16, z.shape[-1] * 16)

    d.video_vae = VAE()
    [img] = d.to_media({"video": torch.zeros(1, 24, 1, 128, 128), "size": (1024, 768)})
    assert img.size == (1024, 768)


# --- the family ---------------------------------------------------------------------------------------------------

def test_the_family_is_an_image_family_with_its_own_files():
    F = get_family("minimax_h3_image")
    assert F is MinimaxH3ImageDriver and F.info.media == ["image"] and not F.supports_samplers
    assert [m[0] for m in F.info.timestep_modes] == ["pdd"] and F.info.training_defaults["timestep_sampling"] == "pdd"
    assert {w.id for w in F.info.workflows} == {"t2i", "edit"} and F.info.sources and not F.info.refmods
    assert F.snap_frames is None and F.latent_frames is None and F.caption_tokens == 4096
    assert "MiniMax-H3-Image Community License" in F.lora_metadata["license_notice"]
    dit = {"blocks.0.attn.qkv_proj.weight": ("I8", (21504, 5376)),
           "final_layer.video_out.weight": ("F32", (576, 5376))}
    h3_dit = {**dit, "final_layer.video_out.weight": ("F32", (96, 5376)), "audio_patch_proj.weight": ("F32", (5376, 32))}
    assert F.matches("diffusion_model", dit) and not F.matches("diffusion_model", h3_dit)
    assert MinimaxH3Driver.matches("diffusion_model", h3_dit) and not MinimaxH3Driver.matches("diffusion_model", dit)
    vae = {"decoder.x_embedder.weight": ("F16", (1024, 24)), "encoder.conv_in.weight": ("F16", (128, 3, 3, 3, 3))}
    video_vae = {**vae, "decoder.x_embedder.weight": ("F32", (2048, 24))}
    assert F.matches("vae", vae) and not F.matches("vae", video_vae)
    assert MinimaxH3Driver.matches("vae", video_vae) and not MinimaxH3Driver.matches("vae", vae)
    # every download is a file Dainamo reads, with its hash
    assert all(dl.sha256 and "w4a8" not in dl.path and "gptq" not in dl.path for dl in F.downloads)


def test_a_profile_without_the_training_adapter_is_warned():
    out = MinimaxH3ImageDriver.validate_profile({})
    assert any(o["field"] == "training_adapter" and o["level"] == "warning" for o in out)
    out = MinimaxH3ImageDriver.validate_profile({"training_adapter": "/nowhere/adapter.safetensors"})
    assert not any(o["field"] == "training_adapter" and o["level"] == "warning" for o in out)


def test_references_add_their_vae_and_vision_tokens_to_the_projection():
    F = MinimaxH3ImageDriver
    assert F.sequence_tokens(1024, 1024) == 32 * 32 + 512
    assert F.reference_tokens(1024, 1024) == 32 * 32 * 2  # VAE copy and vision copy, both 1024 px
    assert F.reference_tokens(4096, 4096) == 64 * 64 + 32 * 32  # the VAE copy capped at 2048
