"""Ideogram 4: the DiT and the driver's token layout against Ideogram's reference code, the text encoding, the
schedules and guidance, the latent packing, the JSON captions, and the profile's files.

The reference classes and functions below are copied from Ideogram's reference inference code
(https://github.com/ideogram-oss/ideogram4, ``src/ideogram4/modeling_ideogram4.py``, ``scheduler.py``,
``pipeline_ideogram4.py``, ``constants.py``; Copyright Ideogram, Inc., Apache License 2.0), with the model's size
made small so the tests run on a CPU. They're used only here, as the yardstick.

    .venv/bin/python -m pytest tests/test_ideogram4.py -v
"""

import json
import math
import os

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from conftest import header_only_safetensors
from dainamo.engine import comfy_io
from dainamo.engine.families.base import transformer_shapes
from dainamo.engine.families.ideogram4 import caption as C
from dainamo.engine.families.ideogram4 import driver as D
from dainamo.engine.families.ideogram4.driver import Ideogram4Driver
from dainamo.engine.families.ideogram4.model import Ideogram4Config, Ideogram4DiT
from dainamo.engine.lora import LoRANetwork

CPU = torch.device("cpu")
MODELS = "/home/william/AI_APPS/COMFY_CACHE/models"
REAL = {
    "diffusion_model": f"{MODELS}/diffusion_models/ideogram4_fp8_scaled.safetensors",
    "unconditional_model": f"{MODELS}/diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors",
    "text_encoder": f"{MODELS}/text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
    "vae": f"{MODELS}/vae/flux2-vae.safetensors",
}

# --- the reference, small (ideogram4/src/ideogram4, Apache 2.0) ----------------------------------------------------
SEQUENCE_PADDING_INDICATOR = -1
OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
IMAGE_POSITION_OFFSET = 65536
TEXT_HIDDEN = 4  # stands in for Qwen3-VL-8B's 4096
SMALL = dict(emb_dim=64, num_layers=2, num_heads=4, intermediate_size=96, adanln_dim=16, in_channels=128,
             llm_features_dim=TEXT_HIDDEN * 13, rope_theta=5_000_000, mrope_section=(2, 2, 2), norm_eps=1e-5)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class RefMRoPE(nn.Module):
    def __init__(self, head_dim, base, mrope_section):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = tuple(mrope_section)

    @torch.no_grad()
    def forward(self, position_ids):
        batch_size, seq_len, _ = position_ids.shape
        pos = position_ids.permute(2, 0, 1).to(dtype=torch.float32)
        inv_freq = self.inv_freq.to(dtype=torch.float32)[None, None, :, None].expand(3, batch_size, -1, 1)
        freqs = inv_freq @ pos.unsqueeze(2)
        freqs = freqs.transpose(2, 3)
        freqs_t = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[axis] * 3
            idx = torch.arange(offset, length, 3, device=freqs_t.device)
            freqs_t[..., idx] = freqs[axis][..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        return emb.cos(), emb.sin()


class RefRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


class RefAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, eps=1e-5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.norm_q = RefRMSNorm(self.head_dim, eps=eps)
        self.norm_k = RefRMSNorm(self.head_dim, eps=eps)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, segment_ids, cos, sin):
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.norm_q(q).transpose(1, 2)
        k = self.norm_k(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)
        attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size))


class RefMLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RefBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_heads, norm_eps, adanln_dim):
        super().__init__()
        self.attention = RefAttention(hidden_size, num_heads, eps=1e-5)
        self.feed_forward = RefMLP(hidden_size, intermediate_size)
        self.attention_norm1 = RefRMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm1 = RefRMSNorm(hidden_size, eps=norm_eps)
        self.attention_norm2 = RefRMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm2 = RefRMSNorm(hidden_size, eps=norm_eps)
        self.adaln_modulation = nn.Linear(adanln_dim, 4 * hidden_size, bias=True)

    def forward(self, x, segment_ids, cos, sin, adaln_input):
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln_input).chunk(4, dim=-1)
        gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
        attn_out = self.attention(self.attention_norm1(x) * scale_msa, segment_ids=segment_ids, cos=cos, sin=sin)
        x = x + gate_msa * self.attention_norm2(attn_out)
        return x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))


def _sinusoidal_embedding(t, dim, scale=1e4):
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class RefEmbedScalar(nn.Module):
    def __init__(self, dim, input_range):
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        x = x.to(torch.float32)
        scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal_embedding(scaled, self.dim).to(self.mlp_in.weight.dtype)
        return self.mlp_out(F.silu(self.mlp_in(emb)))


class RefFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, adanln_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adanln_dim, hidden_size, bias=True)

    def forward(self, x, c):
        return self.linear(self.norm_final(x) * (1.0 + self.adaln_modulation(F.silu(c))))


class RefTransformer(nn.Module):
    def __init__(self, c=SMALL):
        super().__init__()
        self.c = c
        self.input_proj = nn.Linear(c["in_channels"], c["emb_dim"], bias=True)
        self.llm_cond_norm = RefRMSNorm(c["llm_features_dim"], eps=1e-6)
        self.llm_cond_proj = nn.Linear(c["llm_features_dim"], c["emb_dim"], bias=True)
        self.t_embedding = RefEmbedScalar(c["emb_dim"], input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(c["emb_dim"], c["adanln_dim"], bias=True)
        self.embed_image_indicator = nn.Embedding(2, c["emb_dim"])
        self.rotary_emb = RefMRoPE(c["emb_dim"] // c["num_heads"], c["rope_theta"], c["mrope_section"])
        self.layers = nn.ModuleList([RefBlock(c["emb_dim"], c["intermediate_size"], c["num_heads"], c["norm_eps"],
                                              c["adanln_dim"]) for _ in range(c["num_layers"])])
        self.final_layer = RefFinalLayer(c["emb_dim"], c["in_channels"], c["adanln_dim"])

    def forward(self, *, llm_features, x, t, position_ids, segment_ids, indicator):
        param_dtype = self.input_proj.weight.dtype
        x, t, llm_features = x.to(param_dtype), t.to(param_dtype), llm_features.to(param_dtype)
        indicator = indicator.to(torch.long)
        llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
        output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
        llm_features = llm_features * llm_token_mask
        x = x * output_image_mask
        x = self.input_proj(x) * output_image_mask
        t_cond = self.t_embedding(t)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))
        llm_features = self.llm_cond_proj(self.llm_cond_norm(llm_features)) * llm_token_mask
        h = x + llm_features
        h = h + self.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long))
        cos, sin = self.rotary_emb(position_ids)
        cos, sin = cos.to(h.dtype), sin.to(h.dtype)
        for layer in self.layers:
            h = layer(h, segment_ids=segment_ids, cos=cos, sin=sin, adaln_input=adaln_input)
        return self.final_layer(h, c=adaln_input).to(torch.float32)


def ref_inputs(text_lengths, grid_h, grid_w):
    """``Ideogram4Pipeline._build_inputs``' position ids, segment ids and indicator for prompts of these lengths."""
    batch_size, num_image_tokens = len(text_lengths), grid_h * grid_w
    max_text_tokens = max(text_lengths)
    total = max_text_tokens + num_image_tokens
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET
    position_ids = torch.zeros(batch_size, total, 3, dtype=torch.long)
    segment_ids = torch.full((batch_size, total), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    indicator = torch.zeros(batch_size, total, dtype=torch.long)
    for b, num_text in enumerate(text_lengths):
        offset = max_text_tokens - num_text
        text_pos = torch.arange(num_text)
        position_ids[b, offset: offset + num_text] = torch.stack([text_pos, text_pos, text_pos], dim=1)
        position_ids[b, offset + num_text:] = image_pos
        indicator[b, offset: offset + num_text] = LLM_TOKEN_INDICATOR
        indicator[b, offset + num_text:] = OUTPUT_IMAGE_INDICATOR
        segment_ids[b, offset: offset + num_text + num_image_tokens] = 1
    return position_ids, segment_ids, indicator, max_text_tokens


def ref_schedule(mean, std, t, logsnr_min=-15.0, logsnr_max=18.0):
    """``LogitNormalSchedule.__call__``."""
    t = t.to(torch.float64)
    t_ = 1 - torch.special.expit(mean + std * torch.special.ndtri(t))
    t_min = 1.0 / (1 + math.exp(0.5 * logsnr_max))
    t_max = 1.0 / (1 + math.exp(0.5 * logsnr_min))
    return t_.clamp(t_min, t_max).to(torch.float32)


def ref_times(num_steps, height, width, mu, std):
    """The model times (t_val, s_val) of each step of ``Ideogram4Pipeline.__call__``'s loop, in the order it runs."""
    mean = mu + 0.5 * math.log(height * width / (512 * 512))
    intervals = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float32)
    return [(float(ref_schedule(mean, std, intervals[i + 1:i + 2])), float(ref_schedule(mean, std, intervals[i:i + 1])))
            for i in range(num_steps - 1, -1, -1)]


# --- helpers ------------------------------------------------------------------------------------------------------
def reference_model() -> RefTransformer:
    torch.manual_seed(0)
    ref = RefTransformer().eval()
    with torch.no_grad():  # nothing at its init value: norms random too
        for n, p in ref.named_parameters():
            if n.endswith("norm.weight") or "norm1" in n or "norm2" in n or n.endswith(("norm_q.weight", "norm_k.weight")):
                p.copy_(1 + 0.3 * torch.randn_like(p))
    return ref


def ours_from(ref: RefTransformer) -> Ideogram4DiT:
    c = SMALL
    ours = Ideogram4DiT(Ideogram4Config(emb_dim=c["emb_dim"], num_layers=c["num_layers"], num_heads=c["num_heads"],
                                        intermediate_size=c["intermediate_size"], adaln_dim=c["adanln_dim"],
                                        text_dim=c["llm_features_dim"], mrope_section=c["mrope_section"])).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    ours.compute_dtype = torch.float32
    return ours


def small_model() -> Ideogram4DiT:
    return ours_from(reference_model())


def rel(a, b) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def tiny_driver(profile=None) -> Ideogram4Driver:
    d = Ideogram4Driver(profile or {}, CPU, log=lambda *_: None)
    d.dtype = torch.float32
    return d


# --- the DiT ------------------------------------------------------------------------------------------------------
def test_dit_matches_the_reference_with_padded_prompts_and_unconditionally():
    """Two prompts of different lengths in one batch (the reference left-pads the shorter and masks by segment), each
    alone, and the unconditional pass over the image tokens alone."""
    ref = reference_model()
    ours = ours_from(ref)
    gh, gw, n = 3, 4, 12
    lengths = [5, 9]
    feats = [torch.randn(k, SMALL["llm_features_dim"]) for k in lengths]
    x = torch.randn(2, n, 128)
    t = torch.tensor([0.3, 0.85])
    pos, seg, ind, longest = ref_inputs(lengths, gh, gw)
    llm = torch.zeros(2, longest + n, SMALL["llm_features_dim"])
    for b, f in enumerate(feats):
        llm[b, longest - f.shape[0]: longest] = f
    xz = torch.cat([torch.zeros(2, longest, 128), x], dim=1)
    with torch.no_grad():
        expected = ref(llm_features=llm, x=xz, t=t, position_ids=pos, segment_ids=seg, indicator=ind)[:, longest:]
        texts = [ours.project_text(f) for f in feats]
        got = ours(x, t, (gh, gw), texts)
        assert got.shape == (2, n, 128) and rel(got, expected) < 1e-5
        for b in range(2):  # alone: no padding, no mask
            assert rel(ours(x[b:b + 1], t[b:b + 1], (gh, gw), texts[b:b + 1]), expected[b:b + 1]) < 1e-5
        # the unconditional pass: image tokens only, zero conditioning
        pos_u, seg_u, ind_u = pos[:, longest:], seg[:, longest:], ind[:, longest:]
        expected_u = ref(llm_features=torch.zeros(2, n, SMALL["llm_features_dim"]), x=x, t=t, position_ids=pos_u,
                         segment_ids=seg_u, indicator=ind_u)
        assert rel(ours(x, t, (gh, gw), None), expected_u) < 1e-5


def test_timesteps_are_rounded_to_the_model_dtype_as_in_the_reference():
    """The reference casts t to the model's dtype before embedding it."""
    ours = small_model()
    ours.compute_dtype = torch.bfloat16
    ours.to(torch.bfloat16)
    x = torch.randn(1, 4, 128)
    t = torch.tensor([0.123456])
    with torch.no_grad():
        a = ours(x, t, (2, 2), None)
        b = ours(x, t.to(torch.bfloat16).float(), (2, 2), None)
    assert torch.equal(a, b)


def test_lora_reaches_every_target_and_saves_comfyui_names():
    model = small_model()
    net = LoRANetwork(model, Ideogram4Driver.lora_targets, rank=4, alpha=4)
    assert len(net.modules) == 5 * SMALL["num_layers"]
    for m in net.modules.values():
        nn.init.normal_(m.lora_B.weight, std=0.01)
    d = tiny_driver()
    d.training_loss(model, [{"latent": torch.randn(128, 2, 3)}], [{"text": torch.randn(6, 64)}], {},
                    sigma=0.6).backward()
    missing = [n for n, m in net.modules.items() if m.lora_A.weight.grad is None or not m.lora_A.weight.grad.abs().sum()]
    assert not missing
    keys = net.state_dict()
    for k in ("layers.0.attention.qkv", "layers.1.attention.o", "layers.0.feed_forward.w1", "layers.1.feed_forward.w3"):
        assert f"diffusion_model.{k}.lora_A.weight" in keys


def test_gradient_checkpointing_gives_the_same_gradients():
    model = small_model()
    d = tiny_driver()
    payloads, conds = [{"latent": torch.randn(128, 2, 2)}], [{"text": torch.randn(4, 64)}]
    grads = []
    for on in (False, True):
        model.enable_gradient_checkpointing(on)
        model.zero_grad()
        d.training_loss(model, payloads, conds, {}, sigma=0.5, generator=torch.Generator().manual_seed(0)).backward()
        grads.append(model.layers[1].attention.qkv.weight.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


# --- the driver ---------------------------------------------------------------------------------------------------
class Recorder(nn.Module):
    """Records what the driver hands the model, and answers ``value``."""

    def __init__(self, value=0.0):
        super().__init__()
        self.calls = []
        self.value = value

    def forward(self, x, t, grid, texts):
        self.calls.append((x.clone(), t.clone(), grid, texts))
        return torch.full_like(x, self.value)


def test_driver_hands_the_model_its_time_and_tokens_and_negates_its_velocity():
    d = tiny_driver()
    rec = Recorder(1.0)
    noisy = torch.randn(2, 128, 3, 5)
    v = d.predict(rec, noisy, torch.tensor([0.25, 0.9]), [torch.randn(3, 64), torch.randn(7, 64)])
    x, t, grid, texts = rec.calls[0]
    assert grid == (3, 5) and torch.allclose(t, torch.tensor([0.75, 0.1]))  # model time 0 = noise
    assert torch.equal(x, noisy.flatten(2).transpose(1, 2))  # tokens row by row
    assert [tx.shape[0] for tx in texts] == [3, 7]
    assert torch.equal(v, -torch.ones_like(noisy))  # clean - noise -> noise - clean


class Oracle(nn.Module):
    """The true velocity (clean - noise, in the model's time) toward ``x0`` tokens."""

    def __init__(self, x0):
        super().__init__()
        self.x0 = x0

    def forward(self, x, t, grid, texts):
        sigma = (1 - t).view(-1, 1, 1)
        noise = (x - (1 - sigma) * self.x0) / sigma
        return self.x0 - noise


def test_sampler_lands_on_the_clean_latent_given_the_true_velocity(monkeypatch):
    x0 = torch.randn(1, 4 * 6, 128)
    d = tiny_driver()
    monkeypatch.setattr(d, "load_unconditional", lambda: Oracle(x0))
    for scheduler in ("default", "simple", "beta"):
        out = d.sample(Oracle(x0), torch.randn(5, 64), None, 96, 64, 12, 7.0, 3, scheduler=scheduler)
        assert torch.allclose(out.flatten(2).transpose(1, 2), x0, atol=1e-3), scheduler


@pytest.mark.parametrize("preset", list(D.PRESETS))
def test_sampling_schedule_and_guidance_are_the_references(preset, monkeypatch):
    """The default schedule is the reference's model times as noise levels (1 - t), and an Euler run guides at 7
    for the first steps and 3 for the preset's polish steps, as the reference's guidance schedule does."""
    steps, mu, std, polish = D.PRESETS[preset]
    w, h = 1024, 768
    d = tiny_driver({"sample_preset": preset})
    sig = d.default_sigmas(steps, w, h)
    times = ref_times(steps, h, w, mu, std)
    assert len(sig) == steps + 1 and sig[-1] == 0.0
    assert torch.allclose(torch.tensor(sig[:-1]), 1 - torch.tensor([t for t, _ in times]), atol=1e-6)
    assert abs(sig[-2] - (1 - times[-1][0])) < 1e-6  # (the reference's last step ends at 1 - t_max, not 0)
    # guidance per call: the conditional model answers 1, the unconditional 0, so the velocity is -w
    cond, uncond = Recorder(1.0), Recorder(0.0)
    monkeypatch.setattr(d, "load_unconditional", lambda: uncond)
    seen = []
    orig = d._velocity

    def spy(model, noisy, sigma, texts):
        v = orig(model, noisy, sigma, texts)
        if model is cond:
            seen.append(float(sigma[0]))
        return v
    monkeypatch.setattr(d, "_velocity", spy)
    from dainamo.engine import sampling
    vs = []
    monkeypatch.setattr(sampling, "run", lambda s, x, sigmas, velocity, cb=None: [vs.append(
        float(velocity(x, sg)[0, 0, 0, 0])) for sg in sigmas[:-1]] and x)
    d.sample(cond, torch.randn(3, 64), None, w // 8, h // 8, steps, d.cfg_scale(None), 0)
    guidance = [-v for v in vs]
    assert guidance == [D.CFG] * (steps - polish) + [D.POLISH_CFG] * polish
    assert d.cfg_scale(None) == 7.0 and d.cfg_scale("4") == 4.0 and d.sample_steps() == steps


def test_cfg_of_1_never_loads_the_unconditional_model(monkeypatch):
    d = tiny_driver()
    monkeypatch.setattr(d, "load_unconditional", lambda: pytest.fail("loaded"))
    x0 = torch.randn(1, 4, 128)
    out = d.sample(Oracle(x0), torch.randn(2, 64), None, 32, 32, 4, 1.0, 0)
    assert torch.allclose(out.flatten(2).transpose(1, 2), x0, atol=1e-3)


def test_training_noise_levels_follow_the_resolution():
    d = tiny_driver()
    torch.manual_seed(0)
    for hw, px in (((32, 32), 512), ((64, 64), 1024)):
        t = d.sample_timesteps(200000, hw, {"timestep_sampling": "logit_normal"})
        assert t.min() >= D.SIGMA_MIN and t.max() <= D.SIGMA_MAX
        median = torch.sigmoid(torch.tensor(1.0 + 0.5 * math.log(px * px / 512 ** 2))).item()
        assert abs(t.median().item() - median) < 3e-3
    u = d.sample_timesteps(20000, (64, 64), {"timestep_sampling": "uniform"})
    assert abs(u.mean().item() - 0.5) < 0.02


def test_latents_pack_in_the_references_order():
    """``pack`` is the inverse of the reference's ``_decode`` reshape (tokens (gh, gw, dy, dx, c) -> image)."""
    b, gh, gw = 2, 3, 4
    tokens = torch.randn(b, gh * gw, 128)
    z = tokens.view(b, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).contiguous().view(b, 32, gh * 2, gw * 2)
    packed = D.pack(z)
    assert torch.equal(packed.flatten(2).transpose(1, 2), tokens)
    assert torch.equal(D.unpack(packed), z)


class FakeVAE:
    def encode_raw(self, pixels):
        b, _, h, w = pixels.shape
        return torch.arange(b * 32 * (h // 8) * (w // 8), dtype=torch.float32).view(b, 32, h // 8, w // 8) / 100

    def decode_raw(self, z):
        return z


def test_latents_are_normalised_by_ideograms_statistics_and_back():
    d = tiny_driver()
    d.vae = FakeVAE()
    lat = d.encode_image(torch.zeros(1, 3, 32, 48))
    assert lat.shape == (128, 2, 3)
    raw = D.pack(FakeVAE().encode_raw(torch.zeros(1, 3, 32, 48)))[0]
    shift, scale = torch.tensor(D.LATENT_SHIFT).view(-1, 1, 1), torch.tensor(D.LATENT_SCALE).view(-1, 1, 1)
    assert torch.allclose(lat, (raw - shift) / scale)
    assert torch.allclose(d.decode_latents(lat[None]), D.unpack(raw[None]), atol=1e-5)


def test_sequence_tokens_count_image_and_text():
    assert Ideogram4Driver.sequence_tokens(1024, 768) == 64 * 48 + Ideogram4Driver.memory.text_tokens


# --- text ---------------------------------------------------------------------------------------------------------
def test_encode_prompt_reads_the_references_layers_and_projects_them(tmp_path, monkeypatch):
    """A tiny random Qwen3-VL text model of 36 layers in ComfyUI's layout: the chat template with one user turn, the
    outputs of layers 0, 3, ..., 35 (no final norm) side by side hidden-major as the reference stacks them, then the
    diffusion model's llm_cond_norm and llm_cond_proj from its file."""
    from safetensors.torch import save_file
    from transformers import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    from dainamo.engine.hf_assets import qwen3vl_8b_tokenizer_and_config

    tokenizer, real = qwen3vl_8b_tokenizer_and_config()
    assert real.text_config.hidden_size == 4096 and real.text_config.num_hidden_layers == 36
    cfg = real.text_config.to_dict()
    cfg.update(hidden_size=TEXT_HIDDEN * 2, intermediate_size=16, num_hidden_layers=36, num_attention_heads=2,
               num_key_value_heads=1, head_dim=4,
               rope_parameters={**cfg["rope_parameters"], "mrope_section": [1, 0, 1]})
    cfg = Qwen3VLTextConfig(**cfg)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    te = Qwen3VLTextModel(cfg).eval()
    te_path = str(tmp_path / "te.safetensors")
    save_file({"model." + k: v.contiguous() for k, v in te.state_dict().items()}, te_path)
    width = cfg.hidden_size * 13
    dit = {"llm_cond_norm.weight": 1 + 0.3 * torch.randn(width), "llm_cond_proj.weight": torch.randn(64, width) / 10,
           "llm_cond_proj.bias": torch.randn(64), "input_proj.weight": torch.zeros(64, 128),
           "layers.0.attention.norm_q.weight": torch.ones(16), "layers.0.feed_forward.w1.weight": torch.zeros(96, 64),
           "adaln_proj.weight": torch.zeros(16, 64)}
    dit_path = str(tmp_path / "dit.safetensors")
    save_file(dit, dit_path)

    class Config:
        text_config = cfg

    monkeypatch.setattr(D, "qwen3vl_8b_tokenizer_and_config", lambda: (tokenizer, Config))
    d = tiny_driver({"text_encoder": te_path, "diffusion_model": dit_path})
    d.load_text_encoder()
    prompt = C.dumps({"high_level_description": "A red apple, café sign.",
                      "compositional_deconstruction": {"background": "A table.", "elements": []}})
    got = d.encode_prompt(prompt)
    chat = tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                         tokenize=False, add_generation_prompt=True)
    assert chat.startswith("<|im_start|>user\n") and chat.endswith("<|im_end|>\n<|im_start|>assistant\n")
    ids = tokenizer(chat, return_tensors="pt", add_special_tokens=False)["input_ids"]
    te.norm = nn.Identity()
    with torch.no_grad():
        out = te(input_ids=ids, output_hidden_states=True, use_cache=False)
        assert len(out.hidden_states) == 37  # the embeddings, then each layer's output
        stacked = torch.stack([out.hidden_states[k + 1] for k in (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)], 0)
        feats = stacked.permute(1, 2, 3, 0).reshape(1, ids.shape[1], -1)[0]  # the reference's (B, L, H, 13) order
        expected = F.linear(F.rms_norm(feats, (width,), dit["llm_cond_norm.weight"], 1e-6),
                            dit["llm_cond_proj.weight"], dit["llm_cond_proj.bias"])
    assert got.shape == (ids.shape[1], 64) and got.dtype == torch.bfloat16
    assert rel(got.float(), expected) < 1e-2
    assert d.cache_inputs("text", {})["files"] == [te_path, dit_path]
    d.unload_text_encoder()
    assert d.text_projection is None and d.text_encoder is None


def test_a_long_caption_is_cut_before_the_template():
    from dainamo.engine.hf_assets import qwen3vl_8b_tokenizer_and_config

    d = tiny_driver()
    d.tokenizer, _ = qwen3vl_8b_tokenizer_and_config()
    short = d.tokens("an apple")
    assert len(short) - len(d.tokenizer("an apple", add_special_tokens=False)["input_ids"]) <= D.TEMPLATE_TOKENS
    long = d.tokens("a red apple " * 3000)
    end = d.tokenizer("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    assert short[-len(end):] == end
    assert len(long) <= D.MAX_TEXT_TOKENS and long[-len(end):] == end  # the template's end survives the cut


# --- captions -----------------------------------------------------------------------------------------------------
GOLDEN = {  # from the reference's docs/prompting.md
    "high_level_description": "A golden retriever riding a skateboard down a sunny sidewalk.",
    "style_description": {"aesthetics": "warm, playful, vibrant", "lighting": "bright afternoon sunlight",
                          "photo": "shallow depth of field, eye-level, 85mm lens", "medium": "photograph",
                          "color_palette": ["#F5C542", "#87CEEB", "#4A4A4A", "#FFFFFF", "#2E8B57"]},
    "compositional_deconstruction": {
        "background": "A sun-drenched suburban sidewalk lined with green hedges.",
        "elements": [
            {"type": "obj", "bbox": [200, 300, 800, 900], "desc": "A golden retriever on a red skateboard."},
            {"type": "text", "bbox": [657, 0, 755, 142], "text": "F1", "desc": "Large, stylized red logo."},
            {"type": "text", "text": "Formula 1\nWorld Championship™", "desc": "Small white sans-serif text."}]}}


def test_well_formed_captions_have_no_problems_and_stay_as_they_are():
    text = C.dumps(GOLDEN)
    assert C.problems(text) == []
    assert C.dumps(C.tidy(json.loads(text))) == text
    assert "™" in text and "\\u" not in text and ", " not in text.split('"')[0]
    assert C.is_caption(text) and not C.is_caption("A red apple") and not C.is_caption('{"a": 1}')


def test_problems_follow_the_reference_verifier():
    bad = {"style_description": {"medium": "photograph", "photo": "35mm", "aesthetics": "x", "lighting": "y",
                                 "color_palette": ["#fff"]},
           "compositional_deconstruction": {"elements": [], "background": "b"},
           "extra": 1}
    msgs = C.problems(json.dumps(bad))
    assert any("extra" in m for m in msgs)  # an unknown key
    assert any("style_description: keys in the order" in m for m in msgs)  # medium before photo
    assert any("'#fff'" in m for m in msgs)
    assert any("compositional_deconstruction: keys in the order" in m for m in msgs)
    el = {"compositional_deconstruction": {"background": "b", "elements": [
        {"type": "obj", "desc": "d", "bbox": [500, 0, 100, 1200]}, {"type": "shape", "desc": "d"},
        {"type": "text", "desc": "d", "text": "T"}]}}
    msgs = C.problems(json.dumps(el))
    assert any("y_min (500)" in m for m in msgs) and any("0-1000" in m for m in msgs)
    assert any("elements[1].type" in m for m in msgs)
    assert any("elements[2]: keys in the order type, desc, text" in m for m in msgs)  # text before desc
    assert any("\\u escapes" in m for m in C.problems(json.dumps(GOLDEN)))  # ensure_ascii=True
    assert C.problems("{not json")[0].startswith("not valid JSON")
    assert "compositional_deconstruction is missing" in C.problems('{"high_level_description": "x"}')


def test_tidy_puts_a_caption_in_the_trained_form():
    messy = {"compositional_deconstruction": {"elements": [
                 {"desc": "  A  dog ", "bbox": [800.4, 900, 200, 300], "type": "obj", "color_palette": ["#abc", "nope"]},
                 {"type": "text", "desc": "Sign", "text": "OPEN\nDAILY", "bbox": [5, 5, 5, 9]},
                 {"type": "obj", "desc": ""}],
             "background": "Street\n at night"},
             "style_description": {"art_style": "flat vector", "medium": "illustration", "lighting": "even",
                                   "aesthetics": "clean"},
             "high_level_description": "A dog.", "aspect_ratio": "1:1"}
    out = C.tidy(messy)
    assert list(out) == ["high_level_description", "style_description", "compositional_deconstruction"]
    assert list(out["style_description"]) == ["aesthetics", "lighting", "medium", "art_style"]
    cd = out["compositional_deconstruction"]
    assert list(cd) == ["background", "elements"] and cd["background"] == "Street at night"
    assert cd["elements"][0] == {"type": "obj", "bbox": [200, 300, 800, 900], "desc": "A dog",
                                 "color_palette": ["#AABBCC"]}
    assert cd["elements"][1] == {"type": "text", "text": "OPEN\nDAILY", "desc": "Sign"}  # a box with no area: dropped
    assert len(cd["elements"]) == 2  # an element with nothing in it is left out
    assert C.problems(C.dumps(out)) == []


def test_a_captioners_reply_becomes_a_caption_with_y_first_boxes():
    reply = ("Here you go:\n```json\n" + json.dumps({
        "high_level_description": "A cat on a mat.",
        "style_description": {"aesthetics": "calm", "lighting": "soft", "photo": "50mm", "medium": "photograph"},
        "compositional_deconstruction": {"background": "A room.", "elements": [
            {"type": "obj", "bbox_2d": [100, 200, 600, 900], "desc": "A grey cat."}]}}) + "\n```")
    cap = C.to_caption(reply)
    assert json.loads(cap)["compositional_deconstruction"]["elements"][0]["bbox"] == [200, 100, 900, 600]
    assert C.problems(cap) == []
    with pytest.raises(ValueError, match="isn't a JSON caption"):
        C.to_caption("A cat on a mat.")
    with pytest.raises(ValueError, match="compositional_deconstruction"):
        C.to_caption('{"high_level_description": "x"}')


def test_a_trigger_leads_the_high_level_description():
    from dainamo.engine.dataset import apply_trigger

    text = C.dumps(GOLDEN)
    out = apply_trigger(text, "sk8dog")
    c = json.loads(out)
    assert c["high_level_description"].startswith("sk8dog, A golden retriever")
    assert list(c) == list(GOLDEN) and C.problems(out) == []
    assert apply_trigger(out, "sk8dog") == out  # already there
    bare = C.dumps({"compositional_deconstruction": {"background": "b", "elements": []}})
    assert list(json.loads(apply_trigger(bare, "tok"))) == ["high_level_description", "compositional_deconstruction"]
    assert apply_trigger("A plain caption", "tok") == "tok, A plain caption"


# --- files --------------------------------------------------------------------------------------------------------
def _dit_header(path, model_type=None):
    keys = {k: ("BF16", (8, 8)) for k in Ideogram4Driver.signature_keys["diffusion_model"]}
    return header_only_safetensors(path, keys, {"model_type": model_type} if model_type else None)


def test_the_conditional_and_unconditional_files_cant_be_swapped(tmp_path):
    cond = _dit_header(tmp_path / "a.safetensors", "ideogram4_cond")
    uncond = _dit_header(tmp_path / "b.safetensors", "ideogram4_uncond")
    named = _dit_header(tmp_path / "ideogram4_unconditional_int8_convrot.safetensors")

    def check(profile):
        return {c["field"]: c for c in Ideogram4Driver.validate_profile(profile)}
    ok = check({"diffusion_model": cond, "unconditional_model": uncond})
    assert ok["diffusion_model"]["level"] == ok["unconditional_model"]["level"] == "ok"
    swapped = check({"diffusion_model": uncond, "unconditional_model": cond})
    assert swapped["diffusion_model"]["level"] == swapped["unconditional_model"]["level"] == "error"
    assert check({"diffusion_model": named})["diffusion_model"]["level"] == "error"
    assert check({"unconditional_model": named})["unconditional_model"]["level"] == "ok"


def test_the_unconditional_model_loads_without_the_text_layers(tmp_path):
    from safetensors.torch import save_file

    model = small_model()
    path = str(tmp_path / "uncond.safetensors")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path, metadata={"model_type": "ideogram4_uncond"})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # (the swapper streams to a GPU when there is one)
    d = Ideogram4Driver({"unconditional_model": path}, dev, log=lambda *_: None)
    d.dtype = torch.float32

    def build(shapes):  # the small config, built as the driver builds it: without the text projection
        m = ours_from(reference_model()).to("meta")
        del m.llm_cond_norm, m.llm_cond_proj
        return m
    d.build_transformer = build
    un = d.load_unconditional()
    assert not hasattr(un, "llm_cond_proj") and d.uncond_swapper is not None and d.load_unconditional() is un
    assert d.uncond_swapper.swapped == list(range(SMALL["num_layers"]))  # every block streamed
    x, t = torch.randn(1, 6, 128), torch.tensor([0.4])
    with torch.no_grad():
        got = un(x.to(dev), t.to(dev), (2, 3), None).cpu()
        assert torch.allclose(got, model(x, t, (2, 3), None), atol=1e-4)
    d.uncond_swapper.remove()
    with pytest.raises(ValueError, match="no unconditional model"):
        tiny_driver().load_unconditional()


def test_downloads_are_pinned():
    seen = {}
    for dl in Ideogram4Driver.downloads:
        assert dl.size > 0 and len(dl.sha256) == 64 and len(dl.revision) == 40 and not dl.gated
        seen.setdefault(dl.field, []).append(dl)
    assert set(seen) == {f.key for f in Ideogram4Driver.info.profile_fields if f.kind == "path"}
    for field, dls in seen.items():
        assert sum(dl.recommended for dl in dls) == 1, field
    assert {dl.label for dl in seen["unconditional_model"]} == {"fp8 scaled", "int8 convrot", "nvfp4 mixed"}
    assert all("unconditional" in dl.name for dl in seen["unconditional_model"])
    assert not any("unconditional" in dl.name for dl in seen["diffusion_model"])


def test_the_projection_counts_the_unconditional_model_from_the_first_sample(tmp_path):
    """Its blocks sit in system RAM from the first sample on, and two of them run on the GPU while sampling; the
    text projection in the diffusion-model file loads with the text encoder, so neither model counts it."""
    from dainamo.engine import memory

    def dit(name):  # two blocks of 1 MiB (bf16), 1 KiB beside them, and a 3 MiB text projection
        keys = {"input_proj.weight": ("BF16", (4, 128)), "llm_cond_proj.weight": ("BF16", (1536, 1024)),
                **{f"layers.{i}.attention.qkv.weight": ("BF16", (512, 1024)) for i in range(2)}}
        return header_only_safetensors(tmp_path / name, keys)
    profile = {"diffusion_model": dit("cond.safetensors"), "unconditional_model": dit("uncond.safetensors")}
    block = 1 / 1024  # GiB
    resident = 4 * 128 * 2 / memory.GB
    train = memory.project(Ideogram4Driver, profile, {"resolution": 512, "sample_width": 512, "sample_height": 512})
    phases = {ph["id"]: ph for ph in train["phases"]}
    assert train["resident_gb"] == pytest.approx(resident) and train["block_gb"] == pytest.approx([block, block])
    assert dict(phases["sampling"]["parts"])["Unconditional model"] == pytest.approx(resident + 2 * block)
    assert dict(phases["training"]["parts"])["Unconditional model"] == pytest.approx(resident)
    for pid in ("training", "sampling"):
        assert dict(phases[pid]["ram"])["Unconditional model"] == pytest.approx(2 * block)
    assert "Unconditional model" not in dict(phases["latents"]["parts"])  # before the first sample
    gen = memory.project(Ideogram4Driver, profile, {"width": 512, "height": 512}, kind="sample")
    assert dict({ph["id"]: ph for ph in gen["phases"]}["generation"]["ram"])["Unconditional model"] == pytest.approx(
        2 * block)
    missing = memory.project(Ideogram4Driver, {"diffusion_model": profile["diffusion_model"]}, {}, kind="sample")
    assert any("unconditional model isn't" in n for n in missing["notes"])


@pytest.mark.parametrize("field", list(REAL))
def test_signatures_match_the_real_files(field):
    from dainamo.engine.memory import tensors

    path = REAL[field]
    if not os.path.exists(path):
        pytest.skip(f"{path} isn't here")
    keys, meta = comfy_io.read_header(path)
    for suffix in Ideogram4Driver.signature_keys[field]:
        assert any(k.endswith(suffix) for k in keys), suffix
    assert Ideogram4Driver.matches(field, tensors(path))
    if field in ("diffusion_model", "unconditional_model"):  # the model as built has exactly the file's weights
        assert D.file_role(path) == ("cond" if field == "diffusion_model" else "uncond")
        _, shapes = transformer_shapes(path)
        model = Ideogram4Driver({}, CPU).build_transformer(shapes)
        weights = {k for k in shapes if not k.endswith(comfy_io.SIDECAR_SUFFIXES + comfy_io.METADATA_SUFFIXES)}
        projection = {k for k in weights if k.startswith(D.TEXT_PROJECTION)}  # loaded with the text encoder
        assert len(projection) == 3 and weights - projection == set(model.state_dict())
        assert model.config == Ideogram4Config()
