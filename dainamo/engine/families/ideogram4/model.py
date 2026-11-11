"""Ideogram 4 DiT (9.3B parameters).

Ported from Ideogram's reference inference code, ``ideogram4`` (``src/ideogram4/modeling_ideogram4.py``, Apache
License 2.0). See THIRD_PARTY_NOTICES.md.

One single-stream transformer of 34 blocks over each sample's text tokens followed by its image tokens. Text tokens
carry the Qwen3-VL-8B features (13 hidden states side by side, RMS-normed and projected to the model width), image
tokens the noisy latents (the FLUX.2 VAE's 32 channels packed 2 x 2, row by row); a learned embedding tells the two
apart. Positions are 3-axis multimodal RoPE: a text token at (l, l, l), an image token at (65536, 65536 + row,
65536 + column), the axes interleaved in the rotary frequencies (``mrope_section`` (24, 20, 20)). Each block is
attention (QK-RMSNorm) and a SwiGLU MLP, each sandwiched between RMSNorms and gated (tanh) and scaled from the
timestep embedding (adaLN). Only the image tokens are read out. The model's time runs the other way to Dainamo's:
t = 0 is noise and t = 1 the image, and the output is the velocity toward the image (clean - noise).

The unconditional model, the other half of the reference's classifier-free guidance, is the same network with its own
weights, run on the image tokens alone.

Changes for Dainamo (the arithmetic is the reference's):
  * the text conditioning comes in already normed and projected (``project_text``, ``TextProjection``): the features
    the text encoder makes are 53248 wide, 11.5x the projection's 4608, which is what the shared cache keeps;
  * samples' text lengths may differ in a batch: their text is left-padded to the longest, as the reference pads a
    batch of prompts, and the pads attend only to each other; with equal lengths there's no mask;
  * the RoPE tables are computed in the forward (the model is built on the meta device);
  * per-block gradient checkpointing; sizes from a config, so tests can build a small one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

# image grid positions start here on every axis, clear of the text positions (< 2048)
IMAGE_POSITION_OFFSET = 65536
# Qwen3-VL-8B decoder layers whose outputs the model reads, side by side (0 = the first layer's output)
TEXT_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
TEXT_HIDDEN = 4096  # Qwen3-VL-8B's width


@dataclass
class Ideogram4Config:
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adaln_dim: int = 512
    in_channels: int = 128  # 32 latent channels x 2 x 2
    text_dim: int = TEXT_HIDDEN * len(TEXT_LAYERS)  # 53248
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.emb_dim // self.num_heads

    @classmethod
    def from_shapes(cls, shapes: dict[str, list[int]]) -> Ideogram4Config:
        """The sizes of a checkpoint, from its tensor shapes (the head count is the release's head width, 256)."""
        emb = shapes["input_proj.weight"][0]
        layers = 1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("layers."))
        return cls(emb_dim=emb, num_layers=layers, num_heads=emb // shapes["layers.0.attention.norm_q.weight"][0],
                   intermediate_size=shapes["layers.0.feed_forward.w1.weight"][0],
                   adaln_dim=shapes["adaln_proj.weight"][0], in_channels=shapes["input_proj.weight"][1],
                   text_dim=shapes["llm_cond_norm.weight"][0])


def rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def mrope(positions: Tensor, head_dim: int, theta: float, section: tuple[int, int, int]) -> tuple[Tensor, Tensor]:
    """(B, S, 3) integer positions -> cos, sin (B, S, head_dim), fp32: the reference's ``Ideogram4MRoPE``. The rotary
    frequencies take the first axis's angle, except those at 1 (mod 3) below 3 x section[1], which take the second
    axis's, and at 2 (mod 3) below 3 x section[2], the third's."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    freqs = positions.float().permute(2, 0, 1)[..., None] * inv_freq  # (3, B, S, head_dim / 2)
    out = freqs[0].clone()
    for axis in (1, 2):
        idx = torch.arange(axis, section[axis] * 3, 3, device=positions.device)
        out[..., idx] = freqs[axis][..., idx]
    emb = torch.cat((out, out), dim=-1)
    return emb.cos(), emb.sin()


def sinusoidal(t: Tensor, dim: int, scale: float = 1e4) -> Tensor:
    t = t.float()
    half = dim // 2
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -(math.log(scale) / (half - 1)))
    emb = t[..., None] * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight.to(x.dtype), self.eps)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.norm_q = RMSNorm(self.head_dim, 1e-5)
        self.norm_k = RMSNorm(self.head_dim, 1e-5)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor | None) -> Tensor:
        b, s, d = x.shape
        q, k, v = self.qkv(x).view(b, s, 3, self.heads, self.head_dim).unbind(2)
        q = self.norm_q(q).transpose(1, 2)
        k = self.norm_k(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = cos[:, None], sin[:, None]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(b, s, d))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c: Ideogram4Config):
        super().__init__()
        self.attention = Attention(c.emb_dim, c.num_heads)
        self.feed_forward = MLP(c.emb_dim, c.intermediate_size)
        self.attention_norm1 = RMSNorm(c.emb_dim, c.norm_eps)
        self.ffn_norm1 = RMSNorm(c.emb_dim, c.norm_eps)
        self.attention_norm2 = RMSNorm(c.emb_dim, c.norm_eps)
        self.ffn_norm2 = RMSNorm(c.emb_dim, c.norm_eps)
        self.adaln_modulation = nn.Linear(c.adaln_dim, 4 * c.emb_dim, bias=True)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor | None, adaln: Tensor) -> Tensor:
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln).chunk(4, dim=-1)
        x = x + torch.tanh(gate_msa) * self.attention_norm2(
            self.attention(self.attention_norm1(x) * (1 + scale_msa), cos, sin, mask))
        return x + torch.tanh(gate_mlp) * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1 + scale_mlp)))


class TimestepEmbedding(nn.Module):
    """The reference's ``Ideogram4EmbedScalar`` over t in [0, 1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, t: Tensor, dtype: torch.dtype) -> Tensor:
        emb = sinusoidal(1e4 * t, self.dim).to(dtype)
        return self.mlp_out(F.silu(self.mlp_in(emb)))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, out: int, adaln_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(dim, out, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, dim, bias=True)

    def forward(self, x: Tensor, adaln: Tensor) -> Tensor:
        # the reference applies SiLU again to the already-SiLU'd adaLN input here
        return self.linear(self.norm_final(x) * (1 + self.adaln_modulation(F.silu(adaln))))


class TextProjection(nn.Module):
    """The model's text input layers alone (the checkpoint's ``llm_cond_norm`` and ``llm_cond_proj``), to project the
    text encoder's features when they're encoded: (L, 53248) -> (L, 4608)."""

    def __init__(self, c: Ideogram4Config):
        super().__init__()
        self.llm_cond_norm = RMSNorm(c.text_dim, 1e-6)
        self.llm_cond_proj = nn.Linear(c.text_dim, c.emb_dim, bias=True)

    def forward(self, features: Tensor) -> Tensor:
        return self.llm_cond_proj(self.llm_cond_norm(features))


class Ideogram4DiT(nn.Module):
    def __init__(self, c: Ideogram4Config):
        super().__init__()
        self.config = c
        self.compute_dtype = torch.bfloat16
        self.gradient_checkpointing = False
        self.input_proj = nn.Linear(c.in_channels, c.emb_dim, bias=True)
        self.llm_cond_norm = RMSNorm(c.text_dim, 1e-6)
        self.llm_cond_proj = nn.Linear(c.text_dim, c.emb_dim, bias=True)
        self.t_embedding = TimestepEmbedding(c.emb_dim)
        self.adaln_proj = nn.Linear(c.emb_dim, c.adaln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, c.emb_dim)  # 0: text (and pads), 1: image
        self.layers = nn.ModuleList([Block(c) for _ in range(c.num_layers)])
        self.final_layer = FinalLayer(c.emb_dim, c.in_channels, c.adaln_dim)

    def enable_gradient_checkpointing(self, on: bool = True):
        self.gradient_checkpointing = on

    def project_text(self, features: Tensor) -> Tensor:
        """(L, 53248) text-encoder features -> (L, emb_dim): what ``forward`` takes as ``texts``."""
        return self.llm_cond_proj(self.llm_cond_norm(features.to(self.compute_dtype)))

    def forward(self, x: Tensor, t: Tensor, grid: tuple[int, int], texts: list[Tensor] | None) -> Tensor:
        """Velocity (clean - noise), (B, h * w, in_channels) fp32, of image tokens ``x`` (B, h * w, in_channels) on an
        h x w ``grid`` at model time ``t`` (B,) (0 = noise), each sample with its projected text ``texts[i]`` (L_i,
        emb_dim); ``texts`` None: no text tokens at all (the unconditional model)."""
        c, dtype = self.config, self.compute_dtype
        b, n, _ = x.shape
        d = x.device
        h, w = grid
        rows = torch.arange(h, device=d).repeat_interleave(w)
        cols = torch.arange(w, device=d).repeat(h)
        img_pos = torch.stack([torch.zeros_like(rows), rows, cols], dim=-1) + IMAGE_POSITION_OFFSET  # (n, 3)
        img = self.input_proj(x.to(dtype)) + self.embed_image_indicator.weight[1].to(dtype)
        mask = None
        if texts:
            lengths = [int(tx.shape[0]) for tx in texts]
            longest = max(lengths)
            txt = torch.zeros(b, longest, c.emb_dim, device=d, dtype=dtype)
            txt_pos = torch.zeros(b, longest, 3, device=d, dtype=torch.long)
            for i, (tx, length) in enumerate(zip(texts, lengths)):
                pad = longest - length
                txt[i, pad:] = tx.to(d, dtype)
                txt_pos[i, pad:] = torch.arange(length, device=d)[:, None]
            txt = txt + self.embed_image_indicator.weight[0].to(dtype)
            seq = torch.cat([txt, img], dim=1)
            pos = torch.cat([txt_pos, img_pos.expand(b, -1, -1)], dim=1)
            if len(set(lengths)) > 1:  # the reference's segment mask: pads attend only to pads
                real = torch.ones(b, longest + n, dtype=torch.bool, device=d)
                for i, length in enumerate(lengths):
                    real[i, : longest - length] = False
                mask = (real[:, :, None] == real[:, None, :])[:, None]
        else:
            longest = 0
            seq, pos = img, img_pos.expand(b, -1, -1)
        cos, sin = mrope(pos, c.head_dim, c.rope_theta, c.mrope_section)
        cos, sin = cos.to(dtype), sin.to(dtype)
        # the reference casts t to the model's dtype before embedding it, so its sinusoid sees bf16-rounded times
        t_cond = self.t_embedding(t.to(d).view(b).to(dtype).float(), dtype)[:, None]  # (B, 1, emb_dim)
        adaln = F.silu(self.adaln_proj(t_cond))
        for block in self.layers:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                seq = checkpoint(block, seq, cos, sin, mask, adaln, use_reentrant=False)
            else:
                seq = block(seq, cos, sin, mask, adaln)
        return self.final_layer(seq[:, longest:], adaln).float()
