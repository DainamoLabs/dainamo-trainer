"""MiniMax H3 Image driver: LoRA training for MiniMax-H3-Image, text-to-image and editing in one checkpoint.

MiniMax-H3-Image is the MiniMax H3 DiT without its audio stream, step- and guidance-distilled to 6 steps without CFG.
It reuses the MiniMax H3 family's model code (``families.minimax_h3``):
  * diffusion model: the pruned DiT (ComfyUI int8_convrot or bf16), its output layer six PDD heads, one per sampling
    step on the checkpoint's own sigma grid (``SIGMAS``); a step blends the heads of the grid intervals it spans
  * text encoder: MiniMax H3's Qwen3-VL-32B, unchanged; references are labelled ``Picture i: `` in front of their
    vision blocks (no angle brackets: the prompt still names them ``<Picture i>``), the prompt is used as written,
    up to 4096 tokens
  * VAE: MiniMax H3's encoder with a single-frame 2D ViT decoder (``vae.MiniMaxH3ImageVAE``)

Training follows ai-toolkit's MiniMax-H3-Image (MIT): each step draws one of the six sampling sigmas and trains it
through its own head, with Ostris's training adapter live on the DiT so the distilled model trains (it's switched
off for samples). Images with a source image (from a source dataset, or ``_refs``) train as edits: each source is a
reference block in the packed sequence and a picture in the Qwen3-VL prompt, kept at its own size (short edge
1024-2048 for the VAE, 1024 for Qwen), as the release sizes them.

Sampling runs the checkpoint's 6-sigma grid (another step count reads the grid at evenly spaced points, as ComfyUI
does) with no CFG. The model works at about 4 to 20 megapixels, so a smaller sample is generated on a canvas of at
least 2048 x 2048 of its aspect and resized back, as the release's ``min_generation_area`` does.
The int8 convrot file asks each block's attention to render with comfy-kitchen's INT8 attention, as ComfyUI does:
samples use it when comfy-kitchen is installed (``engine.int8_attention``); training never does.
"""

from __future__ import annotations

import gc

import torch
from PIL import Image, ImageOps

from ... import comfy_io
from ... import dataset as ds
from ...fp8_linear import assert_materialized, materialize
from ..base import Download, FamilyInfo, MemoryProfile, ProfileField, Workflow
from ..minimax_h3 import packing as P
from ..minimax_h3.driver import ADAPTER_REPO, ADAPTER_REV, MinimaxH3Driver, _to_pil
from ..minimax_h3.transformer import MiniMaxH3Transformer
from ..minimax_h3.vae import (
    IMAGENET_MEAN, IMAGENET_STD, LATENTS_MEAN, LATENTS_STD, MiniMaxH3ImageVAE, RotaryEmbedding3d,
)

# where the model manager downloads the files from, at the commits they were checked against
HF_REPO, HF_REV = "Comfy-Org/MiniMax-H3-Image", "892de7cb61df49753bf15145a711154803a355cb"

# Fizgig's training adapter for MiniMax H3 Image, offered beside Ostris's: kohya-style keys, rank 16 on the 50 blocks'
# attention and MLP, alpha 16; under the MiniMax-H3-Image Community License, as a Model Derivative
FIZGIG_ADAPTER_REPO = "ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter"
FIZGIG_ADAPTER_REV = "f1a4547596faeb98bae568dd28da296c49fbe0a1"

# the sigma grid the six PDD heads were distilled on, which is also the sampling grid (the checkpoint's
# ``pdd_sigmas``: a symmetric step spacing run through flow shift 3)
SIGMAS = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]
TRAIN_SIGMAS = SIGMAS[:-1]  # training draws these, each through its own head
PDD_STEPS = len(SIGMAS) - 1
MAX_TEXT_TOKENS = 4096  # the release's prompt cap
VISION_SHORT_EDGE = 1024  # the copy of a reference shown to Qwen3-VL
REF_MIN_SHORT_EDGE, REF_MAX_SHORT_EDGE = 1024, 2048  # the copy of a reference the VAE encodes
MIN_GENERATION_AREA = 2048 * 2048  # the release's default min_generation_area
MAX_REFERENCES = 10
LICENSE_NOTICE = ("MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement, Copyright © "
                  "2026 MiniMax. All Rights Reserved.")


def vision_copy(img: Image.Image) -> Image.Image:
    """A reference as Qwen3-VL sees it: short edge 1024, aspect kept (to the /32 snap)."""
    h, w = P.bound_short_edge_size(img.size[0], img.size[1], VISION_SHORT_EDGE, VISION_SHORT_EDGE)
    return img if img.size == (w, h) else img.resize((w, h), Image.Resampling.LANCZOS)


def vae_copy(img: Image.Image) -> Image.Image:
    """A reference as the VAE encodes it: its own size, the short edge moved into 1024-2048."""
    h, w = P.bound_short_edge_size(img.size[0], img.size[1], REF_MIN_SHORT_EDGE, REF_MAX_SHORT_EDGE)
    return img if img.size == (w, h) else img.resize((w, h), Image.Resampling.LANCZOS)


def head_weights(sigma, sigma_next=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The step's PDD head weights (video, audio), each (B, 6): a training sigma's one interval, or a sampling
    step's span from ``sigma`` to ``sigma_next``. There's no audio stream; its weights are the video's."""
    w = P.build_pdd_grid_weights(torch.as_tensor(sigma).flatten().tolist(), SIGMAS,
                                 None if sigma_next is None else torch.as_tensor(sigma_next).flatten().tolist())
    return w, w


class MinimaxH3ImageDriver(MinimaxH3Driver):
    info = FamilyInfo(
        id="minimax_h3_image",
        label="MiniMax H3 Image (text-to-image + edit)",
        media=["image"],
        profile_fields=[
            ProfileField("diffusion_model", "Diffusion model", hint="MiniMax H3 Image",
                         help="The MiniMax-H3-Image DiT (ComfyUI int8_convrot or bf16). Not MiniMax H3's fl2va or "
                              "ref2va."),
            ProfileField("text_encoder", "Text encoder (CLIP)", hint="MiniMax H3's Qwen3-VL-32B",
                         help="MiniMax H3's Qwen3-VL-32B text encoder (cut to 50 layers), any precision, e.g. "
                              "nvfp4: the same file as the MiniMax H3 family's."),
            ProfileField("vae", "VAE", hint="MiniMax H3 Image VAE",
                         help="The MiniMax-H3-Image VAE. MiniMax H3's video VAE won't work: its decoder is "
                              "different."),
            ProfileField("training_adapter", "Training adapter", required=False, default="",
                         hint="MiniMax H3 Image training adapter",
                         help="A de-distill LoRA, applied only while training: the model is distilled to 6 "
                              "steps, and a LoRA trained without it breaks them. Ostris's "
                              "(ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors) "
                              "or Fizgig's (ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter), trained on "
                              "7.6k photos and 1k of the model's own renders."),
            ProfileField("sample_steps", "Sample steps", kind="number", default=6,
                         help="The model's own 6 (one PDD head each). Another count reads its sigma grid at evenly "
                              "spaced points, as ComfyUI does. No CFG: it's guidance-distilled."),
            ProfileField("sample_canvas", "Generate small samples at 4 MP", kind="bool", default=True,
                         required=False,
                         help="As the release does: an image under 2048 x 2048 pixels is generated on a canvas of "
                              "its shape with at least that many, then resized down, since the model works at about "
                              "4 to 20 MP. Off: generated at the size asked, which below 4 MP shows artifacts."),
        ],
        # Automagic v3 at 2.8e-4 with EMA 0.98: Fizgig's recipe for this model (its Style, Edit and Slider presets;
        # the same ai-toolkit optimizer and the same EMA ramp as Dainamo's)
        training_defaults={
            "resolution": 1024, "rank": 16, "alpha": 16, "learning_rate": 2.8e-4, "steps": 2000, "batch_size": 1,
            "offload": 40, "optimizer": "automagic3", "ema_enabled": True, "ema_decay": 0.98,
            "timestep_sampling": "pdd",
            "sample_width": 2048, "sample_height": 2048, "bleed_width": 1024, "bleed_height": 1024,
        },
        # each step trains one of the six sampling sigmas through its own head: there's nothing to choose but how
        # many steps go to the last, the only one below 0.5 (``timesteps``)
        timestep_modes=[("pdd", "The model's 6 sampling steps")],
        clean_share_modes=["pdd"],
        clean_share_own={"pdd": round(100 / PDD_STEPS, 1)},
        workflows=[
            Workflow("t2i"),
            Workflow("edit", images={"label": "Reference images", "min": 1, "max": MAX_REFERENCES,
                                     "help": "Name them in the prompt as <Picture 1>, <Picture 2>, ... Each keeps "
                                             "its own size, its short edge 1024 to 2048 px, so each adds about as "
                                             "many tokens as a 1-4 MP image."}),
        ],
        sources={"label": "Source dataset", "noun": "source image", "max": 3, "variants": None,
                 "without": "train text-to-image",
                 "help": "For an edit LoRA: a dataset of the images before the edit, paired with this dataset's "
                         "images (the results) by file name: photo.png pairs with photo.jpg. Each result's caption "
                         "is then the instruction, naming the sources <Picture 1>, <Picture 2>, ... A second or "
                         "third source dataset adds more images to each edit. With none, or for an image without a "
                         "source, it trains text-to-image."},
    )
    caption_tokens = MAX_TEXT_TOKENS
    picture_label = "Picture {}: "
    # an image family: no clip lengths, no keyframe or reference already counted in ``sequence_tokens``
    snap_frames = None
    latent_frames = None
    references_counted = 0
    # the DiT's working memory is MiniMax H3's (the same blocks); the VAE's is its own decoder's
    memory = MemoryProfile(saved=10_800, full=447_000, work=585_000, infer=339_000,
                           vae_encode=(3.6e9, 33), vae_decode=(0.33e9, 31), text_tokens=512,
                           text_work=3.0)  # as H3's (measured: 20.0 GiB reserved for a caption with a reference)
    # a LoRA is a Model Derivative: shared, it must carry the agreement's notice (Section III.4), which travels in its
    # metadata as Ideogram 4's does (ComfyUI ignores both)
    lora_metadata = {"modelspec.architecture": "minimax-h3-image/lora", "dainamo.family": "minimax_h3_image",
                     "modelspec.license": "MiniMax-H3-Image Community License Agreement",
                     "license_notice": LICENSE_NOTICE}
    adapter_models = {"image": "minimax_h3_image"}
    time_embedder_files = {}  # no unpruned file to read it from: its AdaLN takes only rows made on the pruned one
    adapter_missing = "MiniMax H3 Image is distilled to 6 steps: without its training adapter, the LoRA breaks them"
    signature_keys = {
        "diffusion_model": ["blocks.0.attn.qkv_proj.weight", "final_layer.video_out.weight"],
        "text_encoder": ["layers.49.mlp.down_proj.weight", "visual.merger.linear_fc1.weight"],
        "vae": ["decoder.x_embedder.weight", "encoder.conv_in.weight"],
    }
    signature_shapes = {
        "diffusion_model": {"final_layer.video_out.weight": (96 * PDD_STEPS,)},  # six heads: not fl2va / ref2va
        "vae": {"decoder.x_embedder.weight": (1024,)},  # the image decoder, not the video VAE's (2048)
    }
    downloads = [
        Download("diffusion_model", HF_REPO, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                 20_979_314_802, "pruned · int8 convrot", HF_REV, recommended=True,
                 sha256="83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622"),
        Download("diffusion_model", HF_REPO, "diffusion_models/minimax_h3_image_pruned_bf16.safetensors",
                 40_234_657_162, "pruned · bf16", HF_REV,
                 sha256="a767f5325db019588b3491a93d80288d336c826a7aeb87bec67675e554367222"),
        Download("text_encoder", HF_REPO, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15_687_142_551,
                 "nvfp4 (AWQ)", HF_REV, recommended=True,
                 sha256="35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
        Download("text_encoder", HF_REPO, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                 27_141_342_152, "int8 convrot", HF_REV,
                 sha256="bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
        Download("vae", HF_REPO, "vae/minimax_h3_image_vae_fp16.safetensors", 1_168_505_312, "fp16", HF_REV,
                 recommended=True, sha256="d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af"),
        Download("training_adapter", ADAPTER_REPO, "minimax_h3_image_training_adapter_v1.safetensors", 155_110_072,
                 "v1", ADAPTER_REV, recommended=True, folder="loras", by="Ostris",
                 sha256="45a5d60d7dfb008461d9546a6849d8d41bd00fe45849bf2d525a9db5ed68bb60"),
        Download("training_adapter", FIZGIG_ADAPTER_REPO, "fizgig_minimax_h3_image_training_adapter.safetensors",
                 149_161_248, "Fizgig", FIZGIG_ADAPTER_REV, folder="loras", by="Fizgig",
                 sha256="e5a83b7a257b37023b134e930ed584ecb63c3bfbeeb41af1b9c0325ae3aab359",
                 note="Trained on 7.6k photos and 1k of the model's renders; Fizgig found people kept their "
                      "likeness with it instead of turning into caricatures"),
    ]

    def __init__(self, profile: dict, device: torch.device, log=print):
        super().__init__(profile, device, log)
        self.variant = "image"

    # --- text -------------------------------------------------------------
    def _prepared_refs(self, item) -> list[Image.Image]:
        refs = [_to_pil(f) for f in item.refs]
        return [ImageOps.mirror(r) for r in refs] if item.flip else refs  # mirrored with the image

    def item_conditions(self, item, settings: dict):
        conds = {"text": (item.caption, None)}
        refs = self._prepared_refs(item)
        if refs:
            conds["ref"] = (item.caption, [vision_copy(r) for r in refs])
        return conds

    def sample_condition(self, spec: dict):
        paths = spec.get("images") or []
        return spec["prompt"], [vision_copy(_to_pil(p)) for p in paths] or None

    # --- vae --------------------------------------------------------------
    def cache_inputs(self, kind: str, settings: dict) -> dict:
        if kind == "text":
            return super(MinimaxH3Driver, self).cache_inputs(kind, settings)
        return {"files": [self.profile["vae"]]}

    def load_vae(self, audio: bool = True, video: bool = True):
        path = self.profile["vae"]
        self.log(f"Loading VAE {path}")
        loaded = comfy_io.load_state_dict(path, device=self.device)
        stats = {k: loaded.tensors.pop(k).float() for k in ("latents_mean", "latents_std") if k in loaded.tensors}
        post_quant = loaded.tensors.get(MiniMaxH3ImageVAE.POST_QUANT_2D)
        if post_quant is not None and post_quant.ndim == 4:  # stored as a Conv2d
            loaded.tensors[MiniMaxH3ImageVAE.POST_QUANT_2D] = post_quant.unsqueeze(2)
        layers = sum(k.startswith("decoder.transformer_blocks.") and k.endswith(".scale1") for k in loaded.tensors)
        with torch.device("meta"):
            vae = MiniMaxH3ImageVAE(decoder_num_layers=layers)
        # fp32, as the release's VAE is (ComfyUI's repack stores it in fp16)
        materialize(vae, loaded, torch.float32, keep_fp8=True, device=self.device)
        del loaded
        # non-persistent buffers built on meta: re-derive them. ComfyUI's repack leaves the latent statistics out;
        # they're the H3 encoder's (the same as the video VAE's file carries)
        vae.latents_mean = stats.get("latents_mean", torch.tensor(LATENTS_MEAN)).to(self.device)
        vae.latents_std = stats.get("latents_std", torch.tensor(LATENTS_STD)).to(self.device)
        vae.pixel_mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1, 1)
        vae.pixel_std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1, 1)
        head_dim = vae.decoder.transformer_blocks[0].attn.head_dim
        vae.decoder.rope = RotaryEmbedding3d(int(head_dim * 0.5), theta=100.0, num_axes=2).to(self.device)
        assert_materialized(vae)
        self.video_vae = vae.eval().requires_grad_(False)

    def unload_vae(self):
        self.video_vae = None
        gc.collect()
        torch.cuda.empty_cache()

    def encode_reference(self, pixels):
        raise NotImplementedError("MiniMax H3 Image doesn't make RefMods")

    @torch.no_grad()
    def encode_item(self, item, settings: dict) -> dict:
        px = ds.load_and_crop(item.path, item.size, item.flip).to(self.device).unsqueeze(2)
        payload = {"video": self.video_vae.encode(px, sample=True)[0].float().cpu(), "frames": 1}
        refs = self._prepared_refs(item)
        if refs:  # encoded as the release encodes references (``_encode_keyframe``)
            payload["refs"] = [self._encode_keyframe(self._pil_to_px(vae_copy(r)))[0].cpu() for r in refs]
        mask = self.item_mask(item, payload["video"].shape[-2:])
        if mask is not None:
            payload["mask"] = mask
        return payload

    # --- transformer --------------------------------------------------------
    def build_transformer(self, shapes):
        params = MiniMaxH3Transformer.config_from_shapes(shapes)
        if params.audio_enabled or params.pdd_steps != PDD_STEPS:
            raise ValueError(f"This isn't a MiniMax H3 Image diffusion model ({PDD_STEPS} output heads, no audio "
                             f"stream): it has {params.pdd_steps} head(s)"
                             + (" and an audio stream (MiniMax H3's fl2va or ref2va?)" if params.audio_enabled else ""))
        with torch.device("meta"):
            return MiniMaxH3Transformer(params)

    @classmethod
    def sequence_tokens(cls, width, height, frames=1):
        return (width // 32) * (height // 32) + (cls.memory.text_tokens if cls.memory else 256)

    @classmethod
    def reference_tokens(cls, width, height):
        """A source image of the target's shape: its VAE copy's rows (short edge 1024-2048) and its 1024 px vision
        copy's tokens in the prompt."""
        rh, rw = P.bound_short_edge_size(width, height, REF_MIN_SHORT_EDGE, REF_MAX_SHORT_EDGE)
        vh, vw = P.bound_short_edge_size(width, height, VISION_SHORT_EDGE, VISION_SHORT_EDGE)
        return (rh // 32) * (rw // 32) + (vh // 32) * (vw // 32)

    def sample_timesteps(self, batch: int, latent_hw, settings: dict) -> torch.Tensor:
        return torch.tensor(TRAIN_SIGMAS)[torch.randint(0, PDD_STEPS, (batch,))]

    def timesteps(self, batch: int, latent_hw, settings: dict) -> torch.Tensor:
        """One of the six sampling sigmas per item, at random: those in the job's noise range, if it's narrowed (the
        range picks which heads train rather than rescaling the draws). Each is as likely as the others, unless the
        job's clean-end share (``clean_share``, percent) puts that share of the draws below 0.5, on the last level
        (0.232, where skin, eyes and fine detail are made), and spreads the rest evenly over those above, as
        Fizgig's "Likeness optimization" does (Apache-2.0; its runs ended at 75%)."""
        lo, hi = settings.get("timestep_min"), settings.get("timestep_max")
        lo = 0.0 if lo in (None, "") else float(lo)
        hi = 1.0 if hi in (None, "") else float(hi)
        allowed = [s for s in TRAIN_SIGMAS if lo - 1e-6 <= s <= hi + 1e-6]
        if not allowed:
            raise ValueError(f"MiniMax H3 Image trains at its 6 sampling noise levels "
                             f"({', '.join(f'{s:.3f}' for s in TRAIN_SIGMAS)}), and none is in the noise range "
                             f"{lo:g}..{hi:g}: widen it")
        share = float(settings.get("clean_share") or 0) / 100
        low = [s < 0.5 for s in allowed]
        if share and any(low) and not all(low):
            n_low = sum(low)
            w = torch.tensor([share / n_low if lo_ else (1 - share) / (len(allowed) - n_low) for lo_ in low])
            if getattr(self, "_share_said", None) != share:
                self._share_said = share
                self.log(f"Clean-end share: {share:.0%} of steps at noise {min(allowed):.3f} "
                         f"(the model's own is 1 in {len(allowed)}, {1 / len(allowed):.0%})")
            return torch.tensor(allowed)[torch.multinomial(w, batch, replacement=True)]
        return torch.tensor(allowed)[torch.randint(0, len(allowed), (batch,))]

    @staticmethod
    def _cond_rows(refs: list[torch.Tensor], randn) -> tuple[torch.Tensor, tuple]:
        """References' latents [(B, 24, 1, h, w)], noise-augmented as released -> (their packed rows, their
        blocks)."""
        parts, blocks = [], []
        for ref in refs:
            ref = P.KEYFRAME_NOISE_AUG_T * ref + (1 - P.KEYFRAME_NOISE_AUG_T) * randn(ref.shape)
            parts.append(P.patchify_video_latents(ref))
            blocks.append((ref.shape[2], ref.shape[3], ref.shape[4], 0))
        return torch.cat(parts, dim=1), tuple(blocks)

    @staticmethod
    def _row_times(tv: torch.Tensor):
        """Per-row timesteps: every row at the item's t, references pinned at max(t, 0.999)."""
        def row_t_fn(seq_len, video_idx, audio_idx, num_cond):
            row_t = tv.view(-1, 1).expand(-1, seq_len).clone()
            if num_cond:
                row_t[:, video_idx[:num_cond].to(row_t.device)] = torch.clamp(tv, min=P.KEYFRAME_NOISE_AUG_T).view(-1, 1)
            return row_t
        return row_t_fn

    def training_loss(self, model, payloads, conds, settings, rng=None, sigma=None, generator=None,
                      deterministic=False):
        d = self.device

        def randn(shape):
            return torch.randn(shape, generator=generator).to(d) if generator is not None else torch.randn(shape, device=d)

        b = len(payloads)
        x0 = torch.stack([p["video"] for p in payloads]).to(d, torch.float32)  # (B, 24, 1, h, w)
        t_lat, h_lat, w_lat = x0.shape[2:]
        sv = torch.full((b,), float(sigma)) if sigma is not None else self.timesteps(b, None, settings)
        sv = sv.to(d, torch.float32)
        noise = randn(x0.shape)
        s5 = sv.view(-1, 1, 1, 1, 1)
        noisy_rows = P.patchify_video_latents((1 - s5) * x0 + s5 * noise)
        target = x0 - noise  # the model predicts clean - noise

        # items with the same references' shapes share a forward; those without train text-to-image
        groups: dict[tuple, list[int]] = {}
        for i, (p, c) in enumerate(zip(payloads, conds)):
            refs = p.get("refs") if "ref" in c else None
            groups.setdefault(tuple(tuple(r.shape) for r in refs or ()), []).append(i)
        order, preds = [], []
        for shapes, idx in groups.items():
            role = "ref" if shapes else "text"
            embeds, tags = self._text_batch([conds[i][role] for i in idx])
            video_rows, blocks = noisy_rows[idx], ()
            if shapes:
                refs = [torch.stack([payloads[i]["refs"][j] for i in idx]).to(d, torch.float32)
                        for j in range(len(shapes))]
                cond_rows, blocks = self._cond_rows(refs, randn)
                video_rows = torch.cat([cond_rows, video_rows], dim=1)
            audio_rows = video_rows.new_zeros((len(idx), 0, 32))
            v, _ = self._forward(model, video_rows, audio_rows, embeds, tags, (t_lat, h_lat, w_lat), 0,
                                 self._row_times(1.0 - sv[idx]), (), blocks, pdd_weights=head_weights(sv[idx].cpu()))
            order += idx
            preds.append(v)
        pred = P.unpatchify_video_tokens(torch.cat(preds).float(), t_lat, h_lat, w_lat)
        return self.weighted_loss(pred, target[order], sv[order], settings, [payloads[i] for i in order],
                                  sigma is not None)

    # --- sampling -----------------------------------------------------------
    supports_samplers = False  # the checkpoint's own 6-sigma grid, each step blending the heads it spans

    def canvas(self, width: int, height: int) -> tuple[int, int]:
        """The (width, height) a sample of this size is generated at (``sample_canvas``)."""
        on = self.profile_value(self.profile, "sample_canvas", True)
        on = on not in (False, "false", "False", 0, "0")
        return P.generation_canvas(width, height, MIN_GENERATION_AREA if on else 1)

    @torch.no_grad()
    def sample(self, model, cond, uncond, width, height, steps, cfg, seed, frames=1, images=None, sampler="euler",
               scheduler="default", shift=None, callback=None, init=None, strength=None, **_):
        """Text-to-image, or an edit of ``images`` (paths; ``cond`` encoded with them, ``sample_condition``). No CFG
        (``uncond`` and ``cfg`` are ignored). Generated on ``canvas``; ``to_media`` resizes it to the size asked.
        Noise is drawn as the release draws it: the target's, then each reference's."""
        if init is not None:
            raise ValueError("MiniMax H3 Image samples with its own schedule: no Image-to-Image")
        d = self.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def randn(shape):
            return torch.randn(shape, generator=g, dtype=torch.float32).to(d)

        cw, ch = self.canvas(width, height)
        h_lat, w_lat = ch // 16, cw // 16
        x = P.patchify_video_latents(randn((1, 24, 1, h_lat, w_lat)))
        embeds, tags = self._text_batch([cond])
        cond_rows, blocks = None, ()
        if images:
            if self.video_vae is None:
                raise RuntimeError("the VAE must be loaded to encode reference images")
            pil = [vae_copy(_to_pil(p)) for p in images]
            anchors = [randn((1, 24, 1, im.size[1] // 16, im.size[0] // 16)) for im in pil]
            refs = [self._encode_keyframe(self._pil_to_px(im)) for im in pil]
            noise = iter(anchors)
            cond_rows, blocks = self._cond_rows(refs, lambda shape: next(noise))
        sigmas = P.resample_sigma_grid(SIGMAS, int(steps)).to(d)
        n = sigmas.shape[0] - 1
        empty_audio = x.new_zeros((1, 0, 32))
        for i in range(n):
            sv, sv_next = sigmas[i], sigmas[i + 1]
            rows = x if cond_rows is None else torch.cat([cond_rows, x], dim=1)
            v, _ = self._forward(model, rows, empty_audio, embeds, tags, (1, h_lat, w_lat), 0,
                                 self._row_times(torch.full((1,), 1.0 - float(sv))), (), blocks,
                                 pdd_weights=head_weights(sv.cpu(), sv_next.cpu()))
            denoised = x + sv * v.float()
            ratio = sv_next / sv
            x = ratio * x + (1.0 - ratio) * denoised
            if callback is not None:
                callback(i + 1, n)
        return {"video": P.unpatchify_video_tokens(x, 1, h_lat, w_lat), "size": (int(width), int(height))}

    @torch.no_grad()
    def to_media(self, latents) -> list:
        img = self.video_vae.decode(latents["video"].to(self.device))[0, :, 0]  # (3, H, W) in [-1, 1]
        arr = ((img.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        out = Image.fromarray(arr)
        size = tuple(latents.get("size") or out.size)
        if out.size != size:  # generated on a bigger canvas: resized back, as the release does
            out = out.resize(size, Image.Resampling.LANCZOS)
        return [out]

    def decode_latents(self, latents):
        raise NotImplementedError("MiniMax H3 Image decodes through to_media")

