"""Ideogram 4 driver: text-to-image LoRAs of the 9.3B DiT, sampled with its unconditional model for guidance.

Loads:
  * diffusion model: ComfyUI's single file (Comfy-Org/Ideogram-4), fp8 scaled, int8 convrot or nvfp4 mixed, in the
    reference's own key names (``model.Ideogram4DiT``).
  * unconditional model: the second DiT of the release, the same network with its own weights, which the reference
    runs on the image tokens alone for classifier-free guidance. Only samples use it, so it loads when the first one
    is made, with all its blocks in system RAM, streamed to the GPU as they run (at 1024 px each block computes for
    longer than it takes to copy in); a LoRA trains and acts on the conditional model only.
  * text encoder: Qwen3-VL-8B-Instruct as one .safetensors file (ComfyUI's ``qwen3vl_8b_*``), text only. The
    tokenizer and config are bundled (``hf_assets.qwen3vl_8b_tokenizer_and_config``).
  * VAE: the FLUX.2 VAE, its latents packed 2 x 2 in Ideogram's order (channel = 64 * dy + 32 * dx + c) and
    normalised by Ideogram's own statistics (``latent_norm``), not the file's batch-norm ones.

Conditioning and sampling follow Ideogram's reference inference code (``ideogram4``, Apache 2.0):
  * prompt -> Qwen3-VL chat template (one user turn, the generation prompt), at most 2048 tokens; the outputs of
    decoder layers 0, 3, ..., 33, 35 side by side (53248 wide), then the DiT's own ``llm_cond_norm`` and
    ``llm_cond_proj``. Those two are frozen and outside the LoRA, so the projection is done as captions are
    encoded and the cache keeps the 4608-wide result (encoding reads them from the diffusion model's file).
  * the model's time is 1 - sigma (0 = noise) and it predicts clean - noise: the velocity here is its negative.
  * sampling: Euler over the reference's logit-normal schedule, its mean 0.5 * ln(pixels / 512^2) above the preset's,
    guidance v = v_uncond + w (v_cond - v_uncond) at w = 7, and w = 3 for the last steps (the presets' "polish"
    steps: 3 of 48, 2 of 20, 1 of 12).
Training noise levels: sigma = sigmoid(m + N(0, 1)) with m = 1 + 0.5 * ln(pixels / 512^2), the defaults of the
reference's resolution-aware schedule (``get_schedule_for_resolution``); Ideogram hasn't published its training
distribution, so that's this driver's choice.

The model was trained only on JSON captions (``caption``): prompts and captions should be written as one.
"""

from __future__ import annotations

import math
import os

import torch

from ... import comfy_io
from ...fp8_linear import assert_materialized, materialize
from ...hf_assets import qwen3vl_8b_tokenizer_and_config
from .. import flux2_vae
from ..base import Download, FamilyDriver, FamilyInfo, MemoryProfile, ProfileField, transformer_shapes
from ..flux2_vae import TOKEN_CHANNELS, TOKEN_PIXELS, Flux2VAE
from .latent_norm import LATENT_SCALE, LATENT_SHIFT
from .model import TEXT_LAYERS, Ideogram4Config, Ideogram4DiT, TextProjection

# where the model manager downloads the files from, at the commits they were checked against (not gated)
HF_REPO, HF_REV = "Comfy-Org/Ideogram-4", "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d"
QWEN_REPO, QWEN_REV = "Comfy-Org/Qwen3-VL", "02f0d3eefb59528799653d16735818801177ef1f"
NON_COMMERCIAL = "Ideogram 4 Non-Commercial license: no commercial use, of the model or of LoRAs trained on it"
LICENSE_NOTICE = ("Ideogram 4 is provided under and subject to the Ideogram Non-Commercial Model Agreement available at "
                  "https://github.com/ideogram-oss/ideogram4/model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL. All "
                  "rights reserved. Copyright \u00a9 Ideogram, Inc.")

MAX_TEXT_TOKENS = 2048  # the reference refuses longer prompts (template included)
TEMPLATE_TOKENS = 8  # the chat template around a prompt
TEXT_PROJECTION = ("llm_cond_norm.", "llm_cond_proj.")

# the reference's sampler presets: steps, schedule mean and spread, and the last steps sampled at the polish guidance
PRESETS = {"quality": (48, 0.0, 1.5, 3), "default": (20, 0.0, 1.75, 2), "turbo": (12, 0.5, 1.75, 1)}
CFG, POLISH_CFG = 7.0, 3.0
LOGSNR_MIN, LOGSNR_MAX = -15.0, 18.0  # the schedule's noise-level limits
SIGMA_MIN = 1 / (1 + math.exp(-0.5 * LOGSNR_MIN))  # ~5.5e-4: the reference's least noise (1 - t_max)
SIGMA_MAX = 1 - 1 / (1 + math.exp(0.5 * LOGSNR_MAX))  # ~0.99988: its most noise (1 - t_min)
TRAIN_MEAN, TRAIN_STD = 1.0, 1.0


def mean_for(width: int, height: int, mu: float) -> float:
    """The schedule's mean at this size: ``get_schedule_for_resolution``'s mu + 0.5 ln(pixels / 512^2)."""
    return mu + 0.5 * math.log(width * height / (512 * 512))


def sampling_sigmas(steps: int, width: int, height: int, mu: float, std: float) -> list[float]:
    """The reference's schedule as noise levels (1 = noise): sigmoid(mean + std * ndtri(u)) for u from 1 down to 0 in
    ``steps`` steps, within its logSNR limits; the last is 0 (the reference stops at ~5.5e-4)."""
    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    s = torch.sigmoid(mean_for(width, height, mu) + std * torch.special.ndtri(u)).clamp(SIGMA_MIN, SIGMA_MAX)
    out = s.float().tolist()
    out[-1] = 0.0
    return out


def pack(z: torch.Tensor) -> torch.Tensor:
    """(B, 32, 2h, 2w) VAE latents -> (B, 128, h, w), channel = 64 * dy + 32 * dx + c (the reference's token order)."""
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 3, 5, 1, 2, 4).reshape(b, 4 * c, h // 2, w // 2)


def unpack(z: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z.shape
    return z.view(b, 2, 2, c // 4, h, w).permute(0, 3, 4, 1, 5, 2).reshape(b, c // 4, 2 * h, 2 * w)


def file_role(path: str) -> str | None:
    """"cond" or "uncond" from a file's ``model_type`` metadata (the fp8 and nvfp4 files have it), else from its name
    ("unconditional" in it), else None."""
    try:
        meta = comfy_io.read_header(path)[1] or {}
    except Exception:
        meta = {}
    kind = str(meta.get("model_type") or "")
    if kind in ("ideogram4_cond", "ideogram4_uncond"):
        return kind.removeprefix("ideogram4_")
    name = os.path.basename(path).lower()
    return "uncond" if "uncond" in name else "cond" if "ideogram" in name else None


class Ideogram4Driver(FamilyDriver):
    info = FamilyInfo(
        id="ideogram4",
        label="Ideogram 4",
        media=["image"],
        profile_fields=[
            ProfileField("diffusion_model", "Diffusion model", hint="Ideogram 4 (fp8 scaled / int8 convrot / nvfp4)",
                         help="Ideogram 4 Non-Commercial license. ComfyUI's ideogram4 file (not the unconditional "
                              "one). It was trained only on JSON captions: caption your images with the Ideogram 4 "
                              "caption style."),
            ProfileField("unconditional_model", "Unconditional model", hint="Ideogram 4 unconditional",
                         help="ComfyUI's ideogram4_unconditional file: the model samples are guided against. Only "
                              "samples use it, streamed from system RAM (about 9 GB of it)."),
            ProfileField("text_encoder", "Text encoder (CLIP)", hint="Qwen3-VL-8B",
                         help="Qwen3-VL-8B-Instruct as one .safetensors file, any precision (e.g. ComfyUI's "
                              "qwen3vl_8b files). Not the 4B."),
            ProfileField("vae", "VAE", hint="FLUX.2 VAE", help="The FLUX.2 VAE (flux2-vae)."),
            ProfileField("sample_preset", "Sampling preset", kind="select", options=list(PRESETS), default="default",
                         help="The reference's presets: quality 48 steps, default 20, turbo 12. Each sets the "
                              "schedule and how many of the last steps guide at 3 instead of 7."),
            ProfileField("sample_steps", "Sample steps (blank = the preset's)", kind="number", required=False),
            ProfileField("sample_cfg", "Sampling CFG (1 = off, blank = 7)", kind="number", required=False,
                         help="Guidance against the unconditional model; the last steps use 3 (or this, if lower)."),
        ],
        training_defaults={
            "resolution": 1024, "rank": 32, "alpha": 32, "learning_rate": 1e-4, "steps": 2000,
            "batch_size": 1, "optimizer": "adamw8bit", "timestep_sampling": "logit_normal",
        },
        timestep_modes=[("logit_normal", "Logit-normal, its mean by resolution"), ("uniform", "Uniform")],
        sliders=True,
        caption_format="ideogram4",
    )
    vae_fp32 = True  # the FLUX.2 VAE runs in fp32 (``flux2_vae``)
    bucket_divisibility = TOKEN_PIXELS
    caption_tokens = MAX_TEXT_TOKENS - TEMPLATE_TOKENS
    block_list = "layers"
    lora_targets = ["layers.*.attention.qkv", "layers.*.attention.o", "layers.*.feed_forward.w[123]"]
    # estimated from the block's shapes against FLUX.2 Klein 9B's measurements (to measure with
    # scripts/measure_memory.py); JSON captions come to about 700 tokens
    memory = MemoryProfile(saved=9_300, full=240_000, work=420_000, infer=320_000,
                           vae_encode=(0.1e9, 2_580), vae_decode=(0.1e9, 3_860), text_tokens=704, text_work=1.2)
    text_encoder_skip = ("lm_head.", "visual.", "model.norm.")
    # the DiT's text projection, loaded beside the text encoder (``_load_projection``): the cache holds its output
    text_encoder_parts = TEXT_PROJECTION
    companion_models = (("unconditional_model", "Unconditional model"),)
    # a LoRA is a Model Derivative under the license, whose copies must carry this notice (its section 3)
    lora_metadata = {"modelspec.architecture": "ideogram-4/lora", "dainamo.family": "ideogram4",
                     "modelspec.license": "Ideogram 4 Non-Commercial Model Agreement",
                     "license_notice": LICENSE_NOTICE}
    cache_version = 1
    signature_keys = {
        "diffusion_model": ["llm_cond_proj.weight", "embed_image_indicator.weight", "layers.0.attention.qkv.weight"],
        "unconditional_model": ["llm_cond_proj.weight", "embed_image_indicator.weight",
                                "layers.0.attention.qkv.weight"],
        "text_encoder": ["layers.35.mlp.down_proj.weight", "visual.blocks.0.attn.qkv.weight"],  # Qwen3-VL, not Qwen3
        "vae": ["bn.running_mean", "encoder.conv_in.weight"],
    }
    signature_shapes = {
        "text_encoder": {"layers.35.mlp.down_proj.weight": (4096, 12288)},  # 8B, not the 4B
        "vae": {"bn.running_mean": (128,)},  # the FLUX.2 VAE's 32 x 2 x 2 statistics
    }
    downloads = [
        Download("diffusion_model", HF_REPO, "diffusion_models/ideogram4_fp8_scaled.safetensors", 9_280_741_285,
                 "fp8 scaled", HF_REV, recommended=True, note=NON_COMMERCIAL,
                 sha256="49a946f1b0f8bcf5eab7d3b1ecc7b453c104e034cb1b592032745692724bd306"),
        Download("diffusion_model", HF_REPO, "diffusion_models/ideogram4_int8_convrot.safetensors", 9_583_465_712,
                 "int8 convrot", HF_REV, note=NON_COMMERCIAL,
                 sha256="a9164002943463b4c7b2abd88c82a488c088acc35762651e4d8604d6ce4a163d"),
        Download("diffusion_model", HF_REPO, "diffusion_models/ideogram4_nvfp4_mixed.safetensors", 5_490_550_037,
                 "nvfp4 mixed", HF_REV, note=NON_COMMERCIAL,
                 sha256="e7923b4b0a1129ae5afcc09e63046185688c8b09eb9a1a748cccdbde5d381609"),
        Download("unconditional_model", HF_REPO, "diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors",
                 9_280_741_293, "fp8 scaled", HF_REV, recommended=True, note=NON_COMMERCIAL,
                 sha256="9b359007dae162cca7591d00868feea733eb7c56e56e3a214a4d5a9a2a07cd60"),
        Download("unconditional_model", HF_REPO, "diffusion_models/ideogram4_unconditional_int8_convrot.safetensors",
                 9_583_465_712, "int8 convrot", HF_REV, note=NON_COMMERCIAL,
                 sha256="cd03ed94f244c9cb705e7d30ca0f40b5f5b004bb20674117adff88d16416c23d"),
        Download("unconditional_model", HF_REPO, "diffusion_models/ideogram4_unconditional_nvfp4_mixed.safetensors",
                 5_490_550_037, "nvfp4 mixed", HF_REV, note=NON_COMMERCIAL,
                 sha256="639e37bd1dd7ee35e23c7cfccf93a518ddc7f4587818956ec42b31e659fd6ac0"),
        Download("text_encoder", HF_REPO, "text_encoders/qwen3vl_8b_fp8_scaled.safetensors", 10_588_637_512,
                 "fp8 scaled", HF_REV, recommended=True,
                 sha256="4ba424cf62e51392e4d1a39933e803706f4e823c1065f36aaf149c6453f66bcd"),
        Download("text_encoder", QWEN_REPO, "text_encoders/qwen3vl_8b_int8_convrot.safetensors", 9_350_798_360,
                 "int8 convrot", QWEN_REV,
                 sha256="8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"),
        Download("text_encoder", QWEN_REPO, "text_encoders/qwen3vl_8b_bf16.safetensors", 17_534_334_616, "bf16",
                 QWEN_REV, sha256="68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9"),
        Download("text_encoder", HF_REPO, "text_encoders/qwen3vl_8b_nvfp4.safetensors", 6_305_221_764, "nvfp4",
                 HF_REV, sha256="e462e9e0c3b9313ae17f82040d7c77beb92d7aef3e40692d7803228dab7c3b98"),
        Download("vae", HF_REPO, "vae/flux2-vae.safetensors", 336_211_292, "bf16", HF_REV, recommended=True,
                 sha256="868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"),
    ]

    def __init__(self, profile: dict, device: torch.device, log=print):
        super().__init__(profile, device, log)
        self.tokenizer = None
        self.text_encoder = None
        self.text_projection = None
        self.vae = None
        self.uncond = None  # the unconditional model, loaded for the first sample
        self.uncond_swapper = None
        self._polish_below = -1.0  # noise level under which a sample's steps guide at the polish scale
        self._shift = torch.tensor(LATENT_SHIFT).view(1, -1, 1, 1)
        self._scale = torch.tensor(LATENT_SCALE).view(1, -1, 1, 1)

    @classmethod
    def validate_profile(cls, profile: dict) -> list[dict]:
        out = super().validate_profile(profile)
        for field, want, other in (("diffusion_model", "cond", "unconditional model"),
                                   ("unconditional_model", "uncond", "conditional (diffusion) model")):
            entry = next((o for o in out if o["field"] == field and o["level"] == "ok"), None)
            path = os.path.expanduser((profile.get(field) or "").strip())
            if entry is not None and file_role(path) not in (None, want):
                entry.update(level="error", message=f"This is the {other}; the two go the other way round")
        return out

    # --- profile ------------------------------------------------------------
    @property
    def preset(self) -> tuple[int, float, float, int]:
        return PRESETS.get(str(self.profile_value(self.profile, "sample_preset", "default")), PRESETS["default"])

    def sample_steps(self) -> int:
        v = self.profile.get("sample_steps")
        return int(v) if v not in (None, "") else self.preset[0]

    def cfg_scale(self, profile_cfg) -> float:
        return float(profile_cfg) if profile_cfg not in (None, "") else CFG

    # --- text -------------------------------------------------------------
    def cache_inputs(self, kind: str, settings: dict) -> dict:
        inputs = super().cache_inputs(kind, settings)
        if kind == "text":  # projected by the diffusion model's text input layers as they're encoded
            inputs["files"] = [*inputs["files"], self.profile.get("diffusion_model")]
        return inputs

    def load_text_encoder(self):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLTextRotaryEmbedding

        tokenizer, config = qwen3vl_8b_tokenizer_and_config()
        text_cfg = config.text_config
        text_cfg._attn_implementation = "sdpa"
        self.log(f"Loading text encoder {self.profile['text_encoder']}")
        loaded = comfy_io.load_state_dict(self.profile["text_encoder"], strip_prefix="model.",
                                          skip_prefixes=("visual.", "lm_head.", "language_model.visual.", "norm."),
                                          device=self.text_encoder_device)
        if "language_model.embed_tokens.weight" in loaded.tensors:  # HF-layout export
            loaded.tensors = {k.removeprefix("language_model."): v for k, v in loaded.tensors.items()
                              if not k.startswith("language_model.norm.")}
            loaded.quant = {k.removeprefix("language_model."): v for k, v in loaded.quant.items()}
        with torch.device("meta"):
            model = Qwen3VLTextModel(text_cfg)
        model.norm = torch.nn.Identity()  # the last layer read is the last one, before the final norm
        materialize(model, loaded, self.dtype, keep_fp8=True, device=None)
        del loaded  # else its tensors stay in RAM beside the streamed copies
        model.rotary_emb = Qwen3VLTextRotaryEmbedding(text_cfg, device=self.device)
        assert_materialized(model)
        self.stream_text_encoder(model).eval()
        self.tokenizer, self.text_encoder = tokenizer, model
        self.text_projection = self._load_projection()

    def _load_projection(self) -> TextProjection:
        """The diffusion model's text input layers alone, from its file, on the GPU."""
        path = self.profile["diffusion_model"]
        prefix, shapes = transformer_shapes(path)
        loaded = comfy_io.load_state_dict(path, include=TEXT_PROJECTION, strip_prefix=prefix or None,
                                          only_prefixed=bool(prefix), device=self.device)
        with torch.device("meta"):
            proj = TextProjection(Ideogram4Config.from_shapes(shapes))
        materialize(proj, loaded, self.dtype, keep_fp8=True, device=None)
        assert_materialized(proj)
        return proj.eval()

    def unload_text_encoder(self):
        self.text_projection = None
        super().unload_text_encoder()

    def tokens(self, prompt: str) -> list[int]:
        """The prompt in the chat template as token ids, its first ``caption_tokens`` tokens only."""
        tok = self.tokenizer
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > self.caption_tokens:
            prompt = tok.decode(ids[: self.caption_tokens])
        text = tok.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                       tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"][:MAX_TEXT_TOKENS]

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """-> (L, 4608) bf16 on the CPU: the templated prompt's tokens, projected for the DiT."""
        from transformers.masking_utils import create_causal_mask

        lm = self.text_encoder
        ids = torch.tensor([self.tokens(prompt)], device=self.device)
        h = lm.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=self.device)[None]
        mask = create_causal_mask(config=lm.config, inputs_embeds=h, attention_mask=torch.ones_like(ids),
                                  past_key_values=None, position_ids=pos)
        rope = lm.rotary_emb(h, pos[None].expand(3, -1, -1))
        taps, wanted = {}, set(TEXT_LAYERS)
        for i, layer in enumerate(lm.layers[: max(TEXT_LAYERS) + 1]):
            h = layer(h, attention_mask=mask, position_ids=pos, past_key_values=None, position_embeddings=rope)
            if i in wanted:
                taps[i] = h[0]
        feats = torch.stack([taps[i] for i in TEXT_LAYERS], dim=-1).reshape(ids.shape[1], -1)  # hidden-major
        return self.text_projection(feats.to(self.dtype)).to("cpu", torch.bfloat16)

    # --- vae --------------------------------------------------------------
    def load_vae(self):
        self.vae = Flux2VAE(self.profile["vae"], self.device, self.log)

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """-> (128, H/16, W/16) fp32 on the CPU, packed and normalised as the model takes them."""
        z = pack(self.vae.encode_raw(pixels).float())
        return ((z - self._shift.to(z.device)) / self._scale.to(z.device))[0].to("cpu", torch.float32)

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        z = latents.to(self.device, torch.float32) * self._scale.to(self.device) + self._shift.to(self.device)
        return self.vae.decode_raw(unpack(z))

    def unload_vae(self):
        self.vae = None
        flux2_vae.unload(None)

    # --- transformer --------------------------------------------------------
    def build_transformer(self, shapes):
        """The DiT without its text projection, which runs with the text encoder (``text_encoder_parts``): the texts it
        gets are projected already, and the unconditional model never sees any."""
        with torch.device("meta"):
            model = Ideogram4DiT(Ideogram4Config.from_shapes(shapes))
        del model.llm_cond_norm, model.llm_cond_proj
        model.compute_dtype = self.dtype
        return model

    def load_unconditional(self):
        """The unconditional model, every block in system RAM and streamed in as it runs."""
        if self.uncond is None:
            path = self.profile.get("unconditional_model") or ""
            if not path:
                raise ValueError("The profile has no unconditional model, which Ideogram 4's samples need")
            self.uncond, self.uncond_swapper = self.load_diffusion_file(path, 1.0, what="unconditional model")
            self.uncond.requires_grad_(False).eval()
        return self.uncond

    @classmethod
    def sequence_tokens(cls, width: int, height: int, frames: int = 1) -> int:
        return (width // TOKEN_PIXELS) * (height // TOKEN_PIXELS) + cls.memory.text_tokens

    def sample_timesteps(self, batch: int, latent_hw, settings: dict) -> torch.Tensor:
        if settings.get("timestep_sampling") == "uniform":
            return torch.rand(batch).clamp(1e-3, 1.0)
        h, w = latent_hw
        mean = mean_for(w * TOKEN_PIXELS, h * TOKEN_PIXELS, TRAIN_MEAN)
        return torch.sigmoid(mean + TRAIN_STD * torch.randn(batch)).clamp(SIGMA_MIN, SIGMA_MAX)

    def _velocity(self, model, noisy: torch.Tensor, sigma: torch.Tensor, texts: list | None) -> torch.Tensor:
        """Dainamo's velocity (noise - clean), (B, 128, h, w), of noisy latents at noise levels ``sigma`` (B,);
        ``texts`` None for the unconditional model."""
        b, c, h, w = noisy.shape
        x = noisy.flatten(2).transpose(1, 2)
        t = (1 - sigma.float()).to(self.device)
        out = model(x.to(self.device), t, (h, w), [x_.to(self.device) for x_ in texts] if texts is not None else None)
        return -out.transpose(1, 2).reshape(b, c, h, w)

    def predict(self, model, noisy, t, text):
        return self._velocity(model, noisy, t, text)

    # --- sampling -----------------------------------------------------------
    def default_shift(self, width, height):
        _, mu, _, _ = self.preset
        return math.exp(mean_for(width, height, mu))

    def default_sigmas(self, steps, width, height):
        _, mu, std, _ = self.preset
        return sampling_sigmas(int(steps), width, height, mu, std)

    @torch.no_grad()
    def sample(self, model, cond, uncond, width, height, steps, cfg, seed, frames=1, images=None, sampler="euler",
               scheduler="default", shift=None, callback=None, init=None, strength=None):
        """The shared sampler, with the preset's last steps guided at the polish scale (counted from the end of this
        run's schedule, their share of it as in the preset)."""
        from ... import sampling

        if init is None:
            sigmas = sampling.make_sigmas(self, scheduler, int(steps), width, height, shift)
        else:
            sigmas = sampling.img2img_sigmas(self, scheduler, int(steps), width, height, shift,
                                             1.0 if strength is None else float(strength))
        n, _, _, polish = self.preset
        k = min(len(sigmas) - 1, max(1, round((len(sigmas) - 1) * polish / n)))
        self._polish_below = sigmas[-1 - k] * (1 + 1e-6)
        x, velocity = self.prepare_sampling(model, cond, uncond, width, height, cfg, seed, images)
        if init is not None:
            x = sampling.noised(init, x, sigmas[0])
        try:
            return sampling.run(sampler, x, sigmas, velocity, callback)
        finally:
            self._polish_below = -1.0

    def prepare_sampling(self, model, cond, uncond, width, height, cfg, seed, images=None):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn(1, TOKEN_CHANNELS, height // TOKEN_PIXELS, width // TOKEN_PIXELS, generator=g).to(self.device)
        scale = float(cfg) if cfg is not None else CFG
        guided = scale != 1
        un = self.load_unconditional() if guided else None

        def velocity(x, s):
            sig = torch.full((1,), float(s), device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = self._velocity(model, x, sig, [cond]).float()
                if guided:
                    w = min(scale, POLISH_CFG) if float(s) <= self._polish_below else scale
                    vu = self._velocity(un, x, sig, None).float()
                    v = vu + w * (v - vu)
            return v
        return x, velocity
