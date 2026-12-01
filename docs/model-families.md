# Model families

| Family | Files a profile needs | Notes |
| --- | --- | --- |
| Krea 2 | Krea 2 Raw or Turbo, Qwen3-VL-4B, Qwen-Image VAE | Train Turbo with Ostris's turbo training adapter; it's on only during training. Can be [finetuned](finetuning.md). |
| MOSS-Image | MOSS-Image Base, Qwen3.5-9B, FLUX.2 VAE (`flux2-vae_small` recommended), and optionally MOSS-Image SFT as the preview model | The ComfyUI single file. Train on Base, as OpenMOSS recommend, and use the LoRA on SFT: with SFT as the profile's [preview model](profiles-and-model-files.md#preview-models), training samples render on it. `flux2-vae_small` is FLUX.2's encoder with the small decoder MOSS-Image was released with, which its developers chose to avoid spots in the pictures; the full FLUX.2 VAE gives the same latents. Trains on its last pretraining stage's noise schedule, whose **Clean-end share** (Advanced training settings) can move more steps to the detail end ([Jobs](jobs.md#clean-end-share)). Samples like the reference pipeline: shift 5, Euler, CFG 3. A LoRA or LoKr can also train the layers outside the blocks ([Jobs](jobs.md#layers-outside-the-blocks)). Can be [finetuned](finetuning.md). |
| Qwen-Image 2.1 | the Qwen-Image 2.1 DiT (base or Turbo), Qwen3-VL-8B, Qwen-Image 2.1 VAE (RGBA) | Images with a source image (from a [source dataset](datasets.md#edit-datasets-sources-and-results), or `_refs`) train as edits, the caption the instruction; images without train text-to-image. Transparent PNGs train as RGBA. Sample cards can add reference images to render an edit. Turbo needs its training adapter. |
| FLUX.2 Klein | FLUX.2 Klein 4B or 9B (Base to train; distilled works too), Qwen3-4B for the 4B or Qwen3-8B for the 9B, FLUX.2 VAE | The text encoder can be a ComfyUI single file or a Hugging Face folder (sharded). The profile's variant sets the sampling defaults: Base 28 steps at CFG 4, distilled 4 steps without CFG. Images with a source image train as edits, as for Qwen-Image 2.1; the Sandbox's Edit workflow takes reference images. The 9B weights are non-commercial. |
| FLUX 3 Image Klein | FLUX 3 Image Klein Base (bf16, int8_convrot or nvfp4), Qwen3-VL-4B, FLUX.2 VAE | Images with a source image (from a [source dataset](datasets.md#edit-datasets-sources-and-results), or `_refs`) train as edits; images without train text-to-image. Sample cards and the Sandbox's Edit workflow take up to 10 reference images. Samples at CFG 4; the distilled (flow-map) file isn't supported. Caption with the [FLUX 3 style](captions.md#the-flux-3-style), which writes captions the way the prompt upsampler the model was trained with does (Model files can download the upsampler itself, for captions). The weights are gated: accept the FLUX Kommunity License on Hugging Face before Download. |
| Ideogram 4 | the Ideogram 4 DiT and its unconditional model (fp8 scaled, int8 convrot or nvfp4), Qwen3-VL-8B, FLUX.2 VAE | Trained on JSON captions: caption with the [Ideogram 4 style](captions.md#the-ideogram-4-style), and lay out sample prompts with the [layout editor](captions.md#layouts). Only the DiT trains; the unconditional model is what samples guide against (CFG 7, then 3 for the last steps, as the reference's presets), and only samples load it, every block streamed from about 9 GB of system RAM. A profile picks the quality (48 steps), default (20) or turbo (12) preset. Non-commercial. |
| MiniMax H3 Image | the MiniMax H3 Image DiT (int8 convrot or bf16), MiniMax H3's Qwen3-VL-32B (NVFP4), MiniMax H3 Image VAE, its training adapter | Text-to-image and editing in one checkpoint. Images with a source image (from a [source dataset](datasets.md#edit-datasets-sources-and-results), or `_refs`) train as edits, the caption naming them `<Picture 1>`, `<Picture 2>`, ...; images without train text-to-image. Distilled to 6 steps without CFG: trains with a training adapter (on only during training), Ostris's (recommended) or Fizgig's, which Fizgig found kept people's likeness instead of drawing caricatures; Dainamo hasn't compared the two, each step on one of the 6 sampling noise levels through its own output head, so there's no timestep sampling to choose, and a narrowed noise range picks which of the 6 train. Its **Clean-end share** can move more steps to the last level, where likeness is made ([Jobs](jobs.md#clean-end-share)). Starts from Fizgig's recipe for it: Automagic v3 at 2.8e-4 with EMA 0.98. Works at 4 to 20 MP: a smaller sample is generated at 4 MP and resized down, as the release does. Samples from the int8 convrot file use comfy-kitchen's INT8 attention, as the file asks and ComfyUI does, so they look like ComfyUI's renders; training doesn't, and without comfy-kitchen samples use PyTorch's attention. Prompts and captions are read as written, up to 4096 tokens: it was trained on detailed English descriptions of the whole image. |
| LTX 2.5 (video + audio) | the 22B DiT (dev or distilled), Gemma 4 12B with LTX's projection, video VAE (diffusion decoder or conv), audio VAE | Trains clips and images; clips with sound train audio too. Sample cards can set a frame count and a first frame. Samples are MP4 with 48 kHz audio. |
| MiniMax H3 (video + audio) | the fl2va or ref2va DiT, Qwen3-VL-32B (NVFP4), video VAE, audio VAE, the variant's training adapter | Trains clips and images; clips with sound train audio too. Trains with Ostris's training adapter for the variant (v3 of each recommended; ref2va's v2, which ai-toolkit uses, is offered too), on only during training: the model is guidance-distilled. A LoRA trains blocks 20-49 of its 50 by default ([Blocks to train](jobs.md#blocks-to-train)), and a **Clean-end share** can move more steps to the detail end ([Jobs](jobs.md#clean-end-share)). Clip steps route half the video tokens past blocks 2-46 by default ([TREAD](jobs.md#token-routing-tread)); photos train in full. Starts from Fizgig's recipe for it: Automagic v3 from 1e-6, rank 16, EMA 0.98. ref2va trains with references from a reference dataset (or `_refs`). Sample cards can set a frame count and a first frame or references. Samples without CFG (it's guidance-distilled), as MP4 with AAC audio; with larryvrh's Turbo LoRA set in the profile, they render with it at 0.75 in 6 steps instead of 20, and never train with it ([Turbo LoRA for previews](profiles-and-model-files.md#turbo-lora-for-previews)). Makes [RefMods](refmods.md). |
| YuE2 (music) | the YuE2-3B single file (int8_convrot) | Trains the acoustic model on songs; LoRAs default to strength 2. See [Music](music.md). |

To find and download these files, see
[Profiles and model files](profiles-and-model-files.md).

**LTX 2.5 dev or distilled:** a LoRA can be trained on either file. The
profile's variant only sets how samples are made: distilled uses its own 8-step
schedule without CFG, dev about 30 steps at CFG 4. Dev is the usual base for LTX
LoRAs.

## Speed and memory on an RTX 3090

Training at LoRA rank 32 with gradient checkpointing:

- **Krea 2**: about 8–9 s/step at 1024 px, peaking at about 18 GB.
- **MOSS-Image**: about 4 s/step at 1024 px, peaking at about 10 GB. A CFG
  sample takes about 110 s at the default 50 steps. With a preview model, each
  round of samples also moves the diffusion model to system RAM and the preview
  model to the GPU, and back.
- **Qwen-Image 2.1** (int8_convrot): about 2 s/step on 512 px edit pairs,
  peaking at about 12 GB. A 1024 px sample takes about 55 s.
- **FLUX.2 Klein** (fp8): a 4B training step at 256 px peaked at 4.9 GB, a 9B
  one at 10.5 GB, with the Qwen3-8B text encoder taking 11.7 GB while captions
  encode. A 512 px sample takes 13 s on the 4B Base at 28 steps, under 2 s on
  the 9B distilled at 4.
- **FLUX 3 Image Klein** (int8_convrot): the 5.6B DiT takes 5.9 GB; a training
  step at 256 px peaked at 6.5 GB, and the projection puts 1024 px at about
  11 GB. A 512 px sample takes 16 s at 28 steps with CFG.
- **MiniMax H3**: about 5.4 s/step on 39-frame clips at 384 px with 40%
  offloaded, peaking at about 20 GB. Offloaded blocks take about 0.4 GB of
  system RAM each (about 8 GB at the default 40%), so two MiniMax jobs in
  parallel need twice that. The model files total about 40 GB.
- **MiniMax H3 Image** (int8_convrot, 40% offloaded, rank 16, with the
  training adapter): about 5 s/step at 1024 px, 14 s/step at 2048 px, and
  10 s/step on 1024 px edits with one source, peaking at about 21 GB while
  captions encode (up to 23 GB for a Sandbox edit with ten references). A
  6-step sample takes about 25 s at 2048 px, 38 s for an edit with one
  reference; smaller samples are generated at 4 MP and take as long.
- **LTX 2.5** (int8_convrot, 60% offloaded): about 4.5 s/step on 25-frame clips
  at 384 px (rank 16), with about 11 GB of blocks in system RAM. Caption
  encoding needs about 19 GB of VRAM unless Low VRAM is on.
- **YuE2**: about 0.21 s/step on 20 s clips, peaking at about 2.3 GB; a
  1500-step job took under 8 minutes.

See [Memory](memory.md) for offloading and Low VRAM.

## Weight formats

Each model file can use any of these, and a profile's files can mix them.

| Format | Stored on the GPU as |
| --- | --- |
| bf16 / fp16 / fp32 | bf16 |
| ComfyUI `fp8_scaled` (per-tensor or per-row scale; current `weight_scale` and older `scale_weight` names) | fp8 |
| ComfyUI `int8_tensorwise` (per-row scale) | int8 |
| ComfyUI `int8_tensorwise` with convrot (block regular-Hadamard rotation) | int8, input rotated at runtime |
| ComfyUI `nvfp4` (E2M1 codes, swizzled E4M3 block scales, optional AWQ `pre_quant_scale`) | nvfp4, expanded per matmul |

MXFP4, GGUF and block-wise scaled fp8 aren't supported yet. The profile form
flags them, and loading them fails with a clear error rather than producing
wrong weights.

## Licenses

No ComfyUI code is included; see `THIRD_PARTY_NOTICES.md`. Dainamo ships no
weights. Whether you may run a model is between you and its license.

- **LTX 2.5**: the LTX-2.x Community License. Entities with $10M or more in
  annual revenue need a paid license from Lightricks for anything beyond
  non-commercial testing and research, and a shared LoRA must carry the
  agreement and its use restrictions.
- **Qwen-Image 2.1**: the Qwen Research License. Non-commercial use only, and a
  distributed model trained with it must say "Built with Qwen".
- **YuE2**: CC BY-NC 4.0, plus a permission (2026-09-16) letting individuals,
  such as creators and musicians, use the weights free of charge and sell the
  songs they make. Companies need a commercial license from M-A-P. A shared LoRA
  likely counts as adapted weights, which CC BY-NC's attribution and
  non-commercial terms cover.
- **MiniMax H3**: the MiniMax H3 Community License (see `NOTICE`). Its grant
  excludes the EU, the UK, South Korea and the US, and it bans using MiniMax H3
  or its outputs to improve other models.
- **MiniMax H3 Image**: its own agreement, the MiniMax-H3-Image Community
  License (in `dainamo/engine/families/minimax_h3_image/`), with the same
  territories and ban as MiniMax H3's. It's stricter on business: MiniMax's
  written authorization is needed once you and your affiliates make over
  US$1M a year (MiniMax H3's is US$20M), or to offer it as a hosted service to
  anyone. A LoRA is a Model Derivative: share it with the agreement and its
  NOTICE line. Dainamo writes that notice into every MiniMax H3 Image LoRA's
  metadata (`modelspec.license` and `license_notice`); ComfyUI ignores both.
- **FLUX.2 Klein**: the 4B models (Base and distilled) are Apache 2.0. The 9B
  models are under the FLUX Non-Commercial License: non-commercial and
  non-production use only, and a shared LoRA is a derivative under it.
- **Ideogram 4**: the Ideogram 4 Non-Commercial Model Agreement (in
  `dainamo/engine/families/ideogram4/`). Non-commercial use only, and a LoRA is
  a Model Derivative under it: share it under the same agreement, with its
  attribution notice. Dainamo writes that notice into every Ideogram 4 LoRA's
  metadata (`modelspec.license` and `license_notice`), so it travels with the
  file; ComfyUI ignores both.
- **FLUX 3 Image Klein**: the FLUX Kommunity License. Non-commercial use for
  everyone; a "Qualifying User" (you and your affiliates under US$5M in yearly
  revenue) may also sell the images, with content filtering or review and the
  AI disclosures the law requires. A LoRA is a derivative: share it with the
  license and its attribution notice, and say it's modified. The license bans
  using the model or its images to improve other models.
