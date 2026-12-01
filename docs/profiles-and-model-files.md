# Profiles and model files

The **Models** page has three tabs: **Profiles**, **Model files** and
**Merge & extract**.

## Profiles

A profile names the files to train with: the diffusion model, text encoder, VAE
and an optional training adapter. Any precision and file name works. The form
reads each file's tensors, so a wrong file is caught before training. Profiles
are grouped by model family in every profile dropdown.

**New profile**, on the Profiles tab, starts one. Each profile's card shows its
family and files. **Search** matches profile names, families and file names, so
it finds the profiles that use a file; the family menu shows one family's
profiles. A card's **⋯** duplicates or deletes the profile. Deleting leaves the
model files, and jobs made with it keep their settings.

**Browse** opens your computer's own file dialog when the browser runs on the
same computer as Dainamo, on a desktop (on Linux it needs `zenity` or
`kdialog`). Only the file's location is kept; nothing is uploaded. From another
device, or where there's no dialog to show, Browse opens Dainamo's own file
browser instead, listing the server's folders. Every Browse button in Dainamo
works this way.

Each file field has a **Download** button, and lists matching files on this
machine when it's empty or the file is wrong; one from the Hugging Face cache is
tagged **HF cache**. You can save the profile while its download runs.

**Training adapter** also shows a chip for each adapter made for the model (and
its variant), named by who made it: MiniMax H3 Image's **Ostris · v1** and
**Fizgig**, for example. A chip for a file on this machine puts it in the field;
one with a download icon isn't here yet, and opens its download. The adapter in
use is highlighted, and **Recommended** marks Dainamo's pick.

**Turbo models** (Krea 2 Turbo, Qwen-Image 2.1 Turbo) need Ostris's training
adapter: training one without it breaks its few-step sampling. A profile whose
diffusion model's file name contains "turbo" and has no adapter gets a warning.
**MiniMax H3** and **MiniMax H3 Image** are distilled too, and train with their
adapters likewise: each H3 variant has its own (fl2va's, ref2va's), and a
profile without one, or with another model's, gets a warning. Use **Download**
to put the adapter in your `loras` folder. An `owner/repo/file`
path also works, but downloads into the hidden Hugging Face cache, where ComfyUI
doesn't look.

### Preview models

A **Preview model** (MOSS-Image) is a model training samples render on instead
of the diffusion model, with the LoRA as it is at that step: train on MOSS-Image
Base, as OpenMOSS recommend, and see the LoRA on SFT, the model it's used on.
It loads at the first sample; while samples render the diffusion model waits in
system RAM, and between them the preview model does (about 5 GB for SFT's int8
file, 10 GB for bf16), which the memory estimate counts. Leave it blank to
sample on the diffusion model. A finetune's samples always render on the model
it trains. The concept bleed check still renders on the diffusion model; the
likeness score's floor renders on the preview model, as the samples do. A
MOSS-Image profile with SFT as its diffusion model, or Base as its preview
model, gets a warning.

### Turbo LoRA for previews

A **Turbo LoRA for previews** (MiniMax H3) is a LoRA that training samples
render with on top of the one being trained: larryvrh's MiniMax-H3 Turbo LoRA,
at **Turbo LoRA strength** (0.75) in **Sample steps with the Turbo LoRA** (6)
instead of Sample steps (20). It's on only while samples render: never in
training steps, validation loss, the concept bleed check or the saved LoRA. It
waits in system RAM and is on the GPU only while samples render, which the
memory estimate counts (about 0.8 GB). A finetune's samples render without it.
Opening a sample in the Sandbox adds it at its strength and steps, so the render
matches. Its card recommends the `_ema` file, which **Download** marks; Fizgig
uses the other one.

The Turbo LoRA also changes each block's AdaLN (the timestep modulation). The
pruned H3 files have no full timestep embedding for those rows to read, so the
first time they're applied to a pruned file (in training samples or the
Sandbox) Dainamo reads the time embedder of the variant's unpruned file from
Comfy-Org/MiniMax-H3 (about 63 MB, by range requests, not the 34 GB file),
works out its output on the pruned file's 1025-step table and keeps that (11 MB)
in `HF_HOME/dainamo`.

If the Turbo LoRA can't go on whole, training samples render without it, at
Sample steps, for the rest of that run, and the job's log says why. That covers
a missing file, a file that's for another model, and no network for that first
fetch. A Turbo LoRA missing some of its layers would render badly in 6 steps, so
it's never applied in part. Starting the job again tries once more. A sample
that rendered without it opens in the Sandbox without it too; the Sandbox
itself says what failed when it can't apply a LoRA.

[Merge & extract](merge-and-extract.md), the third tab, merges LoRAs and
extracts them from finetuned models.

## Model files

**Model files**, the Models page's second tab, shows what each family needs
and which of those files you have. It searches two places, and the files your
profiles use:

- the ComfyUI models folder: `diffusion_models` or `unet`, `text_encoders` or
  `clip`, `vae`, `loras` and `checkpoints`;
- the Hugging Face cache (`HF_HUB_CACHE`, else the `hub` folder in `HF_HOME`,
  else `~/.cache/huggingface/hub`), each repo at the version its `refs/main`
  names.

Files are recognised by their contents, whatever they're called.

In the Hugging Face cache, a folder of shards (one with
`model.safetensors.index.json`) is one model, named after its repo, such as
`Qwen/Qwen3-4B`. A diffusers pipeline's subfolders are models too
(`owner/repo/text_encoder`), and so is any other `.safetensors` file. What it
finds there is text encoders, VAEs in a layout Dainamo reads, and single-file
models such as ComfyUI's and Black Forest Labs' releases. Diffusion models in
the diffusers layout (a pipeline's `transformer/` folder) aren't found: their
tensors have other names. A repo still downloading is skipped until its shards
are all there. Files from the cache are tagged **Hugging Face cache**, with
their repo, and picking one in a profile puts in its path (the repo folder, for
a folder of shards).

**Model folder**, at the top, is the one place the models folder is set
(Settings links here). Until it's set, only the Hugging Face cache and your
profiles' files are searched, and it offers the folder your profiles' files are
in: **Use this folder** sets it, or **Choose another**. The card also shows the
cache's path, and whether this machine is signed in to Hugging Face.

Each family's card says whether its required files were found. A field with
more than one file found lists them under **View files**; hover a file for its
path and precision. **Search** matches families, fields and file names, and the
status menu shows only the families that are ready, missing files, or not
checked. **Create profile** starts a profile with a family's files filled in,
taking the models folder's file where both places have one. A row no profile
uses is marked optional: FLUX 3 Image Klein's **Prompt upsampler**, for
captions (see [The FLUX 3 style](captions.md#the-flux-3-style)).

The **Upscalers** card lists the files in the models folder's `upscale_models`
and what each one is, and downloads Real-ESRGAN and SeedVR2 into it (see
[Upscaling](upscaling.md)).

### Downloads

The download button beside a field gets a file from Hugging Face in a precision
Dainamo can read (the recommended one is marked), into the models folder's
subfolder for its kind, so ComfyUI sees it too. Downloads never go into the
Hugging Face cache, where ComfyUI doesn't look. You can choose another folder. A
file already in the cache counts as on this machine, so it isn't downloaded
twice.

- Files come from a pinned commit of their repo, so a later change to the repo
  can't swap them.
- Free space is checked first, leaving 2 GB spare.
- Downloads run one at a time into a `.part` file, renamed once its size and
  SHA-256 match Hugging Face's. A paused or cut-off download resumes where it
  stopped, even after a restart.
- Some files are gated (FLUX.2 Klein 9B, FLUX 3 Image Klein, LTX 2.5): accept
  the terms on the repo's Hugging Face page, and sign in on this machine before
  starting Dainamo, with `hf auth login` or by setting `HF_TOKEN`. LTX 2.5's
  repo publishes no checksums, so its files are checked by size and header
  only.

New releases appear only once they're added to the family's driver
(`downloads`).

A text encoder can also be a Hugging Face folder of shards (one with
`model.safetensors.index.json`, or a `models--owner--repo` folder of the
Hugging Face cache). Model files finds the ones in the cache; type the path of
one elsewhere into the profile. FLUX.2 Klein's Qwen3-4B and Qwen3-8B load that
way straight from `Qwen/Qwen3-4B` and `Qwen/Qwen3-8B`.

## Files bundled, and files fetched on first use

Most families also need a tokenizer, chat template and configs from their
Hugging Face repo. Krea 2's, MOSS-Image's and Qwen-Image 2.1's ship with the
app (`dainamo/assets/`, about 45 MB), so those families run without a network
from the first job. MiniMax H3's (which MiniMax H3 Image shares) are downloaded the
first time a job or the Sandbox uses it, then read from the Hugging Face cache, so later jobs run
offline: its license doesn't allow bundling them. The same goes for DINOv2
(concept bleed), Whisper, and a training adapter given as `owner/repo/file`.
MiniMax H3's time embedding for a Turbo LoRA's AdaLN rows on a pruned file is
fetched once too (see [Turbo LoRA for previews](#turbo-lora-for-previews)).
LTX 2.5 and YuE2 need none.

Each repo is pinned to a commit (`REVISIONS` in `dainamo/engine/hf_assets.py`),
so an update can't change how captions are read partway through a project.

See [Model families](model-families.md) for what each family needs and the
weight formats Dainamo reads.
