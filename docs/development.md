# Development

## Layout

```
dainamo/
  engine/                 training engine (runs as a subprocess per job)
    comfy_io.py           safetensors reader for ComfyUI formats (fp8_scaled, comfy_quant) and their per-layer runtime hints
    int8_attention.py     comfy-kitchen's INT8 attention, for samples of checkpoints whose hints ask for it
    fp8_linear.py         frozen fp8 Linear, dequantized on the fly
    offload.py            layer offloading, Low VRAM streaming, parking models and optimizer state in RAM
    memory.py             VRAM and system RAM projection from file headers
    lora.py               LoRA and LoKr networks + frozen adapters, ComfyUI key formats
    finetune.py           full finetuning and saving whole models
    extract.py            LoRAs extracted from a finetune
    merge.py              LoRAs merged into one, or cut to a smaller rank
    dataset.py            discovery, aspect buckets, caption/trigger handling
    cache.py              the shared cache of encoded training data (latents and text conditions)
    trainer.py            family-agnostic training loop
    run.py                subprocess entry point: training, checkpoint evaluation, RefMods, extraction, merges
    evaluation.py         checkpoint evaluation: validation loss, the best-checkpoint picker, concept bleed
    ema.py                an exponential moving average of the trained weights, used for saves and samples
    muon.py               the Muon optimizer (orthogonalised momentum), for torch before 2.9's torch.optim.Muon
    automagic3.py         Automagic v3, the self-adjusting optimizer, vendored unchanged from ai-toolkit
    slider.py             concept sliders: their settings and training step
    refmod.py             RefMods: MiniMax H3 references saved as files, in ComfyUI-MiniMaxH3Mod's format
    sampling.py           flow-matching samplers and noise schedules
    sandbox.py            the Sandbox worker: keeps a profile's models loaded between generations
    media.py              writing samples and generations: PNG, MP4 with audio, MP3
    transcribe.py         Whisper speech-to-text for Auto-Caption (a subprocess)
    textgen.py            text encoders that write captions, and their OpenAI-style server
    hf_assets.py          tokenizers and configs from Hugging Face, pinned to a commit
    upscale.py            upscalers: what each file of upscale_models is, loading one, fitting sizes
    similarity.py         likeness: DINOv2 features, a dataset's concept, the sample meter, and the server's measuring process
    upscalers/            pixel.py (the spandrel architectures, tiled) and seedvr2/ (the SeedVR2 3B port)
    families/             one driver per model family, each in its own folder (driver.py, model code, any license file)
      base.py             driver interface
      __init__.py         the registry, in the order the UI lists families; drivers load on first use
      flux2_vae.py        the FLUX.2 VAE, shared by MOSS-Image, FLUX.2 Klein, FLUX 3 Image Klein and Ideogram 4
      krea2/              Krea 2
      flux2_klein/        FLUX.2 Klein 4B and 9B
      flux3_klein/        FLUX 3 Image Klein
      ideogram4/          Ideogram 4: the DiT, its JSON captions (caption.py), latent statistics, license
      moss_image/         MOSS-Image
      qwen_image_2/       Qwen-Image 2.1, with its RGBA VAE
      ltx2/               LTX 2.5: diffusers' LTX-2 classes loaded from ComfyUI files
      minimax_h3/         MiniMax H3: transformer (and its PDD heads), sequence packing, text encoder, video, image and audio VAEs
      minimax_h3_image/   MiniMax H3 Image: its driver on MiniMax H3's model code, and its license
      yue2/               YuE2 (music)
  assets/                 bundled copies of those for the families whose licenses allow it, and FLUX 3's upsampler prompts (see its README)
  server/
    app.py                FastAPI app: middleware, routers, the built web UI
    routes/               the API, one module per area (system, profiles, models, datasets, clips, jobs, presets, sandbox, refmods, upscale, similarity, llm, tools)
    validation.py         job settings checks
    db.py                 SQLite store and its schema migrations
    queue.py              job queue: launches training processes onto GPUs
    procs.py              starting, finding and stopping worker processes (Linux and Windows)
    sandbox.py            the Sandbox worker process
    notify.py             webhooks when a job ends
    hardware.py           GPU, CPU and RAM readings
    auth.py               sign-in for remote access
    native_dialog.py      Browse's file dialog: the computer's own, for a browser on the same machine
    captioner.py          Auto-Caption and Enhance prompt requests
    llama_server.py       the caption server Dainamo runs (llama-server or textgen)
    dataset_check.py      the dataset health check
    clip_split.py         Split into clips, and the plan the clip editor changes
    media_download.py     Add from URL (yt-dlp)
    model_files.py        Model files: finding model files, and downloading them
    export.py             datasets exported as one .zip, streamed as it's made
    job_transfer.py       Export and Import a job, to carry it on on another machine
    outputs.py            finished LoRAs and models put in the output folder
  fsutil.py               file helpers shared by the server and the training processes
  webui.py                whether web/dist is up to date with its source (for the launchers)
scripts/measure_memory.py measures a family's activation memory for the projection
web/                      React + Vite UI (built into web/dist)
docs/                     these documents, and the screenshots in docs/screenshots/
data/                     database, uploaded datasets, job outputs (data/jobs/<name>_<id>/)
output/                   finished LoRAs and finetuned models (dainamo/server/outputs.py; Settings can move it)
```

**Database.** To change the schema, add a step to the end of `MIGRATIONS` in
`dainamo/server/db.py` (SQL or a Python function); never edit a released step.
On startup the database is backed up to `data/dainamo.db.v<N>.bak`, then each
new step runs once, in a transaction.

**Memory internals.** Pinned RAM comes in shared slabs sized per model, since
PyTorch rounds each pinned allocation up to a power of two. Low VRAM moves each
block's saved input to pinned RAM on a side stream and prefetches it one block
ahead of backward. A finetune steps each weight's optimizer inside backward on
an fp32 copy, written back to bf16 with stochastic rounding. Its offloaded
blocks are swapped through `.data`, so the optimizer keeps the same parameters,
and a block that was stepped is copied back to RAM on the side stream when it's
swapped out.

## Adding a model family

Subclass `FamilyDriver` in `dainamo/engine/families/<name>/driver.py`, and
register it in `families/__init__.py`. A driver declares:

- its profile fields and LoRA target layers;
- the tensors that identify each file (`signature_keys`, `signature_shapes`) and
  the files Model files can download (`downloads`: repo, pinned commit, size,
  SHA-256);
- how to load the text encoder and VAE, and how to build the diffusion model
  from its tensor shapes (`build_transformer`; the shared loader reads the
  weights and handles offloading), plus the name of its block list;
- for Low VRAM, a text encoder loaded to `text_encoder_device` and passed
  through `stream_text_encoder` (drop the loaded state dict first, or its
  tensors stay in RAM beside the pinned copies);
- what to do with a ComfyUI file's per-layer runtime hints (`apply_runtime_hints`;
  MiniMax H3 turns on INT8 attention for samples where they ask for it);
- its `MemoryProfile`, measured with `scripts/measure_memory.py`;
- the timestep sampling, the forward pass and sampling.

The queue, UI, caching, LoRA saving and resume work unchanged.

## Tests

```bash
uv pip install --python .venv/bin/python pytest   # once
.venv/bin/python -m pytest tests -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs them, and type-checks and
builds the web UI, on every push to master and every pull request. It has no
GPU, so tests that need one, or real model files, skip themselves.

Tests use a throwaway data folder, never `data/`. Header-only copies of model
files (sparse files of a few kilobytes, from `tests/conftest.py`) stand in where
only the header matters.

| File | Checks |
| --- | --- |
| `test_native_dialog.py` | Browse's file dialog: only for a browser on this machine (not through a proxy), each dialog program's command line taking the request as arguments only, a stand-in zenity's choice, cancel and error, one dialog at a time, the routes |
| `test_quant.py` | small ComfyUI-style fp8 and int8/convrot files: loading, forward/backward parity, per-channel scale precision, LoRA gradients. With both Krea 2 Turbo files present, that int8_convrot and fp8_scaled agree layer by layer |
| `test_presets.py` | presets: settings saved by name for a family, checked as a job's, without the job's subject or this machine's datasets; a job's settings saved; replacing a name only when asked; export and import (several at once, skipping what can't be imported, with the reason); a preset that no longer passes saying why |
| `test_quiet_logs.py` | transformers' notice that an optional kernel package isn't installed is quieted, and its other warnings aren't |
| `test_moss.py` | the MOSS-Image DiT and sampling schedule against OpenMOSS's reference code (fetched from Hugging Face), the training noise sampler against the report's eq. (4), the clean-end share (the share drawn, out-of-reach shares, its settings), Base to train and SFT to preview in the download list and the profile's warnings, the extra layers (every other Linear, for a LoRA or a LoKr, applied in full by the Sandbox) |
| `test_automagic.py` | Automagic v3: the vendored file matches ai-toolkit's, its learning rate adapting on a LoRA that learns, its saved state carrying the adapted rate, the trainer reporting that rate, the job settings it takes (its floor; no schedule or warmup) |
| `test_muon.py` | Muon: Newton-Schulz flattening singular values, batched matrices as one at a time, steps against `torch.optim.Muon`'s update, AdamW for what isn't a matrix, its saved state, a LoRA learning with it, jobs taking it |
| `test_qwen_image_2.py` | the Qwen-Image 2.1 DiT against the release's diffusers model (text-to-image, edits with one or two references, padded batches), the sampling schedule, reference sizing, batching of edit and text-to-image items |
| `test_ltx2.py` | the LTX 2.5 driver on a tiny random DiT: training loss with and without audio, on images, image-to-video's clean first frame; sampling with every sampler and schedule; frame and sigma schedules, halo attention against diffusers' mask, the log-mel input. With the real files, that every tensor maps onto diffusers' modules |
| `test_flux2_klein.py` | the FLUX.2 Klein transformer against small copies of the reference (4B and 9B shapes, reference tokens), the Qwen3 text embedding and 512-token padding, the schedule against diffusers' scheduler, profile checks (text encoder size vs model, Qwen3-VL rejected), the download list |
| `test_flux3_klein.py` | the FLUX 3 Image Klein DiT against the reference on a small config (CFG packs, mixed reference layouts, fused qkv), its text encoding, ids and schedule, flow-map files refused, the download list |
| `test_ideogram4.py` | the Ideogram 4 DiT against a small copy of Ideogram's reference (padded prompts, the unconditional pass, timestep rounding), the text encoding against a tiny Qwen3-VL (chat template, layer taps, projection), the presets' schedules and guidance against the reference loop, latent packing and statistics, JSON captions (the verifier's rules, tidying, Auto-Caption's x-first boxes, the trigger), the unconditional model's loading and projection, the download list. With the real files, their keys |
| `test_minimax.py` | MiniMax H3's packed sequences: per-row timesteps, first-frame and reference rows, audio and no audio, that the sampler lands on the clean latent given the true velocity, and the training adapter checked against the variant (and H3 Image's) by its metadata |
| `test_int8_attention.py` | comfy-kitchen's INT8 attention against PyTorch's at thousands of tokens (needs the kernel), used only inside a render, never under grad or with a mask that drops tokens, a failing kernel falling back once; `comfy_attention.config` hints read by the loader and kept out of the weights; MiniMax H3's block attention switched on by them, a small DiT's render staying close |
| `test_preview_lora.py` | a preview LoRA (MiniMax H3's Turbo): on only while training samples render, at its strength and steps, off for training steps, slider images and finetunes, a profile without one sampling as before, counted in the memory estimate while sampling and in RAM, added when a sample opens in the Sandbox, its downloads; H3's AdaLN rows on a full file and a pruned one (through the time grid and the table position), refused cleanly without a time embedding, the grid against the time embedder and kept once fetched, the Turbo LoRA's key layout reaching the blocks, the token refiner and the AdaLN |
| `test_tread.py` | TREAD on MiniMax H3 clip steps, on a tiny random DiT: a routed step equal to its routed tokens skipping the middle blocks (padded prompts, keyframe and reference rows, audio), keeping every token changing nothing, half of each item's target video rows routed and nothing else, photos, validation and samples never routed, LoRA gradients on any blocks, with and without checkpointing, every target token in the loss, the setting's defaults |
| `test_h3_recipe.py` | MiniMax H3's recipe: block lists parsed and tidied, the LoRA on the chosen blocks only with every one still learning, old jobs keeping every block, the clean-end share on each timestep schedule (the share drawn, the shape above 0.5 kept), the defaults passing the server |
| `test_minimax_h3_image.py` | MiniMax H3 Image: the PDD heads' weights on its sigma grid (training and sampling), the final layer's blend and no audio stream, the 6 training sigmas, the noise range and the clean-end share, the recipe's defaults passing the server, edits' reference rows at their own size, masks, the 4 MP canvas and the resize back, that the sampler lands on the clean latent given the true velocity, file signatures against MiniMax H3's, the download list |
| `test_yue2.py` | music: lyrics split from captions, songs cut into clips, music job settings and sample cards, padded composer conditions, a training step reaching the LoRA and its ComfyUI names, the midpoint solver, saved songs and the audio health check. With the real checkpoint, the prompt format, the VRAM projection and the VAE's loudness envelope |
| `test_refmod.py` | RefMod files against the pack's format (standalone, older, audio and bundle files), grid refinement, the token cap and strength, making them from images, clips and sound, sheets and the plan of what's made, the Sandbox's worker making one, reference audio in the prompt, generating with them, RefMod jobs end to end |
| `test_offload.py` | block swapping gives exactly the same outputs and LoRA gradients as a model held on the GPU, and a finetune's streamed blocks the same weights; streamed text encoders (Low VRAM); shared pinned slabs; parking models and optimizer state mid-training; saved activations in RAM giving the same loss and gradients |
| `test_memory.py` | the shared loader with offloading, that projected weight sizes match a loaded model exactly, how each phase's VRAM and system RAM add up, Low VRAM's projections, a preview model in RAM and in the diffusion model's place while sampling |
| `test_finetune.py` | stepping each weight in backward matches a normal optimizer step, stochastic rounding is unbiased, optimizer state saves and loads, saved models keep their source's layout, a finetune job end to end and continued, the same job offloaded giving the same weights, the training adapter applying only while training, the server's finetune rules |
| `test_extract.py` | extracted factors are the best approximation of their rank, a tiny int8 finetune extracted exactly, the Sandbox applying it as the finetune, extract jobs finding their checkpoint, the server's rules |
| `test_merge.py` | an exact merge is the stacked LoRAs, a cut one the best approximation of their sum, kohya files, LoKrs only at a rank, whole changes added up, layers another model has left out, the Sandbox applying a merge as its LoRAs, merge jobs, the Merge & extract routes |
| `test_lokr.py` | LoKr factor splits, a LoKr layer against the full Kronecker product, `lokr_w1`/`lokr_w2` keys saved and loaded, the Sandbox applying LoKr files and explaining the ones it can't, a tiny LoKr job |
| `test_lora_save.py` | saved LoRAs leave out layers whose adapter is zero yet change the model exactly as the whole file does, in Dainamo and in the Sandbox's loader; the resume state keeps every layer; a LoRA with no changes at all is saved whole, a kohya-named training adapter (Fizgig's) applying as its PEFT-named twin |
| `test_slider.py` | the slider step (base predictions with the LoRA off, the guided target, the strength during backward) and a tiny slider job without a dataset |
| `test_sampling.py` | image-to-image schedules (cut to the strength, the noised start, a tiny family keeping or ignoring its input), samplers on Gaussian data with a known solution (Heun and DPM++ 2M converge at second order), DPM++ 2M against k-diffusion, the beta schedule |
| `test_sandbox.py` | Sandbox requests per family and workflow (image-to-image and the hi-res fix among them: pass 1 and final outputs, the second pass's start), GPU rules shared with the queue, the LoRA stack, parking models in RAM, Low VRAM's VAE, checkpoint grids, the step counter, making RefMods (checks, the clip VRAM warning, sheets, listing), the worker's upscale and dataset upscale commands (a long clip in pieces that crossfade, written as it's made, nothing left when it fails) |
| `test_upscale.py` | pixel upscalers: tiles that add up to a whole-image pass, seamless overlaps, odd sizes, greyscale and alpha, fitting to another factor, fp16 overflow, cancelling between tiles, telling files apart; the streaming video writer (written in chunks the same as at once, the sound from the clip, nothing left when it fails). With a GPU and RealESRGAN_x4plus, the real file |
| `test_seedvr2.py` | the SeedVR2 3B port: the DiT against the reference on small grids (windows, shifted windows), window cuts and RoPE at 1080p, the causal VAE whole vs sliced vs tiled, 4n+1 padding, the colour fix, the one-step schedule, the upscaler end to end on tiny models (odd sizes, frame counts, passes that overlap and crossfade, options checked and clamped, cancelling), and the real files' keys |
| `test_upscale_routes.py` | upscaling's routes: the upscalers listed from upscale_models, a run's output or an uploaded file upscaled as a run (the command sent, the run's events), a dataset's small images upscaled one dataset at a time (the plan, progress, cancelling, the worker stopping) |
| `test_similarity.py` | likeness with a stand-in for DINOv2: a dataset's concept and the score of an image against it (against the part of a varied dataset it looks like), near copies and duplicates, the cache embedding only new files, the meter scoring samples against the step-0 render, sound and clips, the measuring process |
| `test_similarity_routes.py` | likeness's routes: a Sandbox run's output against its render without LoRAs, a training sample against its step-0 sample, a file, a dataset's duplicates with thumbnails |
| `test_evaluation.py` | the hold-out split, recommendation rules, deterministic validation loss, bleed normalisation, multi-resolution items and per-dataset settings with their cache keys |
| `test_trainer.py` | a tiny stand-in model on the GPU: a job trains, saves, finishes and continues; Evaluate checkpoints; jobs sharing a dataset's encodings; a job with EMA weights saving the average and carrying it on; samples rendering on a preview model with the LoRA of the step |
| `test_ema.py` | the EMA's warmup decays, swapping the average in and back (also when the body raises), its saved state |
| `test_masks.py` | loss masks: found beside images only, lined up with the crop and flip, in the cache key and the payload, the weighted loss against plain MSE |
| `test_timesteps.py` | the noise range on every family's timestep mode, Min-SNR and cosine-map weights, none applied at a pinned sigma, the Validator drawing inside the range |
| `test_cache.py` | which model files and settings share cache folders, and that a model file is known by its contents |
| `test_hf_assets.py` | Hugging Face files read from the cache offline, downloaded once at the pinned commit, and a clear error offline without them |
| `test_model_files.py` | the families' download lists, the models folder setting, finding files by their contents, downloads pausing, resuming and checking their checksum, gated and impossible downloads, the Turbo-without-adapter warning, FLUX 3's prompt upsampler as an optional row (never MOSS-Image's encoder), the Upscalers card and its downloads into upscale_models |
| `test_dataset_check.py` | each kind of health check problem (loss masks among them), upscaled images' _originals left out and noted, and that a file is read once |
| `test_sources.py` | source datasets: files pairing by name across image types and subfolders, the _refs folder without them, which models take them, the health check's pairing findings, the pairs route, jobs keeping them, the instruction of files without a caption, the VRAM projection counting them |
| `test_clip_split.py` | Split into clips: planning inside shots, cutting at 24 fps with sound, captions and references, cancelling, each video once per epoch |
| `test_clip_editor.py` | the clip editor: a reviewed split cut as planned, then again only where it changed (captions kept, removed clips gone, deleted ones not brought back), crops, splits from before the editor, replanning, checks on edits, and its frames being the clips' own |
| `test_export.py` | exporting datasets: a folder each in one stored .zip, unsafe and repeated names, captions as they are or with the trigger word (a song's on its style tags), masks and references once each |
| `test_job_transfer.py` | Export and Import a job: a round trip as on another machine (datasets keeping their ids and modified times, so cached encodings still match), a dataset already here, another diffusion model starting the job again, a cancelled export leaving nothing, a busy job refused |
| `test_captioner.py` | reading LLM replies: thinking left out, cut-off replies retried, errors reported, the contact sheet fallback; a caption style's system prompt (sent before the image) and its own temperature and max tokens; the time left in a run; a reasoning model asked not to think unless Settings let it, without the request where a server refuses it |
| `test_llama_server.py` | the caption server against a stand-in (`tests/fake_llama_server.py`): command lines, waiting while loading, GPU choice, failed starts with hints, idle stops, handing over the GPU; the text encoder server's GPU rules |
| `test_textgen.py` | which text encoders can write (from header-only copies), FLUX 3's prompt upsampler named from its file, OpenAI messages to chat templates, the server's answers, quantized layers expanded only while there's room. With a GPU, a tiny random Qwen3-VL end to end |
| `test_server.py` | the API: settings, job validation, dataset path sandboxing, the host check, sign-in, notifications against a local webhook, jobs that ended while the server was down, evaluations, continuing and editing jobs, disk use and caches, bulk caption edits, worker processes, Auto-Caption and Enhance prompt through the caption server, the loss curves on Queue cards, the extra-layers switch (which families take it, a restart when it changes), where a new job would start and the VRAM that stays in use on that GPU in each queue mode |
| `test_hardware.py` | GPUs from `nvidia-smi`, CPU names and temperatures on Linux (Intel and AMD sensor drivers) and Windows |
| `test_media_download.py` | Add from URL with a stand-in yt-dlp: the command for each choice, files moved into the dataset safely, playlists, cancelling, updating yt-dlp, the network warning |
| `test_db.py` | schema migrations: fresh databases, pre-versioning ones, backups, failed steps, newer databases refused; new default caption styles joining saved ones once, and the FLUX 3 style keeping the prompt upsampler's rules word for word |
| `test_webui.py` | the launchers rebuild the web UI only when its source changes; its source keeps the settled conventions (no browser dialogs, no em-dashes in copy, two page widths, the page names); the dataset tasks the top bar shows, and when a job can resume |

## Smoke test

`scripts/smoke.py` runs a tiny job per model family on your GPU, through a
Dainamo server with its own temporary data folder, so your queue, datasets and
settings aren't touched. Run it before a release, or when a real run looks
wrong and you want to know whether it's the engine or the settings.

```bash
.venv/bin/python scripts/smoke.py                      # every family you have a profile (or the files) for
.venv/bin/python scripts/smoke.py krea2 yue2 --gpu 1
.venv/bin/python scripts/smoke.py --profile "Krea 2 Turbo"
```

For each family it makes a two-file dataset (images, clips with sound, or
songs), trains a rank-4 LoRA for 20 steps, stops it partway and resumes it, and
checks that:

- the loss is a real number at every step;
- Resume carries on from the step it stopped at;
- the LoRA has no NaN or infinite weights, and training changed them;
- a sample renders;
- the Sandbox matches every layer of the LoRA to the model and generates with it.

It uses your first profile of each family, or the files Model files finds in
your models folder. It won't use a GPU that already has something on it
(`--force` overrides that). A first load of a big model from a slow disk can
take half an hour, so test one family at a time while you work, and all of them
when the GPU is free. YuE2 takes about 2 minutes once its file is cached. If a
check fails, it exits 1 and keeps the temporary folder, with the server's log
and each job's log. CI doesn't run it, since CI has no GPU.
