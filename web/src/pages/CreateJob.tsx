import { useEffect, useRef, useState } from "react";
import { go } from "../App";
import { api, byFamily, type Dataset, type Family, type FamilySources, type Gpu, type JobDetail, type Placement, type Preset, type Profile, type SystemRam } from "../api";
import { type CheckPairs, CheckIssues, PairSummary, useDatasetCheck } from "../components/DatasetCheck";
import { EVAL_DEFAULTS, EvalSettings, evalCost } from "../components/EvalSettings";
import { LayoutButton, isCaption } from "../components/LayoutEditor";
import { LIKENESS_INFO } from "../components/Likeness";
import { REFMOD_CONCEPTS, REFMOD_INFO, RefModAbout, RefModEncoding, refLatentFrames, type RefModEncodingValues } from "../components/MakeRefMod";
import { PairsDialog } from "../components/Pairs";
import { PresetsDialog } from "../components/Presets";
import { IconLayers, IconPlay, IconPlus, IconSave, IconX } from "../components/icons";
import { ConfirmDialog, ImagesInput, Info, Num, ProfileOptions, fmtSize, usePoll, useToast } from "../components/ui";
import { MemoryEstimate, placedTarget, useVramProjection } from "../components/Vram";

type S = Record<string, any>;

const BASE_SETTINGS: S = {
  resolution: 1024, rank: 32, alpha: 32, dropout: 0, learning_rate: 1e-4, optimizer: "adamw8bit",
  lr_scheduler: "constant", warmup_steps: 0, min_lr: 1e-8, steps: 2000, batch_size: 1, grad_accum: 1, max_grad_norm: 1,
  timestep_sampling: "shift", clean_share: 0, caption_dropout: 0.05, flip: false, seed: 42, weight_decay: 0,
  save_every: 250, keep_last: 4, sample_every: 250, sample_prompts: [], sample_width: 1024, sample_height: 1024,
  sample_seed: 42, sample_at_start: true, sample_at_end: true, likeness_enabled: true, gradient_checkpointing: true,
  keep_alpha: true, offload: 0,
  low_vram: false, // stream the text encoder's layers from system RAM too
  // the adapter trained: a LoRA (rank, alpha) or a LoKr (lokr_factor); or the whole model (families with info.finetune)
  network_type: "lora", lokr_factor: 16, finetune_enabled: false,
  extra_layers: false, // also the layers outside the repeated blocks (families with info.extra_layers)
  // masked loss (image families): the loss counts where each image's mask (_masks/<name>.png) is white, and
  // elsewhere at mask_min_weight
  masked_loss: false, mask_min_weight: 0.1,
  // saves, samples and evaluations use an average of the adapter's recent weights (not a finetune's)
  ema_enabled: false, ema_decay: 0.99,
  // the noise levels training draws from (0 clean, 1 pure noise), and each step's loss weighted by its noise level
  timestep_min: 0, timestep_max: 1, loss_weighting: "none", min_snr_gamma: 5,
  // video families
  num_frames: 39, i2v_probability: 0.5, train_audio: true, audio_loss_weight: 1, sample_frames: 39,
  auto_frames: false, // each clip at its own length, up to MAX_CLIP_FRAMES
  // music families: songs train as clips this long (0: whole songs), and samples are this long
  clip_seconds: 30, sample_seconds: 30,
  // optional checkpoint evaluation (off by default)
  ...EVAL_DEFAULTS,
  // concept sliders (families that train them)
  slider_enabled: false, slider_target: "", slider_positive: "", slider_negative: "", slider_strength: 3,
  slider_sample_strengths: "-1, 1", slider_images: 16, slider_preserve: [], slider_keep_layout: true,
  slider_layout_sigma: 0.9,
  // RefMods (families that make them): references encoded once and saved, instead of training
  refmod_enabled: false, refmod_kind: "visual", refmod_mode: "compressed", refmod_size: 1024, refmod_frames: 22,
  refmod_grid: 16, refmod_refine: 500, refmod_merge: false, refmod_max_tokens: 5120, refmod_seconds: 10,
  refmod_concept: "generic", refmod_description: "", refmod_copy_to: "",
};
// the longest a clip trains at (the server's MAX_FRAMES: 10 s at 24 fps)
const MAX_CLIP_FRAMES = 241;
// what switching to a slider sets: it learns one direction, so it needs fewer steps and less rank
const SLIDER_DEFAULTS: S = { steps: 500, rank: 16, alpha: 16, picker_enabled: false };
// a LoKr learns more slowly than a LoRA at the same rate, so it starts at this multiple of the family's rate
const LOKR_LR_SCALE = 2;
// the optimizers whose state fits beside a finetuned model (the server's finetune.OPTIMIZERS)
const FINETUNE_OPTIMIZERS: [string, string][] = [["adafactor", "Adafactor"], ["adamw8bit", "AdamW 8-bit"]];
// what a job makes: a LoRA or a LoKr of its datasets, a slider (always a LoRA; families with info.sliders), a
// finetune of the whole model (families with info.finetune), or a RefMod of them (families with info.refmods),
// which trains nothing
type Kind = "lora" | "lokr" | "slider" | "finetune" | "refmod";
const KINDS: [Kind, string, string][] = [
  ["lora", "LoRA", "Learns the subject or style of your datasets."],
  ["lokr", "LoKr", "Learns the subject or style of your datasets in a Kronecker-product adapter (LyCORIS): a smaller file, which ComfyUI loads like a LoRA. It learns more slowly, so it starts at twice a LoRA's learning rate."],
  ["slider", "Slider", "A LoRA whose strength moves one attribute either way: plus toward one prompt, minus toward another."],
  ["finetune", "Finetune", "Trains every weight of the model itself rather than an adapter beside it: the most it can learn, for many concepts at once or a large dataset. Each save is a new diffusion-model file as big as the model, which ComfyUI loads in place of the original. It needs far more VRAM and disk than a LoRA, and a much lower learning rate."],
  ["refmod", "RefMod", "Your datasets' images and clips, or their sound, encoded once into a reference file, which the reference-to-video model (ref2va) takes as it takes reference images or reference audio, without encoding them again. Nothing is trained: it takes minutes, with only a VAE loaded. ComfyUI loads it with the ComfyUI-MiniMaxH3Mod nodes."],
];
const AUDIO_CONCEPTS: [string, string][] = [
  ["voice", "Voice"], ["singing", "Singing"], ["music_style", "Music style"], ["sound_fx", "Sound effect"],
  ["ambience", "Ambience"], ["generic", "Generic"],
];
const AUDIO_TOKENS_PER_SECOND = 80; // 40 audio latents a second, one token for each in each stereo channel

// what the "i" beside a setting says, for the ones whose name doesn't
const INFO = {
  profile: "The model files to train with (the model, its text encoder and VAE), set up in Models.",
  gpu: "Auto starts the job on whichever of the GPUs chosen in Settings is least busy. Picking one makes the job wait for that GPU.",
  outputName: "What the saved files are called (name.safetensors, name_000250.safetensors, …). Blank: the job's name.",
  saveEvery: "How often a checkpoint is saved, in steps, besides the final one. 0 saves only at the end.",
  keepLast: "How many of the step saves are kept on disk; older ones are deleted as new ones are saved. The final save is always kept. 0 keeps them all.",
  repeats: "How many times each of this dataset's files is used per epoch. Raise it to give a small dataset as much weight as a bigger one.",
  resolution: "The size files train at: each is scaled to about this many pixels squared, keeping its shape, and never enlarged. Select several to train every file at each size, so the LoRA works across sizes. Smaller sizes train faster; the largest sets the VRAM.",
  editCaption: "The edit instruction of this dataset's files that have no caption of their own, for when every pair makes the same edit: \"Make it night\". A file's own caption is used instead where it has one, and the trigger word is added to either. Blank: files without a caption train on the trigger word only.",
  fillCaption: "The caption of this dataset's files that have none of their own. A file's own caption is used instead where it has one, and the trigger word is added to either. Blank: files without a caption train on the trigger word only.",
  captionDropout: "The chance a step trains on a file from this dataset with an empty caption, which keeps the LoRA working without its trigger words. 0 turns it off.",
  flip: "Also trains on a mirrored copy of each file, doubling the items. Leave it off for text, logos or subjects that aren't symmetrical.",
  swap: "Also trains on each song with its left and right channels swapped, doubling the items.",
  learningRate: "How big each update to the LoRA is. Too high and it overcooks (harsh, distorted samples) or falls apart; too low and it barely learns. The model's default is a good start.",
  optimizer: "How each update is worked out. AdamW 8-bit is the usual choice; AdamW keeps its state in full precision and uses more memory; Adafactor uses less; Prodigy finds its own learning rate, so set Learning rate to 1. Muon evens out each update across a layer's directions; its steps are sized like AdamW's, so AdamW's learning rate is a starting point. MOSS-Image was pretrained with it. Automagic v3 (experimental, from ai-toolkit) adapts its own learning rate as it trains, raising it while updates keep pointing the same way and lowering it when they overshoot: Learning rate is where it starts, and the loss chart shows where it has got to. It keeps less state than AdamW 8-bit.",
  minLr: "The lowest learning rate Automagic v3 may adapt down to. A tenth of the learning rate keeps it from slowing to a crawl; 1e-8 is no floor at all. Automagic sets the rate itself, so the LR schedule and warmup don't apply.",
  rank: "How many weights the LoRA has in each layer. Higher can learn finer detail, but makes a bigger file, uses a little more VRAM and overfits small datasets sooner. 16–32 suits most characters and styles.",
  alpha: "Scales the LoRA's effect by alpha ÷ rank: alpha equal to rank is a scale of 1, half of it halves the effective learning rate. If you change rank, change alpha with it to keep the same behaviour.",
  schedule: "How the learning rate changes over the steps. Constant keeps it the same; Cosine and Linear decay lower it to 0 by the last step, which settles the final checkpoints.",
  warmup: "Steps at the start over which the learning rate rises from 0 to its full value, so the first updates aren't too big. 0 starts at the full rate.",
  batch: "Files per step. A larger batch gives steadier updates but uses more VRAM and makes each step slower; an epoch takes fewer steps.",
  audioWeight: "How much the sound's error counts next to the picture's, for clips with sound. 1 weighs them equally; 0 learns nothing from the sound.",
  trainAudio: "Trains the audio part on clips that have sound. Off, only the picture is trained.",
  tread: "TREAD token routing. On each clip's training step a random half of its video tokens skips the middle blocks (2 to 46) and rejoins unchanged, so those blocks work on half the tokens and the step runs faster. Photos always train in full, samples never skip, and the LoRA is an ordinary LoRA. Untick to compare against a plain run.",
  gradAccum: "Adds up this many batches before each update, for the steadiness of a bigger batch (batch size × this) without its VRAM. Each step takes this many times as long.",
  timesteps: "Which noise levels training spends its steps on. Each model starts on the option that suits it; Uniform spreads the steps evenly over all noise levels.",
  dropout: "Randomly zeroes this share of the LoRA's input in each layer during training, which can stop it memorising a small dataset. 0 turns it off; 0.05–0.1 is typical.",
  maxGradNorm: "Caps the size of each update, so one unusual batch can't knock training off course. 0 turns the cap off; 1 is the usual value.",
  weightDecay: "Pulls the LoRA's weights slightly toward zero at every update, which can curb overfitting. 0 turns it off.",
  autoFrames: "Trains each clip at its own full length, up to 241 frames (10 s), instead of cutting longer ones to one clip length; none is ever sped up or slowed down. VRAM is set by the longest clip, so long clips need more of it.",
  checkpointing: "Recomputes parts of the model during the backward pass instead of keeping them in VRAM: much less VRAM for somewhat slower steps. Leave it on unless the VRAM projection shows room to spare.",
  keepAlpha: "Images with an alpha channel train as RGBA, so the LoRA keeps their transparency. Off, they're composited over white.",
  sampleAtEnd: "Renders the sample prompts after the last step. When the last step falls on the Sample every schedule (2000 steps, every 500), it's sampled either way.",
  sampleAtStart: "Renders the sample prompts before the first update, so they show the base model: a baseline to compare the later samples with.",
  maskedLoss: "Trains on part of each image: a greyscale mask at _masks/<name>.png beside each image, white where the loss counts and black where it doesn't. Images without one train as usual.",
  maskWeight: "How much the loss counts where a mask is black. 0 ignores those parts entirely; a little (0.1) keeps the LoRA from drifting there.",
  ema: "Saves, samples and evaluations use an average of recent weights, which is steadier than any single step; training itself carries on from the live weights.",
  emaDecay: "How slowly the average follows training: 0.99 averages about the last 100 steps, 0.999 about the last 1000. Higher is smoother but lags further behind.",
  cleanShare: "The share of training steps on nearly clean images (noise below 0.5), where faces and fine detail are learned; the rest go to layout and composition. 0 keeps the model's own share (shown below the box). A likeness LoRA may learn faster with more: 30–40% on MOSS-Image, 50–75% on MiniMax H3 Image. A style may not need it.",
  noiseRange: "The noise levels training steps are drawn from: 0 is the clean image, 1 is pure noise. Narrowing it focuses training: e.g. 0.3 to 1 for composition and style, 0 to 0.5 for detail.",
  lossWeighting: "How much each step's loss counts by its noise level. Min-SNR caps how much low-noise steps count, and counts the noisiest ones little too; the cosine map is SD3's weighting, a gentler lean toward the middle levels. None counts every step the same.",
  minSnrGamma: "Min-SNR's cap: lower counts the low-noise steps less. 5 is the usual value.",
  finetuneLr: "How big each update to the model's weights is. A finetune changes the model itself, so it takes a far lower rate than a LoRA (about a tenth); too high and the model forgets what it knew.",
  finetuneOptimizer: "Adafactor keeps almost no state beside the model, so it fits where AdamW 8-bit, which keeps 2 bytes a weight (as much again as the model), may not. Either way each weight is updated as soon as its gradient is ready, so the model's gradients never all exist at once.",
  refmodTokens: REFMOD_INFO.tokens,
  refmodKind: "Pictures encodes the datasets' images and clips with the video VAE: a subject, a look or a motion to take after. Sound encodes their sound with the audio VAE (sound files, and clips' soundtracks): a voice, singing, a style of music or a sound. The model takes a sound reference only beside a picture one (a reference image or a visual RefMod).",
  refmodSeconds: "How much sound the RefMod holds: the datasets' sound files and clips with sound, each from its start, in order, until there's this much. A generation uses as much of it as the video is long (MiniMax H3 makes up to 10 s), from the start, as the released pipeline does; ComfyUI may use more.",
};

// A sample prompt card. Blank fields fall back to the Sampling defaults (kept as strings so they can be blank).
// Music cards have a length (seconds) and lyrics instead of a size.
type Card = {
  prompt: string; width: string; height: string; seed: string; lora_scale: string; frames: string; seconds: string;
  images: string; lyrics: string;
};
const CARD_FIELDS = ["width", "height", "seed", "lora_scale", "frames", "seconds"] as const;
const blankCard = (): Card => ({ prompt: "", width: "", height: "", seed: "", lora_scale: "", frames: "", seconds: "", images: "", lyrics: "" });

function toCards(list: unknown): Card[] {
  if (!Array.isArray(list)) return [];
  return list.map((c: any) => {
    if (typeof c === "string") return { ...blankCard(), prompt: c }; // older jobs: plain prompt strings
    const card = blankCard();
    card.prompt = String(c?.prompt ?? "");
    for (const k of CARD_FIELDS) card[k] = c?.[k] == null ? "" : String(c[k]);
    card.images = Array.isArray(c?.images) ? c.images.join(", ") : String(c?.images ?? "");
    card.lyrics = String(c?.lyrics ?? "");
    return card;
  });
}

function fromCards(cards: Card[]) {
  return cards.filter((c) => c.prompt.trim()).map((c) => {
    const out: Record<string, unknown> = { prompt: c.prompt.trim() };
    for (const k of CARD_FIELDS) if (c[k].trim() !== "") out[k] = Number(c[k]);
    const images = c.images.split(",").map((p) => p.trim()).filter(Boolean);
    if (images.length) out.images = images;
    if (c.lyrics.trim()) out.lyrics = c.lyrics.trim();
    return out;
  });
}

const STORE = "dainamo.lastJob";
export const CLONE_KEY = "dainamo.cloneJob";

function load<T>(k: string): T | null {
  try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : null; } catch { return null; }
}

// settings about the last job's subject rather than how to train: a new job starts without them (a duplicated or
// edited job keeps its own)
const ITS_OWN = ["sample_prompts", "slider_target", "slider_positive", "slider_negative", "slider_preserve", "refmod_description",
  "val_dataset"];

/** The last job added (``STORE``), as a new job's form starts from it: without ``ITS_OWN``. */
function lastJob(): any {
  const last = load<any>(STORE);
  if (last?.settings) for (const k of ITS_OWN) delete last.settings[k];
  return last;
}

/** The profile a job trained with: by its id, or by name for a job from before configs kept the id. */
export function jobProfile(cfg: any, profiles: Profile[]): Profile | undefined {
  return cfg?.profile_id ? profiles.find((p) => p.id === cfg.profile_id) : profiles.find((p) => p.name === cfg?.profile_name);
}

/** What the form starts from to duplicate or edit a job: its config's names, profile (``jobProfile``), settings
 * and datasets. */
export function formOf(cfg: any, profiles: Profile[]) {
  return {
    name: cfg.name, output_name: cfg.output_name || "", profile_id: jobProfile(cfg, profiles)?.id,
    settings: cfg.settings,
    // jobs from before per-dataset settings use the job's resolution, flip and dropout for every dataset
    datasets: cfg.datasets.map((d: any) => ({
      id: d.id, repeats: d.repeats, resolution: d.resolution ?? cfg.settings.resolution,
      flip: d.flip ?? cfg.settings.flip, caption_dropout: d.caption_dropout ?? cfg.settings.caption_dropout,
      sources: (d.sources || []).map((x: any) => x.id), caption: d.caption || "",
    })),
  };
}

// a job being edited: the form's starting point, its profile's name, the steps it has trained, and its status
type Edit = { id: string; job: ReturnType<typeof formOf> & { gpu: string }; profileName: string; done: number; status: string };

/** The Create Job form filled in with a job's settings, saving them back to the job. */
export function EditJob({ id, families }: { id: string; families: Family[] }) {
  const [edit, setEdit] = useState<Edit | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Promise.all([api.get<JobDetail>(`/api/jobs/${id}`), api.get<Profile[]>("/api/profiles")]).then(([job, profiles]) =>
      setEdit({ id, job: { ...formOf(job.config, profiles), gpu: job.gpu }, profileName: job.config.profile_name,
        done: job.status_detail?.step || 0, status: job.status }), (e) => setError(e.message));
  }, [id]);
  if (error) return <div className="page"><div className="error-box">{error}</div></div>;
  if (!edit) return <div className="page"><div className="muted">Loading…</div></div>;
  return <CreateJob families={families} edit={edit} />;
}

/** A job's training resolutions: the setting is one number, or a list of them. */
export const resList = (v: unknown): number[] =>
  [...new Set((Array.isArray(v) ? v : [v]).map(Number).filter((n) => n > 0))].sort((a, b) => a - b);

const RES_IMAGE = [512, 768, 1024, 1280, 1536];
const RES_VIDEO = [256, 384, 512, 640, 768];

/** Toggle buttons for one or more training resolutions (at least one stays on). */
function Resolutions(props: { v: unknown; on: (v: number | number[]) => void; video: boolean }) {
  const cur = resList(props.v);
  const opts = [...new Set([...(props.video ? RES_VIDEO : RES_IMAGE), ...cur])].sort((a, b) => a - b);
  const toggle = (r: number) => {
    const next = cur.includes(r) ? cur.filter((x) => x !== r) : [...cur, r].sort((a, b) => a - b);
    if (next.length) props.on(next.length === 1 ? next[0] : next);
  };
  return (
    <div className="field">
      <span>Resolution{cur.length > 1 ? "s" : ""}<Info text={INFO.resolution} /></span>
      <div className="seg res-seg" role="group" aria-label="Training resolutions">
        {opts.map((r) => (
          <button key={r} type="button" className={cur.includes(r) ? "on" : ""} aria-pressed={cur.includes(r)} onClick={() => toggle(r)}>{r}</button>
        ))}
      </div>
    </div>
  );
}

// A dataset in the job: which one, how much it repeats against the others, the sizes it trains at, its own flip
// and caption dropout, the source datasets its files pair with (models that train with them; "" not chosen yet),
// and the caption of its files without one
type DsCard = { id: string; repeats: number; resolution: number | number[]; flip: boolean; caption_dropout: number; sources: string[]; caption: string };

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
const LOSS_WEIGHTINGS: [string, string][] = [["none", "None"], ["min_snr", "Min-SNR"], ["cosmap", "Cosine map"]];
// a number typed into a 0..1 field, kept in range
const unit = (v: number) => Math.min(1, Math.max(0, Number(v) || 0));
// strengths as typed ("0.6, 0.8") that the server takes: 1 to most of them, each -10 to 10
const strengthsOk = (raw: unknown, most: number) => {
  const v = String(raw ?? "").replace(/,/g, " ").split(/\s+/).filter(Boolean).map(Number);
  return v.length >= 1 && v.length <= most && v.every((x) => x >= -10 && x <= 10);
};

/** The health check of a dataset card's dataset, for this model at the card's resolutions (music: clip length);
 * ``onLongest`` hears its longest clip's frames. With ``pairing`` (a model that trains with reference images), it
 * says how many files pair with one from the ``sources`` datasets (or the _refs folder): ``onPairs`` shows them, and
 * ``onPaired`` hears the counts. */
function CardCheck({ id, resolution, family, frames, seconds, auto, onLongest, pairing, sources, onPairs, onPaired }: {
  id: string; resolution: unknown; family?: string; frames: number; seconds?: number; auto?: boolean;
  onLongest?: (id: string, frames: number) => void;
  pairing?: FamilySources | null; sources?: string[]; onPairs?: () => void; onPaired?: (id: string, pairs: CheckPairs | null) => void;
}) {
  const { result, loading } = useDatasetCheck(id, { resolution: seconds == null ? resList(resolution).join(",") : "", family, frames, seconds, auto,
    references: !!pairing, sources });
  useEffect(() => { if (result) { onLongest?.(id, result.longest_clip || 0); onPaired?.(id, result.pairs || null); } }, [result]);
  if (!result) return loading ? <div className="faint small">Checking the dataset…</div> : null;
  return (
    <div className="stack" style={{ gap: 8, opacity: loading ? 0.5 : 1 }}>
      {pairing && result.pairs && <PairSummary pairs={result.pairs} info={pairing} onShow={onPairs} />}
      <CheckIssues result={result} compact />
    </div>
  );
}


function Sel(props: { label: string; v: string; on: (s: string) => void; opts: [string, string][]; help?: string; info?: string }) {
  return (
    <label className="field">
      <span>{props.label}{props.info && <Info text={props.info} />}</span>
      <select value={props.v} onChange={(e) => props.on(e.target.value)}>
        {props.opts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
      {props.help && <span className="help">{props.help}</span>}
    </label>
  );
}

export default function CreateJob({ families, edit }: { families: Family[]; edit?: Edit }) {
  const toast = useToast();
  const [profiles] = usePoll<Profile[]>("/api/profiles", 0);
  const [datasets] = usePoll<Dataset[]>("/api/datasets", 0);
  const [sys] = usePoll<{ gpus: Gpu[]; ram?: SystemRam }>("/api/system", 0);

  // a duplicated job is read here and cleared once mounted (StrictMode runs this twice, so it can't clear it)
  const [clone] = useState<any>(() => (edit ? edit.job : load<any>(CLONE_KEY)));
  useEffect(() => { if (!edit) localStorage.removeItem(CLONE_KEY); }, []);
  const last = clone || lastJob();

  const [name, setName] = useState(edit ? clone.name : clone ? clone.name + " v2" : "");
  const [outName, setOutName] = useState(edit ? clone.output_name : "");
  const [profileId, setProfileId] = useState<string>(last?.profile_id || "");
  const [gpu, setGpu] = useState<string>(last?.gpu || "auto");
  const [s, setS] = useState<S>(() => {
    // an edited job made through the API before the server filled these in trained without saves or samples
    // along the way: it keeps that rather than taking New job's 250s
    const trainedWith = edit ? { save_every: 0, keep_last: 0, sample_every: 0 } : {};
    const merged = { ...BASE_SETTINGS, ...trainedWith, ...(last?.settings || {}) };
    if (Array.isArray(merged.sweep_strengths)) merged.sweep_strengths = merged.sweep_strengths.join(", ");
    if (Array.isArray(merged.slider_sample_strengths)) merged.slider_sample_strengths = merged.slider_sample_strengths.join(", ");
    // a duplicated job's resolution is all its datasets' together; new datasets start at the first one's
    const first = clone?.datasets?.[0];
    if (first?.resolution != null) merged.resolution = first.resolution;
    if (first?.flip != null) merged.flip = first.flip;
    if (first?.caption_dropout != null) merged.caption_dropout = first.caption_dropout;
    return merged;
  });
  // s.resolution, s.flip and s.caption_dropout are what a newly added dataset starts with (the model's
  // defaults, or the first dataset of the last job)
  const newCard = (): DsCard => ({ id: "", repeats: 1, resolution: s.resolution, flip: !!s.flip, caption_dropout: Number(s.caption_dropout) || 0, sources: [], caption: "" });
  const [dsCards, setDsCards] = useState<DsCard[]>(() => {
    const list: DsCard[] = (Array.isArray(clone?.datasets) ? clone.datasets : []).map((d: any) => ({
      ...newCard(), id: String(d.id), repeats: Math.max(1, Number(d.repeats) || 1), resolution: d.resolution ?? s.resolution,
      ...(d.flip != null ? { flip: !!d.flip } : {}), ...(d.caption_dropout != null ? { caption_dropout: Number(d.caption_dropout) } : {}),
      sources: Array.isArray(d.sources) ? d.sources.map(String) : [], caption: typeof d.caption === "string" ? d.caption : "",
    }));
    return list.length ? list : [newCard()];
  });
  const setDsCard = (i: number, patch: Partial<DsCard>) => setDsCards((cs) => cs.map((c, j) => (j === i ? { ...c, ...patch } : c)));
  // a card's k-th source dataset: choosing none removes it (the first one's "None" leaves none)
  const setSource = (i: number, k: number, id: string) => setDsCards((cs) => cs.map((c, j) => {
    if (j !== i) return c;
    const list = c.sources.length ? [...c.sources] : [""];
    if (id) list[k] = id;
    else list.splice(k, 1);
    return { ...c, sources: list };
  }));
  // how each card's dataset pairs with its source images, as its health check found (null: nothing pairs)
  const [paired, setPaired] = useState<Record<string, CheckPairs | null>>({});
  const notePaired = (id: string, p: CheckPairs | null) => setPaired((m) => (JSON.stringify(m[id]) === JSON.stringify(p) ? m : { ...m, [id]: p }));
  const [pairsOf, setPairsOf] = useState<{ id: string; name: string; sources: string[]; video: boolean; caption: string } | null>(null);
  const [cards, setCards] = useState<Card[]>(() => {
    const c = toCards(last?.settings?.sample_prompts);
    return c.length ? c : [blankCard()];
  });
  const setCard = (i: number, patch: Partial<Card>) => setCards((cs) => cs.map((c, j) => (j === i ? { ...c, ...patch } : c)));
  const [busy, setBusy] = useState(false);
  // saving an edit that starts a job that has trained again from step 0: why, to confirm
  const [restartAsk, setRestartAsk] = useState("");
  const set = (k: string) => (v: any) => setS((x) => ({ ...x, [k]: v }));
  const [presetsOpen, setPresetsOpen] = useState(false);

  const profile = profiles?.find((p) => p.id === profileId);
  const family = families.find((f) => f.id === profile?.family);
  // the model family's recommended settings go in when the form first shows a family its settings aren't from (a
  // first job, or the last job's profile gone, or another family's), and on switching to another family. Settings
  // remembered from the last job of this family stay (the timestep mode corrected if the model hasn't it), and so do
  // an edited or duplicated job's
  const lastFamily = useRef<string | null>(null);
  useEffect(() => {
    if (!family) return;
    const modes = family.timestep_modes.map((m) => m[0]);
    const remembered = !clone && load<any>(STORE);
    // (a job remembered before the family was kept with it: its profile's)
    const mine = !!clone || (!!remembered && (remembered.family ? remembered.family === family.id : remembered.profile_id === profileId));
    if (lastFamily.current !== null ? lastFamily.current !== family.id : !mine) {
      const d = family.training_defaults;
      // the strength sweep brackets the strength the model's LoRAs are used at
      const sweep = [0.6, 0.8, 1, 1.2].map((x) => +(x * (family.lora_strength || 1)).toFixed(2)).join(", ");
      // the recipe settings a family's defaults may set start as New job's, so one model's don't carry to another's
      setS((x) => ({ ...x, offload: 0, sweep_strengths: sweep, ema_enabled: BASE_SETTINGS.ema_enabled,
        ema_decay: BASE_SETTINGS.ema_decay, clean_share: BASE_SETTINGS.clean_share, train_blocks: undefined, ...d,
        ...(!modes.includes(String(d.timestep_sampling ?? x.timestep_sampling)) ? { timestep_sampling: modes[0] } : {}),
        ...(x.network_type === "lokr" && d.learning_rate != null ? { learning_rate: Number(d.learning_rate) * LOKR_LR_SCALE } : {}),
        ...(x.finetune_enabled && family.finetune ? family.finetune : {}) }));
      const res = family.training_defaults.resolution as DsCard["resolution"] | undefined;
      if (res != null) setDsCards((cs) => cs.map((c) => ({ ...c, resolution: res })));
    } else {
      // the form has no field for the samples' frame count (blank cards render it): a new job takes the model's,
      // not one remembered from the last job; an edited or duplicated job keeps its own
      const frames = family.training_defaults.sample_frames;
      setS((x) => ({ ...x, ...(!modes.includes(x.timestep_sampling) ? { timestep_sampling: modes[0] } : {}),
        ...(!clone && frames != null ? { sample_frames: frames } : {}) }));
    }
    lastFamily.current = family.id;
  }, [family?.id]);
  useEffect(() => {
    if (profiles?.length && !profiles.find((p) => p.id === profileId)) setProfileId(byFamily(profiles, families)[0].profiles[0].id);
  }, [profiles]);

  const isVideo = !!family?.media.includes("video");
  const isAudio = !!family?.media.includes("audio");
  const refmod = !!family?.refmods && !!s.refmod_enabled;
  const finetune = !refmod && !!family?.finetune && !!s.finetune_enabled;
  const slider = !refmod && !finetune && !!family?.sliders && !!s.slider_enabled;
  const lokr = !slider && !finetune && s.network_type === "lokr";
  // Automagic v3 adapts its own learning rate, so it takes a floor instead of a schedule and warmup
  const automagic = !finetune && s.optimizer === "automagic3";
  // the family's layers outside its blocks, which an adapter can train too (null: it has none to add)
  const extraLayers = !refmod && !finetune ? family?.extra_layers ?? null : null;
  const extra = !!extraLayers && !!s.extra_layers;
  // the family's repeated blocks, some of which a LoRA or LoKr can train alone (null: it trains them all)
  const blocks = !refmod && !finetune ? family?.blocks ?? null : null;
  // a form without the setting yet: a new job takes the family's choice, an edited or duplicated job from before
  // the setting trained every block
  const trainBlocks = blocks ? String(s.train_blocks ?? (clone ? "" : family?.training_defaults.train_blocks ?? "")) : undefined;
  // TREAD on clip steps (families with info.tread): a form without the setting yet starts it on for a new job, off for
  // an edited or duplicated job from before the setting
  const tread = !!family?.tread && !refmod && !!(s.tread ?? !clone);
  const kind: Kind = refmod ? "refmod" : finetune ? "finetune" : slider ? "slider" : lokr ? "lokr" : "lora";
  // masked loss is for image models (video and music models train on whole frames and songs); a slider learns from
  // its prompts, so neither masks nor the noise range and loss weighting apply to it
  const maskable = !!family && !isVideo && !isAudio && !refmod && !slider;
  const ema = !refmod && !finetune && !!s.ema_enabled; // an average of a finetune's weights would be the whole model again
  const preserve: string[] = Array.isArray(s.slider_preserve) ? s.slider_preserve : [];
  // a slider keeps either its layout or the attributes listed (the attributes stay put while the layout is chosen)
  const keepLayout = !!s.slider_keep_layout;
  // the learning rate follows the network while it's still the other network's default
  const setKind = (to: Kind) => {
    if (to === kind) return;
    // a RefMod keeps the training settings as they are, for switching back
    if (to === "refmod") return setS((x) => ({ ...x, refmod_enabled: true }));
    const d = family?.training_defaults || {};
    const unslide = slider ? { slider_enabled: false, steps: d.steps ?? BASE_SETTINGS.steps, rank: d.rank ?? BASE_SETTINGS.rank, alpha: d.alpha ?? BASE_SETTINGS.alpha } : {};
    // a finetune starts from the family's finetune settings (its learning rate, optimizer and saves kept)
    if (to === "finetune") return setS((x) => ({ ...x, refmod_enabled: false, finetune_enabled: true, bleed_enabled: false, ...unslide, ...(family?.finetune || {}) }));
    // leaving one goes back to the LoRA's
    const unfine: S = finetune ? { finetune_enabled: false, learning_rate: d.learning_rate ?? BASE_SETTINGS.learning_rate,
      optimizer: d.optimizer ?? BASE_SETTINGS.optimizer, keep_last: d.keep_last ?? BASE_SETTINGS.keep_last } : {};
    const network = to === "lokr" ? "lokr" : "lora";
    const lr = Number(d.learning_rate ?? BASE_SETTINGS.learning_rate);
    const [from, rate] = network === "lokr" ? [lr, lr * LOKR_LR_SCALE] : [lr * LOKR_LR_SCALE, lr];
    setS((x0) => {
      const x = { ...x0, ...unfine };
      return { ...x, refmod_enabled: false, network_type: network, ...((x.network_type !== network || finetune) && x.learning_rate === from ? { learning_rate: rate } : {}),
        ...(to === "slider" ? { slider_enabled: true, ...SLIDER_DEFAULTS } : unslide) };
    });
  };
  // a preset's settings replace the form's, over New job's and the family's defaults (so a setting newer than the
  // preset starts as a new job's would); the name, datasets and GPU stay. Its first dataset's resolution, flip and
  // caption dropout go to every dataset, and its prompts, if it has them, replace the sample prompts
  const applyPreset = (p: Preset) => {
    const d = family?.training_defaults || {};
    const sweep = [0.6, 0.8, 1, 1.2].map((x) => +(x * (family?.lora_strength || 1)).toFixed(2)).join(", ");
    const merged: S = { ...BASE_SETTINGS, offload: 0, sweep_strengths: sweep, ...d, ...p.settings };
    for (const k of ITS_OWN) if (!(k in p.settings)) merged[k] = s[k]; // the subject's stay unless it has its own
    if (Array.isArray(merged.sweep_strengths)) merged.sweep_strengths = merged.sweep_strengths.join(", ");
    if (Array.isArray(merged.slider_sample_strengths)) merged.slider_sample_strengths = merged.slider_sample_strengths.join(", ");
    setS(merged);
    setDsCards((cs) => cs.map((c) => ({ ...c, resolution: merged.resolution ?? c.resolution, flip: !!merged.flip,
      caption_dropout: Number(merged.caption_dropout) || 0 })));
    const promptCards = toCards(p.settings.sample_prompts);
    if (promptCards.length) setCards(promptCards);
    toast(`Loaded preset “${p.name}”${p.problem ? `: ${p.problem}` : ""}`, !!p.problem);
  };
  // what a dataset has that the model trains on (image models skip clips, music models everything but audio)
  // clips split from one video train once per epoch between them
  const usableFiles = (d: Dataset) => (isAudio ? d.audio || 0 : d.images + (isVideo ? d.video_sources ?? d.videos : 0));
  // the dataset cards that have a dataset chosen, with what's in it
  const chosen = dsCards.flatMap((c) => {
    const d = datasets?.find((x) => x.id === c.id);
    if (!d) return [];
    const files = usableFiles(d);
    // each file is an item per resolution (small images can fill fewer sizes, so this is an upper bound);
    // a song trains once per epoch, as one of its clips picked at random
    return [{ ...c, d, files, items: files * c.repeats * (isAudio ? 1 : resList(c.resolution).length) * (c.flip ? 2 : 1) }];
  });
  // a slider without datasets trains on images the base model renders, at the first card's resolutions
  const rendered = slider && chosen.length === 0;
  const imageCount = chosen.reduce((n, c) => n + c.files * c.repeats, 0);
  const resolutions = rendered ? resList(dsCards[0]?.resolution ?? s.resolution) : resList(chosen.flatMap((c) => resList(c.resolution)));
  const perEpoch = rendered ? (Number(s.slider_images) || 0) * resolutions.length : chosen.reduce((n, c) => n + c.items, 0);
  const sliderReady = !slider || (["slider_target", "slider_positive", "slider_negative"].every((k) => String(s[k] || "").trim())
    && s.slider_positive.trim() !== s.slider_negative.trim());
  // section numbers, after the slider's (or RefMod's) own section when there is one
  const num = (n: number) => String(n + ((slider || refmod) && n > 1 ? 1 : 0)).padStart(2, "0");
  // batches per update: a finetune takes one (it updates during backward)
  const accum = finetune ? 1 : Number(s.grad_accum) || 1;
  // a finetune's optimizer, as its select shows it: Adafactor when the LoRA's isn't one a finetune takes
  const finetuneOptimizer = FINETUNE_OPTIMIZERS.some(([o]) => o === s.optimizer) ? s.optimizer : "adafactor";
  const epochs = perEpoch ? (s.steps * s.batch_size * accum) / perEpoch : 0;
  // an Auto clip length trains each clip whole, so the longest one (as the datasets' health checks find it) sets
  // the VRAM; until they're in, the most a clip trains at
  const [longest, setLongest] = useState<Record<string, number>>({});
  const noteLongest = (id: string, frames: number) => setLongest((m) => (m[id] === frames ? m : { ...m, [id]: frames }));
  const autoFrames = !!s.auto_frames;
  const longestKnown = chosen.every((c) => longest[c.id] != null);
  const longestClip = Math.min(MAX_CLIP_FRAMES, Math.max(0, ...chosen.map((c) => longest[c.id] || 0)));
  const clipFrames = autoFrames ? (longestKnown ? Math.max(1, longestClip) : MAX_CLIP_FRAMES) : s.num_frames;
  // turning Auto off keeps the length it showed
  const setAutoFrames = (on: boolean) => setS((x) => ({ ...x, auto_frames: on,
    ...(!on && longestKnown && longestClip ? { num_frames: Math.max(5, longestClip) } : {}) }));
  const missingCaps = chosen.reduce((n, c) => n + (c.caption.trim() ? 0 : c.d.count - c.d.captioned), 0);
  const chosenImages = chosen.reduce((n, c) => n + c.d.images, 0);
  const maskedImages = chosen.reduce((n, c) => n + (c.d.masks || 0), 0);
  // a RefMod's references: every image and clip of its datasets (one reference when merged), and at most the
  // tokens they'd take if square (a reference of another shape takes fewer), within the cap
  const refImages = chosen.reduce((n, c) => n + c.d.images, 0);
  const refClips = chosen.reduce((n, c) => n + c.d.videos, 0);
  // a sound RefMod: up to its length of the datasets' sound files and clips (the clips that have sound)
  const refSound = refmod && s.refmod_kind === "audio";
  const refSounds = chosen.reduce((n, c) => n + (c.d.audio || 0), 0) + refClips;
  const refCompressed = s.refmod_mode !== "full";
  const perFrame = refCompressed ? (Math.round(Number(s.refmod_grid) / 2) || 1) ** 2 : Math.max(1, Math.round(Number(s.refmod_size) / 32)) ** 2;
  const clipLatents = refLatentFrames(Number(s.refmod_frames) || 1);
  // the shared RefMod fields name the settings without their refmod_
  const refEncoding: RefModEncodingValues = {
    mode: refCompressed ? "compressed" : "full", size: s.refmod_size, frames: s.refmod_frames, grid: s.refmod_grid,
    refine: s.refmod_refine, merge: !!s.refmod_merge, max_tokens: s.refmod_max_tokens,
  };
  const setRefEncoding = (p: Partial<RefModEncodingValues>) =>
    setS((x) => ({ ...x, ...Object.fromEntries(Object.entries(p).map(([k, v]) => [`refmod_${k}`, v])) }));
  const refMerged = refCompressed && !!s.refmod_merge && refImages + refClips > 1;
  const refTokens = perFrame * (refMerged ? (refClips ? clipLatents : 1) : refImages + refClips * clipLatents);
  const refCap = Number(s.refmod_max_tokens) || 0;
  const refCapped = !!refCap && refTokens > refCap;
  const soundTokens = Math.round((Number(s.refmod_seconds) || 0) * AUDIO_TOKENS_PER_SECOND);
  const soundCapped = !!refCap && soundTokens > refCap;
  const refFits = refSound ? !refCap || refCap >= 2 : !refCap || perFrame <= refCap;
  const setRefKind = (kind: string) => setS((x) => {
    const list = kind === "audio" ? AUDIO_CONCEPTS : REFMOD_CONCEPTS;
    return { ...x, refmod_kind: kind, refmod_concept: list.some(([c]) => c === x.refmod_concept) && x.refmod_concept !== "generic"
      ? x.refmod_concept : list[0][0] };
  });

  // the job's settings as they're submitted, built once: the VRAM projection reads these same values
  // the first dataset's resolution, flip and dropout are remembered as the starting point for new ones
  const first = chosen[0];
  const settings = {
    ...s, sample_prompts: fromCards(cards), slider_enabled: slider, network_type: lokr ? "lokr" : "lora", grad_accum: accum,
    refmod_enabled: refmod, finetune_enabled: finetune, extra_layers: extra, train_blocks: trainBlocks, ...(refmod ? { picker_enabled: false, bleed_enabled: false } : {}),
    masked_loss: maskable && !!s.masked_loss, ema_enabled: ema,
    tread,  // TREAD on clip steps (families with info.tread)
    ...(slider ? { loss_weighting: "none" } : {}),  // a slider's loss is its own, in the noise range
    ...(finetune ? { bleed_enabled: false, sweep_enabled: false, optimizer: finetuneOptimizer } : {}),
    ...(isAudio ? { bleed_enabled: false } : {}),
    likeness_enabled: !isAudio && !slider && !refmod && s.likeness_enabled !== false,
    ...(slider ? { picker_enabled: false, ...(keepLayout ? { slider_preserve: [] } : {}) } : {}),
    ...(first ? { resolution: first.resolution, flip: first.flip, caption_dropout: first.caption_dropout }
      : rendered ? { resolution: dsCards[0].resolution } : {}),
  };

  const submit = async (restart = false, start = false) => {
    const job = {
      name: name.trim() || `${profile?.name || "job"} ${new Date().toLocaleDateString()}`,
      output_name: outName.trim(),
      profile_id: profileId,
      gpu,
      datasets: chosen.map((c) => ({ id: c.id, repeats: c.repeats, resolution: c.resolution, flip: c.flip, caption_dropout: c.caption_dropout,
        ...(pairing ? { sources: c.sources.filter(Boolean) } : {}), ...(c.caption.trim() ? { caption: c.caption.trim() } : {}) })),
      settings,
    };
    setBusy(true);
    try {
      if (edit) {
        await api.put(`/api/jobs/${edit.id}`, { ...job, restart });
        toast(restart ? "Saved; the job starts again from step 0"
          : refmod && !["queued", "ready"].includes(edit.status) ? "Saved; it's queued to be made again"
          : edit.done > 0 ? `Changes saved; it carries on from step ${edit.done}` : "Changes saved");
        go("queue", edit.id);
      } else {
        await api.post("/api/jobs", { ...job, start });
        localStorage.setItem(STORE, JSON.stringify({ profile_id: profileId, family: profile?.family, gpu, settings }));
        toast(start ? "Job added and queued for a free GPU" : "Job added: press Start when you're ready to run it");
        go("queue");
      }
    } catch (e: any) {
      if (edit && e.status === 409) setRestartAsk(e.message);
      else toast(e.message, true);
    } finally {
      setBusy(false);
    }
  };

  const triggers = chosen.map((c) => c.d.trigger).filter(Boolean);
  // blank seeds walk: Seed + the card's position among the cards that have a prompt (as the trainer does)
  const seedFor = (i: number) => s.sample_seed + cards.slice(0, i).filter((c) => c.prompt.trim()).length;
  // a blank steps or CFG field means the family's own default for the profile (e.g. FLUX.2 Klein's variant)
  // with a preview LoRA (MiniMax H3's Turbo), samples render at its steps, with it at its strength
  const fieldDefault = (k: string) => family?.profile_fields.find((f) => f.key === k)?.default;
  const previewLora = String(profile?.data?.preview_lora || "").split(/[\\/]/).pop() || "";
  const sampler = profile ? [previewLora
    ? `${profile.data.preview_lora_steps || fieldDefault("preview_lora_steps")} steps with ${previewLora} at ${profile.data.preview_lora_strength || fieldDefault("preview_lora_strength")}`
    : profile.data.sample_steps ? `${profile.data.sample_steps} steps` : "the default steps",
    profile.data.sample_cfg ? `CFG ${profile.data.sample_cfg}` : "the default CFG"].join(previewLora ? ", " : " at ") : "";
  // the profile's variant (its field's default when blank), which decides the workflows it has
  const variant = String(profile?.data?.variant || family?.profile_fields.find((f) => f.key === "variant")?.default || "");
  const forVariant = (w: { variants: string[] | null }) => !w.variants || w.variants.includes(variant);
  const imageInput = family?.workflows.find((w) => w.images && forVariant(w))?.images;
  const firstFrame = !!family?.workflows.some((w) => w.id === "i2v" && forVariant(w));
  // a model that trains with reference images (an edit's source images), which each dataset pairs from source datasets
  const sourcesInfo = family?.sources && forVariant(family.sources) ? family.sources : null;
  const pairing = !!sourcesInfo && !refmod && !slider ? sourcesInfo : null;
  const lowVram = !!s.low_vram && !!family?.streams_text_encoder;
  // the VRAM projection: the job's settings as submitted, and what only the projection takes, which the server
  // works out from the datasets for the job itself: every dataset's resolution and kind, the clip length an Auto
  // length trains at, and low VRAM where the model can't stream its text encoder
  const vram = useVramProjection(profileId || undefined, {
    ...settings,
    resolution: resolutions.length ? resolutions : s.resolution,
    datasets: chosen.map((c) => ({ resolution: c.resolution, video: c.d.videos > 0, refs: pairing ? paired[c.id]?.most ?? c.sources.filter(Boolean).length : 0 })),
    low_vram: lowVram,
    // each card's size, frames and images; its prompt only marked, so typing one doesn't project again
    sample_prompts: settings.sample_prompts.map(({ width, height, frames, images }) => ({ prompt: "x", width, height, frames, images })),
    ...(isVideo ? { num_frames: clipFrames } : {}),
  }, "train");
  // where the queue would start it, and what will still be on that GPU then (jobs running beside it): checked
  // every few seconds, as jobs start and finish
  const [placement] = usePoll<Placement>(`/api/placement?gpu=${encodeURIComponent(gpu)}${edit ? `&job=${encodeURIComponent(edit.id)}` : ""}`, 5000, [gpu]);
  const target = placedTarget(sys?.gpus, gpu, placement);
  // why the job can't be added yet
  const blocked = !profileId ? "Choose a profile to continue." : chosen.length === 0 && !slider ? "Choose at least one dataset to continue."
    : !sliderReady ? "Fill in the slider's prompts to continue."
    : slider && s.slider_sample_strengths !== "" && !strengthsOk(s.slider_sample_strengths, 6) ? "Give the slider 1–6 sample strengths, each -10 to 10, to continue."
    : refmod && !refFits ? "Fix the token cap above to continue."
    : refmod && Math.trunc(Number(s.refmod_grid)) % 2 ? "Make the RefMod's grid an even number to continue."
    : finetune && Number(s.offload) > 0 && !s.gradient_checkpointing ? "Turn on gradient checkpointing, or offload 0%, to continue."
    : !refmod && Number(s.timestep_min) >= Number(s.timestep_max) ? "Noise range min must be below max: change one to continue."
    : !refmod && family?.clean_share_modes?.includes(s.timestep_sampling) && Number(s.clean_share) !== 0
      && !(Number(s.clean_share) >= 1 && Number(s.clean_share) <= 99) ? "Set the clean-end share to 1–99%, or 0, to continue."
    : !refmod && !slider && s.loss_weighting === "min_snr" && !(Number(s.min_snr_gamma) > 0) ? "Set Min-SNR gamma above 0 to continue."
    : ema && !(Number(s.ema_decay) >= 0.9 && Number(s.ema_decay) <= 0.9999) ? "Set EMA decay between 0.9 and 0.9999 to continue."
    : !refmod && !slider && !finetune && s.picker_enabled && s.sweep_enabled && !strengthsOk(s.sweep_strengths, 8)
      ? "Give the strength sweep 1–8 strengths, each -10 to 10, to continue."
    : !refmod && !finetune && !isAudio && s.bleed_enabled && !(s.bleed_prompts || []).some((p: string) => p.trim())
      ? "Add a probe prompt under Concept bleed to continue." : "";
  // what each save of a finetune takes on disk: the whole model, in bf16
  const saveGb = finetune && vram && !vram.error ? (vram.adapter_params * 2) / 1e9 : 0;

  return (
    <div className="page wide create">
      <div className="page-head">
        {edit ? (
          <div style={{ minWidth: 0 }}>
            <div className="small"><a href="#/queue">Queue</a> <span className="faint">/</span> <a href={`#/queue/${edit.id}`}>{edit.job.name}</a> <span className="faint">/</span></div>
            <h1>Edit job</h1>
            <p>{refmod ? (["queued", "ready"].includes(edit.status) ? "Change its settings before it's made."
                : "Saving makes the RefMod again with your changes, replacing the one it made.")
              : edit.done > 0
              ? `It has trained ${plural(edit.done, "step")}, and carries on from its last save with your changes. Changing its model, network (LoRA or LoKr, rank, alpha, or a finetune), optimizer or slider starts it again from step 0 instead, as does changing what the checkpoint picker or concept bleed check scores while it's on (with the picker on, that includes the datasets, resolution, clip length, seed, timestep sampling, noise range and masked loss).`
              : "Change its settings before it trains."}</p>
          </div>
        ) : (
          <div>
            <h1>New job</h1>
            <p>{refmod ? "Make a RefMod of your datasets and add it to the queue." : finetune ? "Configure a finetune of the whole model and add it to the queue." : "Configure a training run and add it to the queue."}</p>
          </div>
        )}
        {family && <button className="btn" title={edit ? "Save these settings as a preset" : "Load saved settings, or save these"} onClick={() => setPresetsOpen(true)}><IconLayers /> Presets</button>}
      </div>
      {presetsOpen && family && (
        <PresetsDialog family={family.id} familyLabel={family.label} settings={settings} profileName={profile?.name}
          onLoad={edit ? undefined : applyPreset} onClose={() => setPresetsOpen(false)} />
      )}

      <div className="create-layout">
        <div className="create-main">
          <div className="section">
            <div className="section-head"><span className="num">01</span><h3>Basics</h3></div>
            <div className="grid cols-2">
              <label className="field"><span>Job name</span><input value={name} onChange={(e) => setName(e.target.value)} placeholder="my_character_v1" /></label>
              <label className="field"><span>Output filename<Info text={INFO.outputName} /></span><input value={outName} onChange={(e) => setOutName(e.target.value)} placeholder="Defaults to job name" /></label>
              <label className="field">
                <span>Profile<Info text={INFO.profile} /></span>
                {profiles && profiles.length === 0 ? (
                  <button className="btn" onClick={() => go("profiles")}>Create a profile first →</button>
                ) : (
                  <select value={profileId} onChange={(e) => setProfileId(e.target.value)}>
                    <ProfileOptions profiles={profiles || []} families={families} />
                  </select>
                )}
                {edit && !edit.job.profile_id && <span className="help">This job's profile, {edit.profileName}, is gone; it trains with the one chosen here.</span>}
              </label>
              <Sel label="GPU" info={INFO.gpu} v={gpu} on={setGpu} opts={[["auto", "Auto · Queue decides"], ...(sys?.gpus || []).map((g) => [String(g.index), `GPU ${g.index} · ${g.name.replace("NVIDIA GeForce ", "")}`] as [string, string])]} />
              {family && (
                <div className="field">
                  <span>Training method</span>
                  <div className="seg method" role="group" aria-label="What to train">
                    {KINDS.filter(([k]) => (k !== "slider" || family.sliders) && (k !== "refmod" || family.refmods) && (k !== "finetune" || family.finetune)).map(([k, label]) => (
                      <button key={k} type="button" className={kind === k ? "on" : ""} aria-pressed={kind === k} onClick={() => setKind(k)}>{label}</button>
                    ))}
                  </div>
                  <span className="help">{KINDS.find(([k]) => k === kind)?.[2]}</span>
                </div>
              )}
            </div>
          </div>

          {slider && (
            <div className="section">
              <div className="section-head"><span className="num">02</span><h3>Slider</h3><span className="muted small">these prompts replace captions</span></div>
              <div className="stack" style={{ gap: 12 }}>
                <label className="field">
                  <span>Target</span>
                  <input value={s.slider_target} onChange={(e) => set("slider_target")(e.target.value)} placeholder="a photo of a person" />
                  <span className="help">What the slider changes. The LoRA trains on this prompt, so it works best on prompts like it.</span>
                </label>
                <div className="grid cols-2">
                  <label className="field">
                    <span>Positive (+)</span>
                    <input value={s.slider_positive} onChange={(e) => set("slider_positive")(e.target.value)} placeholder="a photo of a person, smiling broadly" />
                    <span className="help">Where positive strengths take the target.</span>
                  </label>
                  <label className="field">
                    <span>Negative (−)</span>
                    <input value={s.slider_negative} onChange={(e) => set("slider_negative")(e.target.value)} placeholder="a photo of a person, frowning" />
                    <span className="help">Where negative strengths take it.</span>
                  </label>
                </div>
                <div className="grid cols-3">
                  <Num label="Guidance strength" v={s.slider_strength} on={set("slider_strength")} step={0.5} min={0.1}
                    help="How far strength 1 moves, in multiples of the difference between the positive and negative prompts." />
                  <label className="field">
                    <span>Sample strengths</span>
                    <input value={s.slider_sample_strengths} onChange={(e) => set("slider_sample_strengths")(e.target.value)} placeholder="-1, 1" />
                    <span className="help">Each sample prompt renders at each of these; step 0 shows the base model.</span>
                  </label>
                  {rendered && (
                    <Num label="Images to render" v={s.slider_images} on={set("slider_images")} min={1}
                      help="With no dataset, the base model renders this many images of the target to train on." />
                  )}
                </div>
                <div className="grid cols-2">
                  <Sel label="Preservation" v={keepLayout ? "layout" : "attributes"} on={(v) => set("slider_keep_layout")(v === "layout")}
                    opts={[["layout", "Keep the layout · expression, lighting, style"], ["attributes", "Keep listed attributes · age, weight, shape"]]} />
                  {keepLayout && (
                    <Num label="Above noise level" v={s.slider_layout_sigma} on={set("slider_layout_sigma")} step={0.05} min={0.05} />
                  )}
                </div>
                <div className="help" style={{ marginTop: -4 }}>
                  {keepLayout
                    ? "For sliders that change a detail. The noisiest steps decide the layout, clothes and background; above this noise level (1 is pure noise) the slider is trained to change nothing, so they stay as they are."
                    : "For sliders that change shape, which the noisiest steps decide. Each step adds one of these attributes, or none, to all three prompts, so the slider learns the change itself rather than what tends to come with it."}
                </div>
                {!keepLayout && (
                  <div className="field">
                    <span>Keep the same <span className="faint">· optional</span></span>
                    <div className="stack" style={{ gap: 6 }}>
                      {preserve.map((p, i) => (
                        <div className="row" key={i}>
                          <input value={p} onChange={(e) => set("slider_preserve")(preserve.map((x, j) => (j === i ? e.target.value : x)))}
                            placeholder={["in a park", "wearing a dark jacket", "an old man"][i % 3]} />
                          <button className="btn ghost icon" title="Remove" aria-label="Remove attribute"
                            onClick={() => set("slider_preserve")(preserve.filter((_, j) => j !== i))}><IconX /></button>
                        </div>
                      ))}
                      {preserve.length < 12 && (
                        <button className="btn add-prompt" onClick={() => set("slider_preserve")([...preserve, ""])}><IconPlus /> Add attribute</button>
                      )}
                    </div>
                    <span className="help">Things the slider shouldn't change: settings, clothes, ages.</span>
                  </div>
                )}
                {!sliderReady && <div className="validation warning">Fill in all three prompts, with different positive and negative ones.</div>}
              </div>
            </div>
          )}

          {refmod && (
            <div className="section">
              <div className="section-head"><span className="num">02</span><h3>RefMod</h3><span className="muted small">references encoded once · nothing trained</span></div>
              <div className="stack" style={{ gap: 12 }}>
                <div className="field">
                  <span>Of<Info text={INFO.refmodKind} /></span>
                  <div className="seg" role="group" aria-label="What the RefMod is of">
                    {([["visual", "Pictures"], ["audio", "Sound"]] as const).map(([k, label]) => (
                      <button key={k} type="button" className={(refSound ? "audio" : "visual") === k ? "on" : ""}
                        aria-pressed={(refSound ? "audio" : "visual") === k} onClick={() => setRefKind(k)}>{label}</button>
                    ))}
                  </div>
                  <span className="help">{refSound
                    ? "The datasets' sound, encoded with the audio VAE: a voice, singing, music or a sound."
                    : "The datasets' images and clips, encoded with the video VAE: a subject, a look or a motion."}</span>
                </div>
                {refSound ? (
                  <div className="grid cols-3">
                    <Num label="Length (seconds)" info={INFO.refmodSeconds} v={s.refmod_seconds} on={set("refmod_seconds")} step={1} min={1}
                      help={`Up to ${soundTokens.toLocaleString()} tokens (${AUDIO_TOKENS_PER_SECOND} a second).`} />
                    <Num label="Token cap" info={INFO.refmodTokens} v={s.refmod_max_tokens} on={set("refmod_max_tokens")} step={512} min={0}
                      help={soundCapped ? `The sound is cut to ${(refCap / AUDIO_TOKENS_PER_SECOND).toFixed(1)} s.` : undefined} />
                  </div>
                ) : (
                  <RefModEncoding v={refEncoding} set={setRefEncoding} frameRule={family?.frame_rule} perFrame={perFrame} />
                )}
                <RefModAbout concept={s.refmod_concept} copyTo={s.refmod_copy_to} description={s.refmod_description}
                  concepts={refSound ? AUDIO_CONCEPTS : REFMOD_CONCEPTS}
                  set={(p) => setS((x) => ({ ...x, ...Object.fromEntries(Object.entries(p).map(([k, v]) => [`refmod_${k}`, v])) }))} />
                {!refFits && (refSound
                  ? <div className="validation warning">The token cap is below one audio latent (2 tokens): raise it, or set 0 for no cap.</div>
                  : <div className="validation warning">One {refCompressed ? "grid" : "frame"} takes {perFrame} tokens, more than the cap: {refCompressed ? "lower the grid" : "lower the size"}, or raise the cap.</div>)}
                <div className="help">
                  {refSound
                    ? <>Use it in the Sandbox's Reference to video with a ref2va profile, beside a reference image or a visual
                      RefMod (the model takes a sound reference only with a picture one), or in ComfyUI with the
                      ComfyUI-MiniMaxH3Mod nodes. Only the audio VAE is loaded to make it, so the profile can be fl2va or
                      ref2va. Captions aren't used.</>
                    : <>Use it in the Sandbox's Reference to video with a ref2va profile, beside or instead of reference images,
                      or in ComfyUI from models/refmods with the ComfyUI-MiniMaxH3Mod nodes. Only the video VAE is loaded to
                      make it, so the profile can be fl2va or ref2va. Captions aren't used.</>}
                </div>
              </div>
            </div>
          )}

          <div className="section">
            <div className="section-head"><span className="num">{num(2)}</span><h3>Datasets</h3><span className="muted small">{refSound ? "Their sound, in order, up to the length." : refmod ? "Every image and clip is a reference." : slider ? "Optional for a slider · pictures of the target." : "Mix several · repeats weight one against the others."}</span></div>
            {datasets && datasets.length === 0 ? (
              <div className="empty" style={{ padding: 20 }}>No datasets yet. <a href="#/datasets">Create one →</a></div>
            ) : (
              <div className="ds-list">
                {dsCards.map((c, i) => {
                  const d = datasets?.find((x) => x.id === c.id);
                  const usable = d ? usableFiles(d) : 0;
                  const items = usable * c.repeats * (isAudio ? 1 : resList(c.resolution).length) * (c.flip ? 2 : 1);
                  const uncaptioned = d ? d.count - d.captioned : 0;
                  return (
                    <div className="ds-block" key={i}>
                      <div className={"ds-row" + (refmod ? " refmod" : "")}>
                        <label className="field ds-choose">
                          <span>Dataset</span>
                          <select value={d ? c.id : ""} onChange={(e) => setDsCard(i, { id: e.target.value })}>
                            <option value="" disabled>Choose a dataset…</option>
                            {datasets?.map((x) => (
                              <option key={x.id} value={x.id} disabled={x.id !== c.id && dsCards.some((o) => o.id === x.id)}>{x.name}</option>
                            ))}
                          </select>
                        </label>
                        {!refmod && (
                          <label className="field ds-rep">
                            <span>Repeats<Info text={INFO.repeats} /></span>
                            <input type="number" min={1} value={c.repeats} onChange={(e) => setDsCard(i, { repeats: Math.max(1, Number(e.target.value) || 1) })} />
                          </label>
                        )}
                        <button className="btn ghost icon ds-remove" title="Remove dataset" aria-label="Remove dataset"
                          onClick={() => setDsCards((cs) => (cs.length > 1 ? cs.filter((_, j) => j !== i) : [{ ...cs[0], id: "" }]))}>
                          <IconX />
                        </button>
                        {i === 0 && (!datasets || dsCards.length < datasets.length) && (
                          <button className="btn add-ds" onClick={() => setDsCards((cs) => [...cs, newCard()])}><IconPlus /> Add dataset</button>
                        )}
                      </div>
                      {d && (
                        <div className="ds-card-info muted small">
                          {[d.images && plural(d.images, "image"),
                            d.videos && plural(d.videos, "clip") + (d.video_sources < d.videos ? ` from ${plural(d.video_sources, "video")}` : ""),
                            d.audio && plural(d.audio, refSound ? "sound file" : "song")].filter(Boolean).join(" · ") || "Empty"}
                          {!refmod && <>{" · "}{d.captioned} captioned</>}{!refmod && usable > 0 && (isAudio
                            ? (s.clip_seconds ? ` · ${plural(items, "song")} per epoch, a clip of each` : ` · ${plural(items, "song")} per epoch`)
                            : ` · ${plural(items, "item")} per epoch`)}
                          {d.trigger && <span className="pill">{d.trigger}</span>}
                        </div>
                      )}
                      {c.id && datasets && !d && <div className="validation warning">This dataset was deleted. Choose another.</div>}
                      {d && !d.exists && <div className="validation warning">Its folder wasn't found: {d.path}</div>}
                      {d && !isVideo && !isAudio && d.videos > 0 && family && (
                        <div className="validation warning">{family.label} trains on images, so {d.videos === 1 ? "its clip is" : `its ${d.videos} clips are`} skipped.</div>
                      )}
                      {d && isAudio && d.images + d.videos > 0 && family && (
                        <div className="validation warning">{family.label} trains on audio, so its images and clips are skipped.</div>
                      )}
                      {d && refSound && d.images > 0 && (
                        <div className="validation warning">A sound RefMod takes sound, so {d.images === 1 ? "its image is" : `its ${d.images} images are`} skipped{d.videos ? " (its clips count if they have sound)" : ""}.</div>
                      )}
                      {d && !isAudio && !refSound && (d.audio || 0) > 0 && family && (
                        <div className="validation warning">{family.label} trains on {isVideo ? "images and clips" : "images"}, so {d.audio === 1 ? "its audio file is" : `its ${d.audio} audio files are`} skipped.</div>
                      )}
                      {!refmod && (
                        <div className="ds-opts">
                          {!isAudio && <Resolutions v={c.resolution} on={(v) => setDsCard(i, { resolution: v })} video={isVideo && (!d || d.videos > 0)} />}
                          {!slider && (
                            <label className="field ds-dropout">
                              <span>Caption dropout<Info text={INFO.captionDropout} /></span>
                              <input type="number" min={0} max={1} step={0.01} value={c.caption_dropout}
                                onChange={(e) => setDsCard(i, { caption_dropout: Math.min(1, Math.max(0, Number(e.target.value) || 0)) })} />
                            </label>
                          )}
                          {isAudio ? (
                            <label className="check">
                              <input type="checkbox" checked={c.flip} onChange={(e) => setDsCard(i, { flip: e.target.checked })} /> Swap stereo channels<Info text={INFO.swap} />
                            </label>
                          ) : (
                            <label className="check">
                              <input type="checkbox" checked={c.flip} onChange={(e) => setDsCard(i, { flip: e.target.checked })} /> Flip horizontally<Info text={INFO.flip} />
                            </label>
                          )}
                        </div>
                      )}
                      {pairing && (
                        <div className="ds-sources">
                          {(c.sources.length ? c.sources : [""]).map((sid, k, list) => (
                            <label className="field" key={k}>
                              <span>{pairing.label}{list.length > 1 ? ` ${k + 1}` : ""}{k === 0 && <Info text={pairing.help} />}</span>
                              <div className="row" style={{ gap: 6 }}>
                                <select value={sid} onChange={(e) => setSource(i, k, e.target.value)} style={{ flex: 1, minWidth: 0 }}>
                                  <option value="">{k === 0 ? `None · the files ${pairing.without}` : "Choose a dataset…"}</option>
                                  {datasets?.map((x) => (
                                    <option key={x.id} value={x.id} disabled={x.id === c.id || (x.id !== sid && c.sources.includes(x.id))}>{x.name}</option>
                                  ))}
                                </select>
                                {list.length > 1 && (
                                  <button className="btn ghost icon" title={`Remove ${pairing.label.toLowerCase()} ${k + 1}`} aria-label={`Remove ${pairing.label.toLowerCase()} ${k + 1}`}
                                    onClick={() => setSource(i, k, "")}><IconX /></button>
                                )}
                              </div>
                            </label>
                          ))}
                          {c.sources.length > 0 && c.sources.every(Boolean) && c.sources.length < pairing.max && (
                            <button className="btn ghost sm" onClick={() => setDsCard(i, { sources: [...c.sources, ""] })}>
                              <IconPlus /> Add another
                            </button>
                          )}
                        </div>
                      )}
                      {d && !refmod && !slider && (uncaptioned > 0 || c.caption) && (  // no use where every file has one
                        <label className="field">
                          <span>{pairing ? "Instruction" : "Caption"} for {uncaptioned === 1 ? "the file" : uncaptioned ? `the ${uncaptioned} files` : "files"} without one
                            <Info text={pairing ? INFO.editCaption : INFO.fillCaption} /></span>
                          <input value={c.caption} onChange={(e) => setDsCard(i, { caption: e.target.value })}
                            placeholder={pairing ? "e.g. Make it night" : "Blank: they train on the trigger word only"} />
                        </label>
                      )}
                      {d && !refmod && <CardCheck id={d.id} resolution={c.resolution} family={family?.id} frames={isVideo ? s.num_frames : 0}
                        seconds={isAudio ? Number(s.clip_seconds) || 0 : undefined} auto={isVideo && autoFrames} onLongest={noteLongest}
                        pairing={pairing} sources={c.sources.filter(Boolean)} onPaired={notePaired}
                        onPairs={() => setPairsOf({ id: d.id, name: d.name, sources: c.sources.filter(Boolean), video: isVideo, caption: c.caption.trim() })} />}
                    </div>
                  );
                })}
              </div>
            )}
            {pairsOf && pairing && <PairsDialog {...pairsOf} info={pairing} onClose={() => setPairsOf(null)} />}
            {refSound ? (
              <div className="help" style={{ marginTop: 8 }}>
                The sound files and the clips with sound, in the datasets' order, each from its start, until there
                are {Number(s.refmod_seconds) || 0} s in all, as one sound. Clips without sound and images are skipped.
              </div>
            ) : refmod ? (
              <div className="help" style={{ marginTop: 8 }}>
                Each image and clip is a reference, in the datasets' order. With several, {refCompressed
                  ? "every grid takes the first one's shape" : "every one is cropped to the first one's shape"}. The datasets'
                _refs folders aren't used.
              </div>
            ) : slider ? (
              <div className="help" style={{ marginTop: 8 }}>
                A slider learns from its prompts, so its images only need to show the target; their captions and trigger words aren't used.
                {rendered ? ` With no dataset, the base model first renders ${s.slider_images} images of the target, square at the largest resolution above.` : ""}
              </div>
            ) : isAudio ? (
              <div className="help" style={{ marginTop: 8 }}>
                Songs train as clips of the clip length below; each song's caption is its style tags (genre, instruments,
                mood, voice), with the trigger word added. Caption dropout is the chance a step uses an empty caption, which
                keeps the LoRA working without its trigger words.
              </div>
            ) : (
              <div className="help" style={{ marginTop: 8 }}>
                Repeats control each dataset's weight.{isVideo ? " Images train as stills, and clips at the clip length below." : ""}
              </div>
            )}
            {maskable && (
              <div className="ds-opts ds-shared">
                <label className="check">
                  <input type="checkbox" checked={!!s.masked_loss} onChange={(e) => set("masked_loss")(e.target.checked)} /> Masked loss<Info text={INFO.maskedLoss} />
                </label>
                {s.masked_loss && <>
                  <Num label="Outside the mask" info={INFO.maskWeight} v={s.mask_min_weight} on={(v) => set("mask_min_weight")(unit(v))} step={0.05} min={0} max={1} />
                  {chosen.length > 0 && (maskedImages
                    ? <span className="help ds-shared-note">{maskedImages} of {plural(chosenImages, "image")} {maskedImages === 1 ? "has a mask" : "have masks"}; the rest train as usual.</span>
                    : <span className="validation warning ds-shared-note">None of these datasets' images have masks yet (in a _masks folder beside them), so this changes nothing.</span>)}
                </>}
              </div>
            )}
          </div>

          {!refmod && <>
          <div className="section">
            <div className="section-head"><span className="num">{num(3)}</span><h3>Training</h3></div>
            <div className="grid cols-3">
              <Num label="Steps" v={s.steps} on={set("steps")} min={1} />
              <Num label="Learning rate" info={finetune ? INFO.finetuneLr : INFO.learningRate} v={s.learning_rate} on={set("learning_rate")} step={finetune ? 0.000001 : 0.00001} />
              {finetune ? (
                <Sel label="Optimizer" info={INFO.finetuneOptimizer} v={finetuneOptimizer}
                  on={set("optimizer")} opts={FINETUNE_OPTIMIZERS} />
              ) : (
                <Sel label="Optimizer" info={INFO.optimizer} v={s.optimizer} on={set("optimizer")} opts={[["adamw8bit", "AdamW 8-bit"], ["adamw", "AdamW"], ["adafactor", "Adafactor"], ["prodigy", "Prodigy (set LR to 1)"], ["muon", "Muon"], ["automagic3", "Automagic v3"]]} />
              )}
              {finetune ? null : lokr ? (
                <Sel label="LoKr factor" v={String(s.lokr_factor)} on={(v) => set("lokr_factor")(Number(v))}
                  opts={[["4", "4 · most weights"], ["8", "8"], ["16", "16"], ["-1", "Auto · fewest weights"]]}
                  help="How each layer is split: the lower the factor, the more weights the LoKr trains." />
              ) : (
                <>
                  <Num label="LoRA rank" info={INFO.rank} v={s.rank} on={set("rank")} min={1} />
                  <Num label="LoRA alpha" info={INFO.alpha} v={s.alpha} on={set("alpha")} min={1} />
                </>
              )}
              {automagic ? (
                <Num label="Lowest learning rate" info={INFO.minLr} v={s.min_lr} on={set("min_lr")} step={0.00001} min={0} />
              ) : (
                <>
                  <Sel label="LR schedule" info={INFO.schedule} v={s.lr_scheduler} on={set("lr_scheduler")} opts={[["constant", "Constant"], ["cosine", "Cosine"], ["linear", "Linear decay"]]} />
                  <Num label="Warmup steps" info={INFO.warmup} v={s.warmup_steps} on={set("warmup_steps")} min={0} />
                </>
              )}
              <Num label="Batch size" info={INFO.batch} v={s.batch_size} on={set("batch_size")} min={1} />
              {blocks && (
                <label className="field"><span>Blocks to train<Info text={blocks.help} /></span>
                  <input value={trainBlocks} onChange={(e) => set("train_blocks")(e.target.value)}
                    placeholder={`all ${blocks.count} (0-${blocks.count - 1})`} aria-label="Blocks to train" />
                </label>
              )}
              {extraLayers && (
                <div className="field">
                  <span>Layers</span>
                  <label className="check">
                    <input type="checkbox" checked={extra} onChange={(e) => set("extra_layers")(e.target.checked)} /> {extraLayers.label}<Info text={extraLayers.help} />
                  </label>
                </div>
              )}
            </div>
            {isVideo && (
              <div className="grid cols-4" style={{ marginTop: 16 }}>
                <div className="field">
                  <span>Clip length (frames)<Info text={INFO.autoFrames} /></span>
                  <div className="row" style={{ gap: 10 }}>
                    <input type="number" min={5} style={{ flex: 1, minWidth: 0 }} disabled={autoFrames}
                      value={autoFrames ? (longestKnown && longestClip ? longestClip : "") : s.num_frames} placeholder={autoFrames ? "each clip's" : undefined}
                      onChange={(e) => set("num_frames")(e.target.value === "" ? 0 : Number(e.target.value))} />
                    <label className="check"><input type="checkbox" checked={autoFrames} onChange={(e) => setAutoFrames(e.target.checked)} /> Auto</label>
                  </div>
                  <span className="help">{autoFrames
                    ? `Each clip trains whole, up to ${MAX_CLIP_FRAMES} frames, snapped down to ${family?.frame_rule || "a length the model takes"}`
                      + (longestKnown && longestClip ? `; the longest is ${longestClip} (${(longestClip / 24).toFixed(1)} s).` : ".")
                    : `At 24 fps, snapped down to ${family?.frame_rule || "a length the model takes"}. Shorter clips use what they have; longer ones train their start.`}</span>
                </div>
                {firstFrame && (
                  <Num label="First-frame share" v={s.i2v_probability} on={set("i2v_probability")} step={0.05} min={0}
                    help="Share of steps trained with the clip's first frame as a keyframe (image-to-video)." />
                )}
                <Num label="Audio loss weight" info={INFO.audioWeight} v={s.audio_loss_weight} on={set("audio_loss_weight")} step={0.1} min={0} />
                <label className="check" style={{ alignSelf: "end", paddingBottom: 8 }}>
                  <input type="checkbox" checked={s.train_audio} onChange={(e) => set("train_audio")(e.target.checked)} /> Train audio (clips with sound)<Info text={INFO.trainAudio} />
                </label>
              </div>
            )}
            {isAudio && (
              <div className="grid cols-3" style={{ marginTop: 16 }}>
                <Num label="Clip length (seconds)" v={s.clip_seconds} on={set("clip_seconds")} min={0}
                  help="Each song trains as clips this long, spread over it. 0 trains whole songs (up to 6 minutes) with the lyrics in their captions, after a [Lyrics] line." />
              </div>
            )}
            <details className="more" style={{ marginTop: 14 }}>
              <summary>Advanced training settings</summary>
              <div className="grid cols-3" style={{ marginTop: 14 }}>
                {!finetune && <Num label="Gradient accumulation" info={INFO.gradAccum} v={s.grad_accum} on={set("grad_accum")} min={1} />}
                <Sel label="Timestep sampling" info={INFO.timesteps} v={s.timestep_sampling} on={set("timestep_sampling")} opts={family?.timestep_modes || [["shift", "Resolution shift"]]} />
                {family?.clean_share_modes?.includes(s.timestep_sampling) && (
                  <Num label="Clean-end share (%)" info={INFO.cleanShare} v={s.clean_share} on={set("clean_share")} step={1} min={0} max={99}
                    help={Number(s.clean_share) ? undefined : `0: the model's own, about ${family.clean_share_own?.[s.timestep_sampling] ?? 11}%.`} />
                )}
                {!finetune && <>
                  <Num label="LoRA dropout" info={INFO.dropout} v={s.dropout} on={set("dropout")} step={0.01} min={0} max={0.9} />
                  <Num label="Max grad norm" info={INFO.maxGradNorm} v={s.max_grad_norm} on={set("max_grad_norm")} step={0.1} min={0} />
                </>}
                <Num label="Weight decay" info={INFO.weightDecay} v={s.weight_decay} on={set("weight_decay")} step={0.001} min={0} />
                <Num label="Seed" v={s.seed} on={set("seed")} />
                  <div className="field">
                    <span>Noise range<Info text={INFO.noiseRange} /></span>
                    <div className="row" style={{ gap: 8 }}>
                      <input type="number" aria-label="Noise range min" min={0} max={1} step={0.05} style={{ flex: 1, minWidth: 0 }}
                        value={s.timestep_min} onChange={(e) => set("timestep_min")(unit(Number(e.target.value)))} />
                      <span className="faint small">to</span>
                      <input type="number" aria-label="Noise range max" min={0} max={1} step={0.05} style={{ flex: 1, minWidth: 0 }}
                        value={s.timestep_max} onChange={(e) => set("timestep_max")(unit(Number(e.target.value)))} />
                    </div>
                    {Number(s.timestep_min) >= Number(s.timestep_max) && <span className="validation warning">The min must be below the max.</span>}
                  </div>
                {!slider && <>
                  <Sel label="Loss weighting" info={INFO.lossWeighting} v={s.loss_weighting} on={set("loss_weighting")} opts={LOSS_WEIGHTINGS} />
                  {s.loss_weighting === "min_snr" && (
                    <Num label="Min-SNR gamma" info={INFO.minSnrGamma} v={s.min_snr_gamma} on={set("min_snr_gamma")} step={0.5} min={0} />
                  )}
                </>}
                <label className="check" style={{ alignSelf: "end", paddingBottom: 8 }}><input type="checkbox" checked={s.gradient_checkpointing} onChange={(e) => set("gradient_checkpointing")(e.target.checked)} /> Gradient checkpointing<Info text={INFO.checkpointing} /></label>
                {family?.tread && !refmod && (
                  <label className="check" style={{ alignSelf: "end", paddingBottom: 8 }}>
                    <input type="checkbox" checked={tread} onChange={(e) => set("tread")(e.target.checked)} /> Route clip tokens (TREAD)<Info text={INFO.tread} />
                  </label>
                )}
                {finetune && (
                  <div className="help" style={{ gridColumn: "1 / -1" }}>
                    A finetune updates each weight as soon as backward has its gradient, so it takes one batch per step (no
                    gradient accumulation) and has no overall gradient clipping; Adafactor caps its own updates.
                    {Number(s.offload) > 0 && !s.gradient_checkpointing && <span className="validation error" style={{ display: "inline" }}> Offloading a finetune needs gradient checkpointing.</span>}
                  </div>
                )}
                {family?.id === "qwen_image_2" && (
                  <label className="check" style={{ alignSelf: "end", paddingBottom: 8 }}>
                    <input type="checkbox" checked={s.keep_alpha} onChange={(e) => set("keep_alpha")(e.target.checked)} /> Keep transparency (RGBA)<Info text={INFO.keepAlpha} />
                  </label>
                )}
              </div>
            </details>
          </div>

          <div className="section saving">
            <div className="section-head"><span className="num">{num(4)}</span><h3>Saving</h3></div>
            <div className="grid cols-2">
              <Num label="Save every (steps)" info={INFO.saveEvery} v={s.save_every} on={set("save_every")} min={0} />
              <Num label="Keep last N saves" info={INFO.keepLast} v={s.keep_last} on={set("keep_last")} min={0} />
              {!finetune && <>
                <label className="check" style={{ alignSelf: "end", paddingBottom: 8 }}>
                  <input type="checkbox" checked={!!s.ema_enabled} onChange={(e) => set("ema_enabled")(e.target.checked)} /> EMA weights<Info text={INFO.ema} />
                </label>
                {ema && <Num label="EMA decay" info={INFO.emaDecay} v={s.ema_decay} on={set("ema_decay")} step={0.001} min={0.9} max={0.9999} />}
              </>}
            </div>
            {finetune && saveGb > 0 && (
              <div className="help saving-note">
                Each save is the whole model: about {saveGb.toFixed(1)} GB, so {s.keep_last
                  ? `the last ${s.keep_last} and the final one take about ${((Number(s.keep_last) + 1) * saveGb).toFixed(0)} GB`
                  : `all ${s.save_every ? Math.floor((s.steps - 1) / s.save_every) + 1 : 1} take about ${((s.save_every ? Math.floor((s.steps - 1) / s.save_every) + 1 : 1) * saveGb).toFixed(0)} GB`}.
                Stopping the job saves one too, which it carries on from.
              </div>
            )}
          </div>

          <div className="section">
            <div className="section-head"><span className="num">{num(5)}</span><h3>Sampling</h3></div>
            <div className="grid cols-4">
              <Num label="Sample every (steps)" v={s.sample_every} on={set("sample_every")} min={0} help="0 = no samples during training" />
              {isAudio ? (
                <Num label="Length (seconds)" v={s.sample_seconds} on={set("sample_seconds")} min={5} />
              ) : <>
                <Num label="Width" v={s.sample_width} on={set("sample_width")} step={16} />
                <Num label="Height" v={s.sample_height} on={set("sample_height")} step={16} />
              </>}
              <Num label="Seed" v={s.sample_seed} on={set("sample_seed")} />
            </div>
            <div className="row wrap" style={{ gap: 22, marginTop: 12 }}>
              <label className="check"><input type="checkbox" checked={s.sample_at_start} onChange={(e) => set("sample_at_start")(e.target.checked)} /> Sample before training (step 0)<Info text={INFO.sampleAtStart} /></label>
              <label className="check"><input type="checkbox" checked={s.sample_at_end} onChange={(e) => set("sample_at_end")(e.target.checked)} /> Sample at the end<Info text={INFO.sampleAtEnd} /></label>
              {!isAudio && !slider && !refmod && (
                <label className="check"><input type="checkbox" checked={s.likeness_enabled !== false} onChange={(e) => set("likeness_enabled")(e.target.checked)} /> Likeness score<Info text={LIKENESS_INFO} /></label>
              )}
            </div>
            {profile && (
              <div className="help" style={{ marginTop: 10 }}>
                Sampling uses {sampler} from the <a href="#/profiles">{profile.name}</a> profile
                {profile.data.training_adapter ? ", with the training adapter switched off" : ""}.
              </div>
            )}

            <div className="section-title" style={{ marginTop: 20, marginBottom: 10 }}>Sample prompts ({cards.filter((c) => c.prompt.trim()).length})</div>
            <div className="stack" style={{ gap: 10 }}>
              {cards.map((c, i) => (
                <div className="prompt-card" key={i}>
                  <div className="prompt-card-body">
                    <label className="field">
                      <span>{isAudio ? "Style" : "Prompt"}</span>
                      <textarea rows={2} value={c.prompt} onChange={(e) => setCard(i, { prompt: e.target.value })}
                        placeholder={slider ? s.slider_target || "a photo of a person"
                          : isAudio ? `${triggers[0] || "ohwx"}, indie pop, upbeat, electric guitar, female vocals, English`
                          : `${triggers[0] || "ohwx"}, portrait photo in soft window light`} />
                    </label>
                    {family?.caption_format === "ideogram4" && (
                      <div className="layout-row">
                        <LayoutButton value={c.prompt} onChange={(v) => setCard(i, { prompt: v })} title={`Sample prompt ${i + 1} layout`}
                          size={[Number(c.width) || Number(s.sample_width) || 1024, Number(c.height) || Number(s.sample_height) || 1024]} />
                        {!isCaption(c.prompt) && <span className="help">Ideogram 4 was trained on JSON captions: lay the prompt out like your captions{triggers[0] ? `, with ${triggers[0]} in its description` : ""}.</span>}
                      </div>
                    )}
                    {isAudio && (
                      <label className="field">
                        <span>Lyrics <span className="faint">· optional</span></span>
                        <textarea rows={3} value={c.lyrics} onChange={(e) => setCard(i, { lyrics: e.target.value })}
                          placeholder={"[Verse]\nWalking down the street tonight\n\n[Chorus]\n…"} />
                      </label>
                    )}
                    <div className="prompt-card-fields">
                      {([
                        ...(isAudio ? [["seconds", "Length (s)", `${s.sample_seconds}`, 1]] as const
                          : [["width", "Width", `${s.sample_width}`, 16], ["height", "Height", `${s.sample_height}`, 16]] as const),
                        ["seed", "Seed", `${seedFor(i)}`, 1],
                        ...(slider || finetune ? [] : [["lora_scale", "LoRA strength", (family?.lora_strength ?? 1).toFixed(1), 0.05]] as const),
                        ...(isVideo ? [["frames", "Frames", `${s.sample_frames}`, 1]] as const : []),
                      ] as const).map(([k, label, def, step]) => (
                        <label className="field" key={k}>
                          <span>{label}</span>
                          <input type="number" step={step} value={c[k]} placeholder={`${def} (default)`}
                            onChange={(e) => setCard(i, { [k]: e.target.value } as Partial<Card>)} />
                        </label>
                      ))}
                    </div>
                    {imageInput && (
                      <label className="field" onClick={(e) => e.preventDefault()}>
                        <span>{imageInput.label} <span className="faint">· optional</span></span>
                        <ImagesInput value={c.images} onChange={(v) => setCard(i, { images: v })} multiple={imageInput.max > 1}
                          placeholder={imageInput.max > 1 ? "comma-separated image paths" : "image path"} />
                      </label>
                    )}
                  </div>
                  <button className="btn ghost icon" title="Remove prompt" aria-label="Remove prompt"
                    onClick={() => setCards((cs) => (cs.length > 1 ? cs.filter((_, j) => j !== i) : [blankCard()]))}>
                    <IconX />
                  </button>
                </div>
              ))}
              <button className="btn add-prompt" onClick={() => setCards((cs) => [...cs, blankCard()])}><IconPlus /> Add prompt</button>
            </div>
            <div className="help" style={{ marginTop: 8 }}>
              Blank fields use the defaults above. A blank seed counts up from Seed so each prompt differs; {slider
                ? "each prompt renders at every sample strength with the same seed, so they compare side by side."
                : finetune ? "the samples before training (step 0) show the base model for comparison."
                : "LoRA strength 0 shows the base model for comparison."}
              {isAudio && ` Songs without lyrics are instrumental; section tags like [Verse] and [Chorus] shape them. ${family?.label} LoRAs train
                without the composer's tokens that every song is made from, so they act at about half strength in use: samples render at
                ${family?.lora_strength ?? 1} unless a card says otherwise, and that's the strength to use them at, in ComfyUI too.`}
            </div>
          </div>

          <div className="section">
            <div className="section-head"><span className="num">{num(6)}</span><h3>{slider ? "Concept bleed" : isAudio || finetune ? "Checkpoint picker" : "Checkpoint picker & concept bleed"}</h3><span className="muted small">optional</span></div>
            <div className="stack" style={{ gap: 12 }}>
              <EvalSettings s={s} set={set} datasets={datasets} triggers={triggers} holdout="choose" imageCount={imageCount} picker={!slider} bleed={!isAudio && !finetune} sweep={!finetune} />
              {isAudio && s.picker_enabled && (
                <div className="help">
                  For music, the validation loss mostly measures how well the LoRA re-creates the held-out songs from their tags; it
                  rises once it starts memorising its songs, which can be before their sound is fully learned. Listen to the samples too.
                </div>
              )}
              {(s.picker_enabled || s.bleed_enabled) && (
                <div className="help">
                  Each saved checkpoint costs about {evalCost(s, s.val_dataset ? "N" : s.val_holdout)}, using the profile's sampler for images.
                  {!s.save_every && <span className="validation warning" style={{ marginTop: 6 }}>Save every is 0, so only the final LoRA will be evaluated.</span>}
                </div>
              )}
            </div>
          </div>
          </>}
        </div>

        <div className="create-side">
          <div className="create-side-cards">
          <div className="card card-pad summary">
            <h2 className="side-title">Run summary</h2>
            <div className="kv"><span>Model</span><span>{family?.label || "—"}</span></div>
            <div className="kv"><span>Profile</span><span className="ellipsis">{profile?.name || "—"}</span></div>
            {refSound ? <>
              <div className="kv"><span>Make</span><span>RefMod · sound</span></div>
              <div className="kv"><span>Dataset{chosen.length === 1 ? "" : "s"}</span><span>{chosen.length || "—"}</span></div>
              <div className="kv"><span>Sources</span><span>{refSounds ? [chosen.reduce((n, c) => n + (c.d.audio || 0), 0) && plural(chosen.reduce((n, c) => n + (c.d.audio || 0), 0), "sound file"),
                refClips && plural(refClips, "clip")].filter(Boolean).join(" · ") : "—"}</span></div>
              <div className="kv"><span>Length</span><span>≤ {soundCapped ? (refCap / AUDIO_TOKENS_PER_SECOND).toFixed(1) : s.refmod_seconds} s</span></div>
              <div className="kv"><span>Tokens</span><span>≤ {(soundCapped ? refCap : soundTokens).toLocaleString()}{soundCapped ? " (capped)" : ""}</span></div>
              <div className="kv"><span>File size</span><span>≤ {fmtSize((soundCapped ? refCap : soundTokens) * 32 * 2)}</span></div>
              <div className="kv"><span>Concept</span><span>{AUDIO_CONCEPTS.find(([c]) => c === s.refmod_concept)?.[1] || s.refmod_concept}</span></div>
            </> : refmod ? <>
              <div className="kv"><span>Make</span><span>RefMod · {refCompressed ? "compressed" : "full"}</span></div>
              <div className="kv"><span>Dataset{chosen.length === 1 ? "" : "s"}</span><span>{chosen.length || "—"}</span></div>
              <div className="kv"><span>References</span><span>{refImages + refClips
                ? [refImages && plural(refImages, "image"), refClips && plural(refClips, "clip")].filter(Boolean).join(" · ") + (refMerged ? " · merged" : "")
                : "—"}</span></div>
              <div className="kv"><span>{refCompressed ? "Grid" : "Size"}</span><span>{refCompressed ? `${s.refmod_grid} cells, long edge` : `${s.refmod_size} px short edge`}</span></div>
              <div className="kv"><span>Tokens</span><span>{refImages + refClips ? `≤ ${(refCapped ? refCap : refTokens).toLocaleString()}${refCapped ? " (capped)" : ""}` : "—"}</span></div>
              <div className="kv"><span>File size</span><span>{refImages + refClips ? `≤ ${fmtSize((refCapped ? refCap : refTokens) * 4 * 24 * 2)}` : "—"}</span></div>
              <div className="kv"><span>Concept</span><span>{REFMOD_CONCEPTS.find(([c]) => c === s.refmod_concept)?.[1].split(" · ")[0] || s.refmod_concept}</span></div>
            </> : <>
            <div className="kv"><span>Training adapter</span><span>{profile?.data?.training_adapter ? "On" : "Off"}</span></div>
            {slider && <div className="kv"><span>Train</span><span>Slider</span></div>}
            <div className="kv"><span>{finetune ? "Train" : "Network"}</span><span>{finetune
              ? `Whole model${vram && !vram.error && vram.adapter_params ? ` · ${(vram.adapter_params / 1e9).toFixed(2)}B weights` : ""}`
              : (lokr ? `LoKr · Factor ${s.lokr_factor === -1 ? "auto" : s.lokr_factor}` : `LoRA · Rank ${s.rank}`)
                + (extra ? " · all layers" : "")}</span></div>
            {vram && !vram.error && vram.adapter_params > 0 && (
              <div className="kv"><span>Output size</span><span>≈ {finetune ? `${saveGb.toFixed(1)} GB` : `${Math.round((vram.adapter_params * 2) / 1e6)} MB`}</span></div>
            )}
            {slider && <div className="kv"><span>Keeps</span><span>{keepLayout ? `layout above ${s.slider_layout_sigma}`
              : preserve.filter((p) => p.trim()).length ? plural(preserve.filter((p) => p.trim()).length, "attribute") : "—"}</span></div>}
            <div className="kv"><span>Dataset{chosen.length === 1 ? "" : "s"}</span><span>{chosen.length || (rendered ? `${s.slider_images} rendered images` : "Not selected")}</span></div>
            {pairing && chosen.length > 0 && (() => {
              const found = chosen.map((c) => paired[c.id]);
              const withN = found.reduce((n, p) => n + (p?.with || 0), 0);
              const files = chosen.reduce((n, c, k) => n + (found[k]?.of ?? c.files), 0);
              return <div className="kv"><span>With {pairing.noun}s</span><span>{found.some((p) => p === undefined) ? "…"
                : withN ? `${withN} of ${plural(files, "file")}` : "none"}</span></div>;
            })()}
            {(chosen.length > 0 || rendered) && (isAudio ? <>
              <div className="kv"><span>Clips</span><span>{Number(s.clip_seconds) ? `${s.clip_seconds} s` : "whole songs"}</span></div>
              <div className="kv"><span>Songs</span><span>{perEpoch || "—"}</span></div>
            </> : <>
              <div className="kv"><span>Resolution{resolutions.length > 1 ? "s" : ""}</span><span>{resolutions.join(" · ") || "—"}</span></div>
              <div className="kv"><span>Items per epoch</span><span>{perEpoch || "—"}</span></div>
              <div className="kv"><span>Epochs</span><span>{epochs ? epochs.toFixed(1) : "—"}</span></div>
            </>)}
            <div className="kv"><span>Steps</span><span>{Number(s.steps).toLocaleString()}</span></div>
            <div className="kv"><span>Saves<Info text="Checkpoints saved during the run, the final one included (Save every)." /></span><span>{(s.save_every ? Math.floor((s.steps - 1) / s.save_every) + 1 : 1)}</span></div>
            <div className="kv"><span>Keep last N saves<Info text="How many of the step saves stay on disk; the final save is always kept." /></span><span>{Number(s.keep_last) ? s.keep_last : "All"}</span></div>
            {!slider && s.picker_enabled && <div className="kv"><span>Checkpoint picker</span><span>On</span></div>}
            {!isAudio && s.bleed_enabled && <div className="kv"><span>Concept bleed</span><span>On</span></div>}
            {!isAudio && !slider && !refmod && s.likeness_enabled !== false && <div className="kv"><span>Likeness score</span><span>On</span></div>}
            </>}
            {!slider && !refmod && missingCaps > 0 && <div className="validation warning" style={{ marginTop: 10 }}>{missingCaps} file{missingCaps === 1 ? " has" : "s have"} no caption: {missingCaps === 1 ? "it trains" : "they train"} on the trigger word only.</div>}
          </div>
          {!refmod && (
            <MemoryEstimate proj={vram} value={Number(s.offload) || 0} onChange={set("offload")} gpu={target} ram={sys?.ram} noProfile={!profileId}
              lowVram={family?.streams_text_encoder ? { on: lowVram, onChange: set("low_vram") } : null} finetune={finetune} />
          )}
          </div>
          {edit ? (
            <button className="btn primary create-submit" disabled={busy || !!blocked} onClick={() => submit()}><IconSave /> Save changes</button>
          ) : (
            <div className="create-actions">
              <button className="btn create-submit" disabled={busy || !!blocked} onClick={() => submit()}
                title="Add it to the Queue as ready: it runs when you press Start there"><IconPlus /> Add without starting</button>
              <button className="btn primary create-submit" disabled={busy || !!blocked} onClick={() => submit(false, true)}
                title="Queue it to run after the jobs ahead of it, on the next free GPU"><IconPlay /> Add to queue</button>
            </div>
          )}
          {edit && <button className="btn ghost" style={{ width: "100%" }} onClick={() => go("queue", edit.id)}>Cancel</button>}
          {blocked && <div className="help create-blocked">{blocked}</div>}
        </div>
        {restartAsk && (
          <ConfirmDialog title="Start again from step 0?" danger confirmLabel="Save and start again" message={restartAsk}
            onClose={() => setRestartAsk("")} onConfirm={() => submit(true)} />
        )}
      </div>
    </div>
  );
}
