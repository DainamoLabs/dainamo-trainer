import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, byFamily, fmtClock, fmtLeft, q, type Family, type Profile } from "../api";
import { IconCheck, IconDown, IconDownload, IconFile, IconFolder, IconAlert, IconLeft, IconMore, IconMute, IconPause, IconPlayFill, IconRight, IconUp, IconVolume, IconX } from "./icons";

/** A profile <select>'s options, under a heading per family. */
export function ProfileOptions({ profiles, families }: { profiles: Profile[]; families: Family[] }) {
  return (
    <>
      {byFamily(profiles, families).map((g) => (
        <optgroup key={g.id} label={g.label}>
          {g.profiles.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </optgroup>
      ))}
    </>
  );
}

// ---- modal ---------------------------------------------------------------
const ARROWS: Record<string, number> = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 };

/** A dialog. It takes the focus when it opens (a field or button in it with autoFocus keeps it) and gives it back
 * when it closes; the arrow keys move between its footer's buttons and Enter presses the one in focus. Keys pressed
 * in it stay in it, so the page behind (a lightbox's arrows, the clip editor's keys) doesn't act on them too. */
export function Modal(props: { title: React.ReactNode; onClose: () => void; children: React.ReactNode; footer?: React.ReactNode; wide?: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  const [opener] = useState(() => document.activeElement as HTMLElement | null); // before an autoFocus in it moves it
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && props.onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [props.onClose]);
  useEffect(() => {
    if (box.current && !box.current.contains(document.activeElement)) box.current.focus();
    return () => { if (opener && document.contains(opener)) opener.focus(); };
  }, []);
  const onKey = (e: React.KeyboardEvent) => {
    e.stopPropagation();
    if (e.key === "Escape") return props.onClose();
    const by = ARROWS[e.key];
    const at = document.activeElement;
    const buttons = [...box.current!.querySelectorAll<HTMLButtonElement>(".modal-foot button:not(:disabled)")];
    const i = buttons.indexOf(at as HTMLButtonElement);
    if (!by || !buttons.length || (i < 0 && at !== box.current) || e.altKey || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    buttons[i < 0 ? (by > 0 ? 0 : buttons.length - 1) : (i + by + buttons.length) % buttons.length].focus();
  };
  return (
    <div className="modal-bg" onMouseDown={(e) => e.target === e.currentTarget && props.onClose()}>
      <div className={"modal" + (props.wide ? " wide" : "")} ref={box} tabIndex={-1} role="dialog" aria-modal="true" onKeyDown={onKey}>
        <div className="modal-head">
          <h3>{props.title}</h3>
          <div className="spacer" />
          <button className="btn ghost icon" onClick={props.onClose} aria-label="Close"><IconX /></button>
        </div>
        <div className="modal-body">{props.children}</div>
        {props.footer && <div className="modal-foot">{props.footer}</div>}
      </div>
    </div>
  );
}

// ---- toast ---------------------------------------------------------------
type ToastT = { msg: string; err?: boolean; id: number };
const ToastCtx = createContext<(msg: string, err?: boolean) => void>(() => {});
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toast, setToast] = useState<ToastT | null>(null);
  const show = useCallback((msg: string, err?: boolean) => {
    const id = Date.now();
    setToast({ msg, err, id });
    setTimeout(() => setToast((t) => (t && t.id === id ? null : t)), err ? 6000 : 3000);
  }, []);
  return (
    <ToastCtx.Provider value={show}>
      {children}
      {toast && <div className={"toast" + (toast.err ? " err" : "")}>{toast.msg}</div>}
    </ToastCtx.Provider>
  );
}

/** A call whose failure would otherwise go unseen (a Cancel, a reload): ``attempt(api.post(...), "Couldn't cancel")``
 * toasts its error, after ``what`` when given, and resolves to its result (undefined when it failed). */
export function useToastErrors() {
  const toast = useToast();
  return useCallback(<T,>(work: Promise<T>, what?: string): Promise<T | undefined> =>
    work.catch((e: any) => {
      toast(what ? `${what}: ${e?.message || e}` : String(e?.message || e), true);
      return undefined;
    }), [toast]);
}

/** A list that couldn't be loaded: what went wrong, and Try again, in place of an empty list. */
export function LoadError({ what, error, onRetry }: { what: string; error: string; onRetry?: () => void }) {
  return (
    <div className="error-box load-error" role="alert">
      <span>Couldn't load {what}: {error}</span>
      {onRetry && <button className="btn sm" onClick={onRetry}>Try again</button>}
    </div>
  );
}

/** A background task's strip (captioning, a split, a download, an upscale): an icon, what it's doing, how far it
 * is and its current file or message, with Cancel while it runs (``cancelLabel`` when Cancel isn't what it does);
 * when it's over, what it did, any errors and (with ``onDismiss``) a way to put it away. ``done``/``total`` show as
 * "3 / 10" after the label and fill the bar, ``pct`` fills it when there's no count, and neither shows it busy.
 * ``eta``: seconds left, shown after the count while it runs ("· 2m 5s left"; null: not known yet).
 * A failed Cancel is toasted. ``actions``: more buttons, beside Cancel. ``bar``: the progress bar shows (by default
 * while it runs; a paused download's shows where it stopped). */
export function TaskProgress({ icon, label, done, total, pct, eta, detail, running, bar = running, onCancel, cancelLabel = "Cancel", onDismiss, errors, actions, className }: {
  icon?: React.ReactNode; label: React.ReactNode; done?: number; total?: number; pct?: number | null; eta?: number | null; detail?: React.ReactNode;
  running: boolean; bar?: boolean; onCancel?: () => Promise<unknown> | void; cancelLabel?: string; onDismiss?: () => void; errors?: string[];
  actions?: React.ReactNode; className?: string;
}) {
  const attempt = useToastErrors();
  const [busy, setBusy] = useState(false);
  const counted = total != null && total > 0 && done != null;
  const fill = counted ? (100 * done!) / Math.max(1, total!) : pct;
  const cancel = async () => {
    if (!onCancel) return;
    setBusy(true);
    await attempt(Promise.resolve(onCancel()), `Couldn't ${cancelLabel.toLowerCase()}`);
    setBusy(false);
  };
  return (
    <div className={"task-progress" + (className ? " " + className : "")}>
      <div className="task-head">
        {icon && <span className="task-icon" aria-hidden="true">{icon}</span>}
        <span className="task-text">
          {label}{counted && running ? ` ${done!.toLocaleString()} / ${total!.toLocaleString()}` : ""}
          {running && eta != null && <span className="muted"> · {fmtLeft(eta)}</span>}
          {detail && <span className="faint"> {detail}</span>}
        </span>
        <span className="spacer" />
        {actions}
        {running && onCancel && <button className="btn sm" disabled={busy} onClick={cancel}><IconX /> {cancelLabel}</button>}
        {!running && onDismiss && <button className="btn ghost icon sm" aria-label="Dismiss" title="Dismiss" onClick={onDismiss}><IconX /></button>}
      </div>
      {bar && (fill != null ? <div className="progress"><div style={{ width: `${Math.min(100, Math.max(0, fill))}%` }} /></div>
        : <div className="progress busy"><div /></div>)}
      {!!errors?.length && <div className="error-box task-errors">{errors.slice(-5).map((e, i) => <div key={i}>{e}</div>)}</div>}
    </div>
  );
}

// ---- polling -------------------------------------------------------------
/** ``url``'s answer, fetched now and every ``ms`` (0: once, and again when ``deps`` change), a reload, and the last
 * error. Nothing is fetched while ``url`` is null. The last answer stays while a new url loads, unless ``fresh``: then
 * the answer and error are only ever the current url's (none while it's null or loading). */
export function usePoll<T>(url: string | null, ms: number, deps: unknown[] = [], fresh = false): [T | null, () => void, string | null] {
  const [data, setData] = useState<{ url: string; v: T } | null>(null);
  const [err, setErr] = useState<{ url: string; msg: string } | null>(null);
  // requests are numbered: an answer is shown when it's newer than the one shown (an older one arriving late is dropped)
  const sent = useRef(0);
  const shown = useRef(0);
  const load = useCallback(() => {
    if (!url) return Promise.resolve();
    const my = ++sent.current;
    const newest = () => my > shown.current && ((shown.current = my), true);
    return api.get<T>(url).then(
      (d) => { if (newest()) { setData({ url, v: d }); setErr(null); } },
      (e) => { if (newest()) setErr({ url, msg: String(e.message || e) }); },
    );
  }, [url]);
  useEffect(() => {
    // a poll waits for the last one: a server slower than ``ms`` isn't sent requests faster than it answers
    let busy = false;
    const poll = () => {
      if (busy) return;
      busy = true;
      load().finally(() => { busy = false; });
    };
    poll();
    if (!ms) return;
    const t = setInterval(poll, ms);
    return () => clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [load, ms, ...deps]);
  const reload = useCallback(() => { load(); }, [load]);
  const mine = (x: { url: string } | null) => !!x && (!fresh || x.url === url);
  return [mine(data) ? data!.v : null, reload, mine(err) ? err!.msg : null];
}

// ---- file browser ----------------------------------------------------------
type FsList = { path: string; parent: string; dirs: string[]; files: { name: string; size: number }[]; sep: string; roots: string[] };

export function fmtSize(n: number) {
  if (n > 1e9) return (n / 1e9).toFixed(1) + " GB";
  if (n > 1e6) return (n / 1e6).toFixed(1) + " MB";
  return Math.round(n / 1e3) + " KB";
}

export function FileBrowser(props: { start: string; mode: "file" | "dir"; exts?: string; onPick: (p: string) => void; onClose: () => void }) {
  const [list, setList] = useState<FsList | null>(null);
  const [path, setPath] = useState(props.start || "~");
  const [typed, setTyped] = useState("");
  const [sel, setSel] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.get<FsList>(`/api/fs?path=${q(path)}&exts=${q(props.exts || "")}`).then(
      (l) => { setList(l); setTyped(l.path); setErr(null); setSel(null); },
      (e) => setErr(e.message),
    );
  }, [path, props.exts]);

  const join = (n: string) => (/[\\/]$/.test(list!.path) ? list!.path + n : list!.path + (list!.sep || "/") + n);
  return (
    <Modal
      title={props.mode === "dir" ? "Choose folder" : "Choose file"}
      onClose={props.onClose}
      footer={
        <>
          <button className="btn ghost" onClick={props.onClose}>Cancel</button>
          {props.mode === "dir" ? (
            <button className="btn primary" disabled={!list} onClick={() => props.onPick(sel ? join(sel) : list!.path)}>
              Use {sel ? "selected" : "this"} folder
            </button>
          ) : (
            <button className="btn primary" disabled={!sel} onClick={() => sel && props.onPick(join(sel))}>Select file</button>
          )}
        </>
      }
    >
      <div className="row" style={{ marginBottom: 10 }}>
        <button className="btn icon" title="Up" disabled={!list} onClick={() => list && setPath(list.parent)}><IconUp /></button>
        <input className="mono" value={typed} onChange={(e) => setTyped(e.target.value)} onKeyDown={(e) => e.key === "Enter" && setPath(typed)} />
      </div>
      {!!list?.roots?.length && (
        <div className="row wrap" style={{ gap: 6, marginBottom: 10 }}>
          {list.roots.map((r) => (
            <button key={r} className={"btn sm" + (list.path.toUpperCase().startsWith(r.toUpperCase()) ? " primary" : "")} onClick={() => setPath(r)}>{r.replace(/\\$/, "")}</button>
          ))}
        </div>
      )}
      {err && <div className="error-box" style={{ marginBottom: 10 }}>{err}</div>}
      <div className="fs-list">
        {list?.dirs.map((d) => (
          <div key={d} className={"fs-item dir" + (props.mode === "dir" && sel === d ? " sel" : "")}
            onClick={() => (props.mode === "dir" ? setSel(d) : setPath(join(d)))}
            onDoubleClick={() => setPath(join(d))}>
            <IconFolder /> <span className="ellipsis">{d}</span>
          </div>
        ))}
        {props.mode === "file" && list?.files.map((f) => (
          <div key={f.name} className={"fs-item" + (sel === f.name ? " sel" : "")} onClick={() => setSel(f.name)}
            onDoubleClick={() => props.onPick(join(f.name))}>
            <IconFile /> <span className="ellipsis">{f.name}</span><span className="spacer" /><span className="faint small">{fmtSize(f.size)}</span>
          </div>
        ))}
        {list && list.dirs.length === 0 && (props.mode === "dir" || list.files.length === 0) && (
          <div className="fs-item faint">Empty</div>
        )}
      </div>
      <p className="help" style={{ marginTop: 8 }}>
        {props.mode === "dir" ? "Click to select, double-click to open." : "Double-click a folder to open it, a file to choose it."}
      </p>
    </Modal>
  );
}

// whether the server can open this computer's own file dialog for this browser (asked once; false once it fails)
let nativeDialog: Promise<boolean> | null = null;
const canOpenNative = () => (nativeDialog ??= api.get<{ available: boolean }>("/api/fs/native").then((r) => r.available, () => false));

type BrowseOpts = { mode: "file" | "dir"; start: string; exts?: string; title?: string };

/** A Browse button: the computer's own file dialog when the server can show one for this browser (it's on the same
 *  machine, with a desktop), else the page's file browser (another device, or no dialog program). ``browse`` opens
 *  it, ``waiting`` is true while the computer's dialog is open, and ``browser`` is the page's, to render. */
export function useBrowse(onPick: (p: string) => void) {
  const toast = useToast();
  const [inPage, setInPage] = useState<BrowseOpts | null>(null);
  const [waiting, setWaiting] = useState(false);
  const browse = async (o: BrowseOpts) => {
    if (waiting) return;
    if (await canOpenNative()) {
      setWaiting(true);
      try {
        const r = await api.post<{ path: string | null }>("/api/fs/pick", { ...o, exts: o.exts || "" });
        if (r.path) onPick(r.path);
        return;
      } catch (e: any) {
        if (e?.status === 409) return toast("A file dialog is already open. It may be behind this window.", true);
        nativeDialog = Promise.resolve(false); // it can't open one after all: the page's browser from now on
      } finally {
        setWaiting(false);
      }
    }
    setInPage(o);
  };
  const browser = inPage && (
    <FileBrowser start={inPage.start ? (inPage.mode === "dir" ? inPage.start : inPage.start.replace(/[\\/][^\\/]*$/, "") || "/") : "~"}
      mode={inPage.mode} exts={inPage.exts} onClose={() => setInPage(null)} onPick={(p) => { setInPage(null); onPick(p); }} />
  );
  return { browse, waiting, browser };
}

export function PathInput(props: {
  value: string; onChange: (v: string) => void; mode?: "file" | "dir"; exts?: string; placeholder?: string;
  validation?: { level: string; message: string };
  title?: string; // the computer's file dialog's title
  extra?: React.ReactNode; // after Browse, e.g. a Download button
}) {
  const { browse, waiting, browser } = useBrowse(props.onChange);
  const v = props.validation;
  return (
    <div className="stack" style={{ gap: 5 }}>
      <div className="row">
        <input className="mono" value={props.value} placeholder={props.placeholder} onChange={(e) => props.onChange(e.target.value)} />
        <button type="button" className="btn" disabled={waiting}
          onClick={() => browse({ mode: props.mode || "file", start: props.value, exts: props.exts, title: props.title })}>
          {waiting ? "Choosing…" : "Browse"}
        </button>
        {props.extra}
      </div>
      {v && (
        <div className={"validation " + v.level}>
          {v.level === "ok" ? <IconCheck width={13} height={13} /> : <IconAlert width={13} height={13} />} {v.message}
        </div>
      )}
      {browser}
    </div>
  );
}

/** Comma-separated image paths with a Browse button that appends one. */
export function ImagesInput(props: { value: string; onChange: (v: string) => void; multiple: boolean; placeholder: string }) {
  const { browse, waiting, browser } = useBrowse((p) =>
    props.onChange(props.multiple && props.value.trim() ? `${props.value.trim()}, ${p}` : p));
  return (
    <div className="row">
      <input className="mono" value={props.value} placeholder={props.placeholder} onChange={(e) => props.onChange(e.target.value)} />
      <button type="button" className="btn" disabled={waiting}
        onClick={() => browse({ mode: "file", start: props.value.split(",").pop()?.trim() || "", exts: ".png,.jpg,.jpeg,.webp", title: "Choose an image" })}>
        {waiting ? "Choosing…" : "Browse"}
      </button>
      {browser}
    </div>
  );
}

const TIP_WIDTH = 280;

/** An "i" beside a setting's name that explains it, on hover, keyboard focus or a tap (phones can't hover). The
 * explanation is placed on the page itself, above the "i" (below it near the top), so no card or scroll area
 * cuts it off, and it follows the "i" when the page scrolls (focusing an "i" off screen scrolls to it). A click
 * on it doesn't reach the label it's in. */
export function Info({ text }: { text: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState<{ left: number; top: number; width: number; below: boolean } | null>(null);
  useEffect(() => {
    if (!open) return;
    const place = () => {
      const r = ref.current?.getBoundingClientRect();
      if (!r) return;
      const width = Math.min(TIP_WIDTH, window.innerWidth - 16);
      const left = Math.min(Math.max(8, r.left + r.width / 2 - width / 2), window.innerWidth - width - 8);
      const below = r.top < 160;
      setAt({ left, top: below ? r.bottom + 8 : r.top - 8, width, below });
    };
    place();
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [open]);
  const show = () => setOpen(true);
  const hide = () => setOpen(false);
  return (
    <span ref={ref} className="info-i" tabIndex={0} role="button" aria-label={text}
      onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide} onKeyDown={(e) => e.key === "Escape" && hide()}
      onPointerUp={(e) => e.pointerType !== "mouse" && show()} // a tap; tapping elsewhere blurs it
      onClick={(e) => { e.preventDefault(); e.stopPropagation(); show(); }}>
      i
      {open && at && createPortal(
        <div className={"info-tip" + (at.below ? " below" : "")} role="tooltip" style={{ left: at.left, top: at.top, width: at.width }}>{text}</div>,
        document.body)}
    </span>
  );
}

/** A number field. Cleared to type a new number, it stays blank (rather than jumping to 0) and the value stays as it
 * was until a number is typed; left blank, it shows the value again. A value that isn't a number (NaN) shows blank. */
export function Num(props: {
  label: React.ReactNode; v: number; on: (n: number) => void; step?: number; min?: number; max?: number; help?: string; info?: string;
  disabled?: boolean; placeholder?: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <label className="field">
      <span>{props.label}{props.info && <Info text={props.info} />}</span>
      <input type="number" value={draft ?? (Number.isFinite(props.v) ? props.v : "")} step={props.step ?? 1} min={props.min} max={props.max}
        disabled={props.disabled} placeholder={props.placeholder} onBlur={() => setDraft(null)}
        onChange={(e) => {
          const t = e.target.value; // "" while what's typed isn't a number yet ("-", "1e")
          if (t === "" || !Number.isFinite(Number(t))) return setDraft(t);
          setDraft(null);
          props.on(Number(t));
        }} />
      {props.help && <span className="help">{props.help}</span>}
    </label>
  );
}

export function StatusPill({ status }: { status: string }) {
  return <span className={"pill " + status}><span className="dot" />{status.charAt(0).toUpperCase() + status.slice(1)}</span>;
}

/** A song: its spectrogram (``poster``) above a player, and a link to its score (ABC) when it has one. */
export function AudioCard({ src, poster, score, autoPlay, title }: {
  src: string; poster?: string; score?: string; autoPlay?: boolean; title?: React.ReactNode;
}) {
  return (
    <div className="audio-card" onClick={(e) => e.stopPropagation()}>
      {title && <div className="audio-title">{title}</div>}
      {poster && <img src={poster} alt="Spectrogram" loading="lazy" />}
      <AudioPlayer src={src} autoPlay={autoPlay} />
      {score && <a className="small" href={score} target="_blank" rel="noreferrer">Score (ABC notation)</a>}
    </div>
  );
}

/** A song's player: play, where it is of how long, seeking, mute and (with ``download``, the file's name) download.
 * Starting one pauses any other playing on the page. The one audio player: the Sandbox's results, the lightbox and
 * sample cards all use it. */
export function AudioPlayer({ src, download, autoPlay }: { src: string; download?: string; autoPlay?: boolean }) {
  const ref = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [at, setAt] = useState(0);
  const [length, setLength] = useState(0);
  const [muted, setMuted] = useState(false);
  const toggle = () => {
    const a = ref.current;
    if (!a) return;
    if (a.paused) {
      document.querySelectorAll("audio").forEach((o) => o !== a && o.pause());
      a.play().catch(() => setPlaying(false));
    } else a.pause();
  };
  const pct = length ? (100 * at) / length : 0;
  return (
    <div className="player" onClick={(e) => e.stopPropagation()}>
      <audio ref={ref} src={src} preload={autoPlay ? "auto" : "metadata"} autoPlay={autoPlay} muted={muted} onLoadedMetadata={(e) => setLength(e.currentTarget.duration || 0)}
        onTimeUpdate={(e) => setAt(e.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />
      <button type="button" className="player-play" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? <IconPause /> : <IconPlayFill />}</button>
      <span className="player-time">{fmtClock(at)} / {fmtClock(length)}</span>
      <input type="range" className="player-seek" min={0} max={length || 1} step={0.1} value={at} aria-label="Position"
        style={{ "--p": `${pct}%` } as React.CSSProperties}
        onChange={(e) => { const t = Number(e.target.value); if (ref.current) ref.current.currentTime = t; setAt(t); }} />
      <button type="button" className="player-btn" onClick={() => setMuted(!muted)} aria-label={muted ? "Unmute" : "Mute"} title={muted ? "Unmute" : "Mute"}>
        {muted ? <IconMute /> : <IconVolume />}
      </button>
      {download && <a className="player-btn" href={src} download={download} aria-label="Download" title="Download"><IconDownload /></a>}
    </div>
  );
}

// the aspect ratios worth naming, to say which one an image or video is (or is near)
const ASPECTS = [[1, 1], [5, 4], [4, 3], [3, 2], [16, 9], [2, 1], [21, 9], [3, 1]].flatMap(([a, b]) => a === b ? [[a, b]] : [[a, b], [b, a]]);

function aspect(w: number, h: number): string | null {
  for (const [a, b] of ASPECTS) {
    if (a * h === b * w) return `${a}:${b}`;
    if (Math.abs((w / h) / (a / b) - 1) < 0.015) return `≈ ${a}:${b}`;
  }
  return null;
}

/** Full-screen view of an image, a video (``video``) or a song (``audio``: its poster and score). With ``info`` (a
 * dataset file's), a panel at the bottom shows its name, its size in pixels and its length (as the browser reads
 * them), ``details`` and its caption, which ``info.onCaption`` makes editable, and ``info.actions`` (buttons) under
 * it. ``nav`` adds previous and next (the arrow keys too) through a list of files, ``at`` of ``count``; ``navY``
 * adds up and down (a job's samples: left and right through steps, up and down through prompts). An edited caption
 * is saved before moving on or closing; if that fails, the view stays. */
export function Lightbox({ src, video, audio, info, nav, navY, onClose }: {
  src: string; video?: boolean; audio?: { poster?: string; score?: string; title?: React.ReactNode };
  info?: { name: string; caption: string; details?: React.ReactNode[]; onCaption?: (caption: string) => Promise<void>; actions?: React.ReactNode };
  nav?: { at: number; count: number; go: (step: -1 | 1) => void; noun?: string };
  navY?: { at: number; count: number; go: (step: -1 | 1) => void; noun: string };
  onClose: () => void;
}) {
  const toast = useToast();
  const [shape, setShape] = useState<{ src: string; facts: string[] } | null>(null);
  const [draft, setDraft] = useState(info?.caption ?? "");
  useEffect(() => setDraft(info?.caption ?? ""), [src, info?.caption]);
  const dirty = !!info?.onCaption && draft.trim() !== info.caption;
  const busy = useRef(false);
  // save an edited caption, then do ``then`` (move or close)
  const leave = async (then?: () => void) => {
    if (busy.current) return;
    busy.current = true;
    try {
      if (dirty) await info!.onCaption!(draft);
      then?.();
    } catch (e: any) {
      toast(e.message, true);
    } finally {
      busy.current = false;
    }
  };
  const step = (s: -1 | 1, n = nav) => {
    if (n && n.at + s >= 0 && n.at + s < n.count) leave(() => n.go(s));
  };
  const keys = useRef<(e: KeyboardEvent) => void>(() => {});
  keys.current = (e) => {
    if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) return; // typing a caption
    if (e.key === "Escape") leave(onClose);
    else if (nav && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
      e.preventDefault(); // not a seek in a focused video
      step(e.key === "ArrowLeft" ? -1 : 1);
    } else if (navY && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      step(e.key === "ArrowUp" ? -1 : 1, navY);
    }
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const measure = (w: number, h: number, sec?: number) => {
    if (!w || !h) return;
    const r = aspect(w, h);
    setShape({ src, facts: [`${w} × ${h} px`, ...(r ? [r] : []),
      sec != null && isFinite(sec) ? fmtClock(sec) : `${((w * h) / 1e6).toFixed(2)} MP`] });
  };
  const media = audio ? <AudioCard src={src} autoPlay {...audio} />
    : video ? <video src={src} controls autoPlay loop onClick={(e) => e.stopPropagation()}
        onLoadedMetadata={(e) => measure(e.currentTarget.videoWidth, e.currentTarget.videoHeight, e.currentTarget.duration)} />
    : <img src={src} alt="" onLoad={(e) => measure(e.currentTarget.naturalWidth, e.currentTarget.naturalHeight)} />;
  const arrow = (s: -1 | 1) => nav && (
    <button className={"lightbox-nav " + (s < 0 ? "prev" : "next")} title={s < 0 ? "Previous (←)" : "Next (→)"}
      disabled={nav.at + s < 0 || nav.at + s >= nav.count} onClick={(e) => { e.stopPropagation(); step(s); }}>
      {s < 0 ? <IconLeft /> : <IconRight />}
    </button>
  );
  if (!info) return (
    <div className="lightbox" onClick={onClose}>
      {nav ? <>
        <div className="lightbox-media">{arrow(-1)}{media}{arrow(1)}</div>
        <span className="lightbox-count">{nav.at + 1} / {nav.count}</span>
      </> : media}
    </div>
  );
  const facts = [...(shape?.src === src ? shape.facts : []), ...(info.details || [])];
  return (
    <div className="lightbox with-info" onClick={() => leave(onClose)}>
      <div className="lightbox-media">{arrow(-1)}{media}{arrow(1)}</div>
      <div className="lightbox-info" onClick={(e) => e.stopPropagation()}>
        <div className="lightbox-facts">
          {nav && <span className="lightbox-pos">{nav.at + 1} / {nav.count}</span>}
          <strong className="ellipsis" title={info.name}>{info.name}</strong>
          {facts.map((f, i) => <span key={i}>{f}</span>)}
        </div>
        {info.onCaption ? (
          <div className="lightbox-edit">
            <textarea value={draft} rows={3} placeholder="No caption: write one" onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); leave(); }
                if (e.key === "Escape") e.currentTarget.blur(); // then Escape again closes
              }} />
            <div className="row small">
              <span className={"faint" + (dirty ? "" : " key-hint")}>{dirty ? "Edited: saved when you move on, or Ctrl+Enter" : nav ? "← → for the other files" : ""}</span>
              <span className="spacer" />
              {dirty && <button className="btn sm" onClick={() => setDraft(info.caption)}>Undo</button>}
              <button className="btn sm primary" disabled={!dirty} onClick={() => leave()}>Save</button>
            </div>
          </div>
        ) : (
          <div className="lightbox-caption">{info.caption || <span className="faint">No caption</span>}</div>
        )}
        {(info.actions || navY) && (
          <div className="row small lightbox-actions">
            {navY && navY.count > 1 && <>
              <button className="btn sm" disabled={navY.at <= 0} onClick={() => step(-1, navY)} aria-label={`Previous ${navY.noun}`} title={`Previous ${navY.noun} (↑)`}>↑</button>
              <button className="btn sm" disabled={navY.at >= navY.count - 1} onClick={() => step(1, navY)} aria-label={`Next ${navY.noun}`} title={`Next ${navY.noun} (↓)`}>↓</button>
            </>}
            <span className="faint key-hint">{[nav && `← → ${nav.noun || "file"}s`, navY && navY.count > 1 && `↑ ↓ ${navY.noun}s`, "Esc"].filter(Boolean).join(" · ")}</span>
            <span className="spacer" />
            {info.actions}
          </div>
        )}
      </div>
    </div>
  );
}

export function ConfirmDialog(props: {
  title: string; message: React.ReactNode; confirmLabel: string; danger?: boolean;
  checkbox?: string; onConfirm: (checked: boolean) => void; onClose: () => void;
}) {
  const [checked, setChecked] = useState(false);
  return (
    <Modal title={props.title} onClose={props.onClose} footer={
      <>
        {/* in focus to start with: Cancel where confirming deletes something, so a stray Enter doesn't */}
        <button className="btn ghost" autoFocus={props.danger} onClick={props.onClose}>Cancel</button>
        <button className={"btn " + (props.danger ? "danger" : "primary")} autoFocus={!props.danger} onClick={() => { props.onConfirm(checked); props.onClose(); }}>{props.confirmLabel}</button>
      </>
    }>
      <div className="stack">
        <div className="muted">{props.message}</div>
        {props.checkbox && <label className="check"><input type="checkbox" checked={checked} onChange={(e) => setChecked(e.target.checked)} />{props.checkbox}</label>}
      </div>
    </Modal>
  );
}

/** A list with nothing in it yet: an icon, what's missing, what to do about it, and the button that does it. */
export function Empty({ icon, title, children, action }: { icon: React.ReactNode; title: string; children?: React.ReactNode; action?: React.ReactNode }) {
  return (
    <div className="empty empty-lg">
      <div className="empty-icon" aria-hidden="true">{icon}</div>
      <strong>{title}</strong>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

/** Picking several cards at once: Select starts it; Done (or Esc) ends it and forgets what was picked. Esc in a dialog
 * or an enlarged file closes that, not this. */
export function useSelection() {
  const [on, setOn] = useState(false);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const stop = () => { setOn(false); setPicked(new Set()); };
  const toggle = (id: string) => setPicked((s) => {
    const next = new Set(s);
    if (!next.delete(id)) next.add(id);
    return next;
  });
  useEffect(() => {
    if (!on) return;
    const key = (e: KeyboardEvent) => { if (e.key === "Escape" && !document.querySelector(".modal-bg, .lightbox")) stop(); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [on]);
  return { on, start: () => setOn(true), stop, picked, toggle, set: (ids: string[]) => setPicked(new Set(ids)) };
}
export type Selection = ReturnType<typeof useSelection>;

/** The bar while picking: how many are picked (of ``ids``, those that can be), all or none, and what to do. */
export function SelectBar({ sel, ids, noun, info, children }: { sel: Selection; ids: string[]; noun: [string, string]; info?: React.ReactNode; children: React.ReactNode }) {
  const n = ids.filter((id) => sel.picked.has(id)).length;
  const all = ids.length > 0 && n === ids.length;
  return (
    <div className="select-bar">
      <label className="check" title={all ? "Select none" : "Select all"}>
        <input type="checkbox" checked={all} ref={(el) => { if (el) el.indeterminate = n > 0 && !all; }} onChange={() => sel.set(all ? [] : ids)} disabled={!ids.length} />
        <span>{n ? `${n} ${n === 1 ? noun[0] : noun[1]} selected` : `Select ${noun[1]}`}</span>
      </label>
      {n > 0 && info}
      <span className="spacer" />
      {children}
      <button className="btn ghost" onClick={sel.stop}>Done</button>
    </div>
  );
}

// ``sep``: a line above it, setting it apart from the items before (a delete after the tools)
export type MenuItem = { label: string; icon?: React.ReactNode; onClick: () => void; danger?: boolean; disabled?: boolean; title?: string; sep?: boolean };

/** A "⋯" button and the actions it opens: Up and Down move between them, Escape or a click elsewhere closes it. Clicks
 * in it don't reach what it's in (a card that opens on a click). */
export function Menu({ label, items, boxed, text, icon }: { label: string; items: MenuItem[]; boxed?: boolean; text?: string; icon?: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const options = () => [...(box.current?.querySelectorAll<HTMLButtonElement>(".menu-list button:not(:disabled)") || [])];
  useEffect(() => {
    if (!open) return;
    options()[0]?.focus();
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]);
  const onKey = (e: React.KeyboardEvent) => {
    if (!open) return;
    if (e.key === "Escape" || e.key === "Tab") {
      if (e.key === "Escape") e.preventDefault();
      e.stopPropagation();
      setOpen(false);
      button.current?.focus();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const all = options();
      const i = all.indexOf(document.activeElement as HTMLButtonElement);
      all[(i + (e.key === "ArrowDown" ? 1 : all.length - 1)) % all.length]?.focus();
    }
  };
  return (
    <div className="menu" ref={box} onKeyDown={onKey} onClick={(e) => e.stopPropagation()}>
      {text ? (
        // a named menu ("Tools"): its icon, its name and a caret, as a button of its row
        <button ref={button} className={"btn lg menu-text" + (open ? " on" : "")} aria-label={label} aria-haspopup="menu" aria-expanded={open}
          onClick={() => setOpen(!open)}>{icon}{text}<IconDown className="menu-caret" /></button>
      ) : (
        <button ref={button} className={(boxed ? "btn icon lg menu-btn boxed" : "btn ghost icon menu-btn") + (open ? " on" : "")} aria-label={label} title={label} aria-haspopup="menu" aria-expanded={open}
          onClick={() => setOpen(!open)}><IconMore /></button>
      )}
      {open && (
        <div className="menu-list" role="menu">
          {items.map((it) => (
            <button key={it.label} role="menuitem" className={(it.danger ? "danger" : "") + (it.sep ? " sep" : "")} disabled={it.disabled} title={it.title}
              onClick={() => { button.current?.focus(); setOpen(false); it.onClick(); }}>{it.icon}{it.label}</button>
          ))}
        </div>
      )}
    </div>
  );
}

/** "a, b and 3 more" */
/** A family's name on a badge: "MiniMax H3 (video + audio)" reads "MiniMax H3 · Video + audio". */
export function familyBadge(label: string) {
  return label.replace(/\s*\((.+)\)$/, (_, s: string) => ` · ${s[0].toUpperCase()}${s.slice(1)}`);
}

export function someNames(names: string[], max = 4): string {
  if (names.length <= max) return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names[0] || "";
  return `${names.slice(0, max).join(", ")} and ${names.length - max} more`;
}
