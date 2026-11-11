import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { IconDown, IconPlus, IconTrash, IconUp, IconX } from "./icons";
import { Modal } from "./ui";

/* Ideogram 4's JSON captions, laid out by hand: a description, an optional style, the background, and elements
 * (objects and text) placed in boxes drawn on a canvas of the image's shape. The rules are the server's
 * (dainamo/engine/families/ideogram4/caption.py): this writes the keys in the order the model was trained on, and
 * POST /api/captions/check says what's still wrong. Boxes are [y_min, x_min, y_max, x_max], whole numbers 0-1000 on
 * each axis from the top left, so a square on a wide image is a wide box in numbers. */

export type Box = [number, number, number, number];
export type CaptionElement = { type: "obj" | "text"; bbox?: Box; text?: string; desc: string; color_palette?: string[] };
export type CaptionStyle = {
  aesthetics?: string; lighting?: string; photo?: string; medium?: string; art_style?: string; color_palette?: string[];
};
export type JsonCaption = {
  high_level_description?: string; style_description?: CaptionStyle;
  compositional_deconstruction: { background: string; elements: CaptionElement[] };
};

const MEDIA = ["photograph", "illustration", "painting", "3d_render", "graphic_design"];
const PALETTE_MAX = 16, ELEMENT_PALETTE_MAX = 5, MIN_SIDE = 4;
const str = (v: unknown) => (typeof v === "string" ? v : v == null ? "" : String(v));
const palette = (v: unknown) => (Array.isArray(v) ? v.map(str).filter(Boolean) : undefined);

/** The caption in ``text`` when it's an Ideogram 4 JSON caption (it has a compositional_deconstruction), else null. */
export function parseCaption(text: string): JsonCaption | null {
  const t = (text || "").trim();
  if (!t.startsWith("{")) return null;
  let v: any;
  try { v = JSON.parse(t); } catch { return null; }
  if (!v || typeof v !== "object" || Array.isArray(v) || typeof v.compositional_deconstruction !== "object" || !v.compositional_deconstruction) return null;
  const cd = v.compositional_deconstruction;
  const elements: CaptionElement[] = (Array.isArray(cd.elements) ? cd.elements : []).filter((e: any) => e && typeof e === "object").map((e: any) => {
    const box = Array.isArray(e.bbox) && e.bbox.length === 4 && e.bbox.every((n: unknown) => typeof n === "number") ? e.bbox as Box : undefined;
    return {
      type: e.type === "text" ? "text" : "obj", desc: str(e.desc), ...(box ? { bbox: box } : {}),
      ...(e.type === "text" ? { text: str(e.text) } : {}), ...(palette(e.color_palette) ? { color_palette: palette(e.color_palette) } : {}),
    };
  });
  const sd = v.style_description && typeof v.style_description === "object" ? v.style_description : null;
  const style: CaptionStyle | undefined = sd ? {
    aesthetics: str(sd.aesthetics), lighting: str(sd.lighting), medium: str(sd.medium),
    ...(sd.photo != null ? { photo: str(sd.photo) } : {}), ...(sd.art_style != null ? { art_style: str(sd.art_style) } : {}),
    ...(palette(sd.color_palette) ? { color_palette: palette(sd.color_palette) } : {}),
  } : undefined;
  return {
    ...(v.high_level_description != null ? { high_level_description: str(v.high_level_description) } : {}),
    ...(style ? { style_description: style } : {}),
    compositional_deconstruction: { background: str(cd.background), elements },
  };
}

export const isCaption = (text: string) => parseCaption(text) !== null;

/** The caption as the model was trained on it: its keys in the trained order, compact, characters as they are
 * (JSON.stringify writes no \u escapes for them). Blank optional parts are left out. */
export function dumpCaption(c: JsonCaption): string {
  const out: Record<string, unknown> = {};
  if (c.high_level_description?.trim()) out.high_level_description = c.high_level_description.trim();
  const s = c.style_description;
  if (s) {
    const photo = s.photo != null;
    const keys = photo ? ["aesthetics", "lighting", "photo", "medium", "color_palette"] : ["aesthetics", "lighting", "medium", "art_style", "color_palette"];
    const style: Record<string, unknown> = {};
    for (const k of keys) {
      const v = (s as any)[k];
      if (k === "color_palette") { if (v?.length) style[k] = v; } else style[k] = str(v).trim();
    }
    out.style_description = style;
  }
  out.compositional_deconstruction = {
    background: c.compositional_deconstruction.background.trim(),
    elements: c.compositional_deconstruction.elements.map((e) => ({
      type: e.type, ...(e.bbox ? { bbox: e.bbox } : {}), ...(e.type === "text" ? { text: e.text ?? "" } : {}),
      desc: e.desc.trim(), ...(e.color_palette?.length ? { color_palette: e.color_palette } : {}),
    })),
  };
  return JSON.stringify(out);
}

/** A caption to start from: ``text`` if it's one, else plain text as its description. */
function startFrom(text: string): JsonCaption {
  return parseCaption(text) || {
    ...(text.trim() ? { high_level_description: text.trim() } : {}),
    compositional_deconstruction: { background: "", elements: [] },
  };
}

const clamp = (n: number) => Math.max(0, Math.min(1000, Math.round(n)));
const order = (a: number, b: number): [number, number] => (a <= b ? [a, b] : [b, a]);
const label = (e: CaptionElement) => (e.type === "text" && e.text ? `“${e.text.split("\n")[0]}”` : e.desc.split(/[.,;]/)[0] || (e.type === "text" ? "Text" : "Object"));

type Drag = { kind: "draw" | "move" | "resize"; index: number; corner?: number; start: [number, number]; box: Box; created?: boolean };

/** The canvas: the elements' boxes over the image (or a blank of its shape). Drag on an empty spot to draw a box
 * (a new object, or the element waiting for one), drag a box to move it, drag a corner to resize it; arrows nudge
 * the chosen box, Delete takes its box away. */
function Canvas({ caption, onChange, selected, onSelect, waiting, onDrawn, image, ratio }: {
  caption: JsonCaption; onChange: (els: CaptionElement[]) => void; selected: number; onSelect: (i: number) => void;
  waiting: number | null; onDrawn: () => void; image?: string; ratio: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);
  const els = caption.compositional_deconstruction.elements;
  const at = (e: React.PointerEvent): [number, number] => {
    const r = ref.current!.getBoundingClientRect();
    return [clamp(((e.clientY - r.top) / r.height) * 1000), clamp(((e.clientX - r.left) / r.width) * 1000)];
  };
  const put = (i: number, box: Box | undefined, list = els) => onChange(list.map((x, j) => {
    if (j !== i) return x;
    const { bbox: _, ...rest } = x;
    return box ? { ...rest, bbox: box } : rest;
  }));
  const down = (e: React.PointerEvent, index: number, kind: Drag["kind"], corner?: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    ref.current!.focus();
    ref.current!.setPointerCapture(e.pointerId);
    const p = at(e);
    if (kind === "draw") {
      let list = els;
      let i = waiting ?? -1;
      if (i < 0) { // a new object, drawn first and described next
        list = [...els, { type: "obj", desc: "" }];
        i = list.length - 1;
      }
      drag.current = { kind, index: i, start: p, box: [p[0], p[1], p[0], p[1]], created: waiting == null };
      put(i, [p[0], p[1], p[0], p[1]], list);
      onSelect(i);
      onDrawn();
      return;
    }
    onSelect(index);
    drag.current = { kind, index, corner, start: p, box: els[index].bbox! };
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const [y, x] = at(e);
    const [y0, x0, y1, x1] = d.box;
    let box: Box;
    if (d.kind === "draw") {
      const [ya, yb] = order(d.start[0], y), [xa, xb] = order(d.start[1], x);
      box = [ya, xa, yb, xb];
    } else if (d.kind === "move") {
      const dy = Math.max(-y0, Math.min(1000 - y1, y - d.start[0])), dx = Math.max(-x0, Math.min(1000 - x1, x - d.start[1]));
      box = [y0 + dy, x0 + dx, y1 + dy, x1 + dx];
    } else { // corners: 0 top left, 1 top right, 2 bottom right, 3 bottom left; the opposite one stays
      const top = d.corner === 0 || d.corner === 1, left = d.corner === 0 || d.corner === 3;
      const [ya, yb] = order(top ? y : y0, top ? y1 : y), [xa, xb] = order(left ? x : x0, left ? x1 : x);
      box = [ya, xa, yb, xb];
    }
    put(d.index, box);
  };
  const up = () => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    const b = els[d.index]?.bbox;
    if (b && (b[2] - b[0] < MIN_SIDE || b[3] - b[1] < MIN_SIDE)) { // a click, not a box
      if (d.created) { onChange(els.filter((_, j) => j !== d.index)); onSelect(-1); }
      else put(d.index, d.kind === "draw" ? undefined : d.box);
    }
  };
  const key = (e: React.KeyboardEvent) => {
    const b = els[selected]?.bbox;
    if (!b) return;
    const step = e.shiftKey ? 25 : 5;
    const by: Record<string, [number, number]> = { ArrowUp: [-step, 0], ArrowDown: [step, 0], ArrowLeft: [0, -step], ArrowRight: [0, step] };
    if (by[e.key]) {
      e.preventDefault();
      const dy = Math.max(-b[0], Math.min(1000 - b[2], by[e.key][0])), dx = Math.max(-b[1], Math.min(1000 - b[3], by[e.key][1]));
      put(selected, [b[0] + dy, b[1] + dx, b[2] + dy, b[3] + dx]);
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      put(selected, undefined);
    }
  };
  return (
    <div className="lay-canvas-wrap">
      <div ref={ref} className={"lay-canvas" + (waiting != null ? " waiting" : "")} tabIndex={0} aria-label="Layout canvas"
        style={{ aspectRatio: `${ratio}`, width: `min(100%, calc(62vh * ${ratio}))` }}
        onPointerDown={(e) => down(e, -1, "draw")} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onKeyDown={key}>
        {image && <img src={image} alt="" draggable={false} />}
        {els.map((el, i) => el.bbox && (
          <div key={i} className={`lay-box ${el.type}` + (i === selected ? " on" : "")}
            style={{ top: `${el.bbox[0] / 10}%`, left: `${el.bbox[1] / 10}%`, height: `${(el.bbox[2] - el.bbox[0]) / 10}%`, width: `${(el.bbox[3] - el.bbox[1]) / 10}%` }}
            onPointerDown={(e) => down(e, i, "move")}>
            <span className="lay-tag">{i + 1} {label(el)}</span>
            {i === selected && [0, 1, 2, 3].map((c) => (
              <span key={c} className={`lay-handle c${c}`} onPointerDown={(e) => down(e, i, "resize", c)} />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

/** Colors as uppercase #RRGGBB chips, each picked with the system color picker. */
function Palette({ value, max, onChange }: { value: string[] | undefined; max: number; onChange: (v: string[] | undefined) => void }) {
  const list = value || [];
  const set = (next: string[]) => onChange(next.length ? next : undefined);
  return (
    <div className="lay-palette">
      {list.map((c, i) => (
        <span key={i} className="lay-swatch" title={c}>
          <input type="color" value={/^#[0-9A-F]{6}$/i.test(c) ? c : "#000000"} aria-label={`Color ${i + 1}`}
            onChange={(e) => set(list.map((x, j) => (j === i ? e.target.value.toUpperCase() : x)))} />
          <button type="button" className="lay-swatch-x" aria-label={`Remove ${c}`} onClick={() => set(list.filter((_, j) => j !== i))}><IconX /></button>
        </span>
      ))}
      {list.length < max && <button type="button" className="btn sm ghost" onClick={() => set([...list, "#808080"])}><IconPlus /> Color</button>}
    </div>
  );
}

/** The layout editor in a dialog. ``value``: the prompt or caption (a JSON caption, or plain text that becomes its
 * description); ``onApply`` gets the JSON caption. ``size``: the image's width and height in pixels when known (its
 * shape sets the canvas's); ``image``: a picture to lay the boxes over (a dataset file). */
export function LayoutEditor({ value, onApply, onClose, size, image, title = "Layout" }: {
  value: string; onApply: (text: string) => void; onClose: () => void; size?: [number, number]; image?: string; title?: string;
}) {
  const [cap, setCap] = useState<JsonCaption>(() => startFrom(value));
  const [selected, setSelected] = useState(-1);
  const [waiting, setWaiting] = useState<number | null>(null);
  const [natural, setNatural] = useState<[number, number] | null>(null);
  const [problems, setProblems] = useState<string[] | null>(null);
  const text = dumpCaption(cap);
  useEffect(() => { // the server's checks, once typing pauses
    const t = setTimeout(() => {
      api.post<{ problems: string[] }>("/api/captions/check", { text, format: "ideogram4" })
        .then((r) => setProblems(r.problems)).catch(() => setProblems(null));
    }, 350);
    return () => clearTimeout(t);
  }, [text]);
  useEffect(() => {
    if (!image || size) return;
    const im = new Image();
    im.onload = () => setNatural([im.naturalWidth, im.naturalHeight]);
    im.src = image;
  }, [image, size]);
  const dims = size || natural;
  const ratio = dims && dims[0] > 0 && dims[1] > 0 ? dims[0] / dims[1] : 1;
  const els = cap.compositional_deconstruction.elements;
  const setEls = (elements: CaptionElement[]) => setCap((c) => ({ ...c, compositional_deconstruction: { ...c.compositional_deconstruction, elements } }));
  const setEl = (i: number, patch: Partial<CaptionElement>) => setEls(els.map((e, j) => (j === i ? { ...e, ...patch } : e)));
  const add = (type: CaptionElement["type"]) => {
    setEls([...els, type === "text" ? { type, text: "", desc: "" } : { type, desc: "" }]);
    setSelected(els.length);
    setWaiting(els.length);
  };
  const remove = (i: number) => {
    setEls(els.filter((_, j) => j !== i));
    setSelected(-1);
    setWaiting(null);
  };
  const swap = (i: number, j: number) => {
    if (j < 0 || j >= els.length) return;
    const next = [...els];
    [next[i], next[j]] = [next[j], next[i]];
    setEls(next);
    setSelected(j);
  };
  const style = cap.style_description;
  const kind = !style ? "none" : style.photo != null ? "photo" : "art";
  const setStyle = (patch: Partial<CaptionStyle> | null) => setCap((c) => {
    if (patch === null) { const { style_description: _, ...rest } = c; return rest; }
    return { ...c, style_description: { ...(c.style_description || {}), ...patch } };
  });
  const setKind = (k: string) => {
    if (k === "none") return setStyle(null);
    const { photo, art_style, ...rest } = style || {};
    setCap((c) => ({ ...c, style_description: k === "photo"
      ? { ...rest, photo: photo ?? art_style ?? "", medium: "photograph" }
      : { ...rest, art_style: art_style ?? photo ?? "", medium: rest.medium === "photograph" || !rest.medium ? "illustration" : rest.medium } }));
  };
  const sel = els[selected];
  const px = (b: Box) => dims ? ` · ${Math.round(((b[3] - b[1]) / 1000) * dims[0])} × ${Math.round(((b[2] - b[0]) / 1000) * dims[1])} px` : "";
  return (
    <Modal wide title={title} onClose={onClose}
      footer={<>
        <span className="help modal-why">{problems == null ? "" : problems.length ? `${problems.length} thing${problems.length > 1 ? "s" : ""} to fix (below)` : "Well-formed: the keys and boxes are as the model was trained on them."}</span>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" onClick={() => { onApply(text); onClose(); }}>Apply</button>
      </>}>
      <div className="lay">
        <div className="lay-left">
          <Canvas caption={cap} onChange={setEls} selected={selected} onSelect={setSelected} waiting={waiting}
            onDrawn={() => setWaiting(null)} image={image} ratio={ratio} />
          <div className="help">
            {waiting != null ? `Drag on the canvas to draw element ${waiting + 1}'s box.` : "Drag on an empty spot to draw a new object's box; drag a box to move it, its corners to resize it. Arrows nudge the chosen box (Shift: more), Delete removes its box."}
            {dims ? ` The canvas is the image's shape (${dims[0]} × ${dims[1]}), so draw things at the shape they should have.` : ""}
          </div>
          {sel?.bbox && <div className="small muted mono">Element {selected + 1}: [{sel.bbox.join(", ")}] (y, x, y, x){px(sel.bbox)}</div>}
        </div>
        <div className="lay-right stack" style={{ gap: 12 }}>
          <label className="field"><span>High-level description</span>
            <textarea rows={2} value={cap.high_level_description || ""} placeholder="A short prompt: the subjects, the medium and the composition"
              onChange={(e) => setCap((c) => ({ ...c, high_level_description: e.target.value }))} />
          </label>
          <div className="field">
            <span>Style <span className="faint">· optional</span></span>
            <div className="seg">
              {[["none", "None"], ["photo", "Photograph"], ["art", "Other medium"]].map(([k, l]) => (
                <button key={k} type="button" className={kind === k ? "on" : ""} onClick={() => setKind(k)}>{l}</button>
              ))}
            </div>
            {style && (
              <div className="lay-style">
                <label className="field"><span>Aesthetics</span><input value={style.aesthetics || ""} placeholder="moody, cinematic, desaturated" onChange={(e) => setStyle({ aesthetics: e.target.value })} /></label>
                <label className="field"><span>Lighting</span><input value={style.lighting || ""} placeholder="golden hour, rim light" onChange={(e) => setStyle({ lighting: e.target.value })} /></label>
                {kind === "photo"
                  ? <label className="field"><span>Photo</span><input value={style.photo || ""} placeholder="35mm, f/1.4, eye-level" onChange={(e) => setStyle({ photo: e.target.value })} /></label>
                  : <label className="field"><span>Art style</span><input value={style.art_style || ""} placeholder="flat vector illustration, bold outlines" onChange={(e) => setStyle({ art_style: e.target.value })} /></label>}
                <label className="field"><span>Medium</span>
                  <input list="lay-media" value={style.medium || ""} disabled={kind === "photo"} onChange={(e) => setStyle({ medium: e.target.value })} />
                  <datalist id="lay-media">{MEDIA.filter((m) => m !== "photograph").map((m) => <option key={m} value={m} />)}</datalist>
                </label>
                <div className="field" style={{ gridColumn: "1 / -1" }}><span>Palette <span className="faint">· up to {PALETTE_MAX}</span></span>
                  <Palette value={style.color_palette} max={PALETTE_MAX} onChange={(v) => setStyle({ color_palette: v })} />
                </div>
              </div>
            )}
          </div>
          <label className="field"><span>Background</span>
            <textarea rows={2} value={cap.compositional_deconstruction.background} placeholder="The scene's shell: sky, ground, walls, distant scenery, the overall light"
              onChange={(e) => setCap((c) => ({ ...c, compositional_deconstruction: { ...c.compositional_deconstruction, background: e.target.value } }))} />
          </label>
          <div className="field">
            <span>Elements <span className="faint">· the ones at the back first</span></span>
            {els.map((el, i) => (
              <div key={i} className={`lay-el ${el.type}` + (i === selected ? " on" : "")} onFocus={() => setSelected(i)} onClick={() => setSelected(i)}>
                <div className="row" style={{ gap: 6 }}>
                  <span className="lay-num">{i + 1}</span>
                  <div className="seg">
                    {(["obj", "text"] as const).map((t) => (
                      <button key={t} type="button" className={el.type === t ? "on" : ""}
                        onClick={() => setEl(i, t === "text" ? { type: t, text: el.text ?? "" } : { type: t, text: undefined })}>{t === "obj" ? "Object" : "Text"}</button>
                    ))}
                  </div>
                  <span className="spacer" />
                  {el.bbox
                    ? <button type="button" className="btn sm ghost" onClick={() => setEl(i, { bbox: undefined })} title="Leave its place to the model">Remove box</button>
                    : <button type="button" className={"btn sm" + (waiting === i ? " primary" : "")} onClick={() => setWaiting(waiting === i ? null : i)}>{waiting === i ? "Drawing…" : "Draw box"}</button>}
                  <button type="button" className="btn sm ghost icon" aria-label="Move back" title="Further back" disabled={i === 0} onClick={() => swap(i, i - 1)}><IconUp /></button>
                  <button type="button" className="btn sm ghost icon" aria-label="Move forward" title="Further forward" disabled={i === els.length - 1} onClick={() => swap(i, i + 1)}><IconDown /></button>
                  <button type="button" className="btn sm ghost icon danger" aria-label="Delete element" onClick={(e) => { e.stopPropagation(); remove(i); }}><IconTrash /></button>
                </div>
                {el.type === "text" && (
                  <textarea rows={2} className="mono" value={el.text ?? ""} placeholder={"The words exactly as written;\nEnter starts a new line"}
                    aria-label={`Element ${i + 1} text`} onChange={(e) => setEl(i, { text: e.target.value })} />
                )}
                <textarea rows={2} value={el.desc} aria-label={`Element ${i + 1} description`}
                  placeholder={el.type === "text" ? "Size, typeface, weight, color, placement" : "What it is first, then its look: colors, materials, pose"}
                  onChange={(e) => setEl(i, { desc: e.target.value })} />
                <Palette value={el.color_palette} max={ELEMENT_PALETTE_MAX} onChange={(v) => setEl(i, { color_palette: v })} />
              </div>
            ))}
            <div className="row" style={{ gap: 8 }}>
              <button type="button" className="btn sm" onClick={() => add("obj")}><IconPlus /> Object</button>
              <button type="button" className="btn sm" onClick={() => add("text")}><IconPlus /> Text</button>
            </div>
          </div>
          {problems && problems.length > 0 && (
            <ul className="lay-problems">{problems.map((p, i) => <li key={i}>{p}</li>)}</ul>
          )}
          <details>
            <summary className="muted small" style={{ cursor: "pointer" }}>JSON ({text.length} characters)</summary>
            <pre className="lay-json mono">{text}</pre>
          </details>
        </div>
      </div>
    </Modal>
  );
}

/** A "Layout" button that opens the editor on ``value`` and writes the JSON caption back with ``onChange``. */
export function LayoutButton({ value, onChange, size, image, title }: {
  value: string; onChange: (text: string) => void; size?: [number, number]; image?: string; title?: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="btn sm" onClick={() => setOpen(true)}
        title="Lay the prompt out as a JSON caption: elements and text placed in boxes">{isCaption(value) ? "Edit layout" : "Layout…"}</button>
      {open && <LayoutEditor value={value} onApply={onChange} onClose={() => setOpen(false)} size={size} image={image} title={title} />}
    </>
  );
}
