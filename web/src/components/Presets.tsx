import { useRef, useState } from "react";
import { api, fmtTime, type Preset } from "../api";
import { IconDownload, IconSave, IconTrash, IconUpload } from "./icons";
import { ConfirmDialog, Modal, usePoll, useToast } from "./ui";

/** Save under a name: the New job form's settings (``family``, ``settings``) or a job's (``jobId``), with or without
 * the sample prompts. A name a preset of the family has already asks to replace it. ``onSaved``: after it's saved. */
export function SavePreset({ family, settings, jobId, profileName, defaultName = "", onSaved }: {
  family?: string; settings?: Record<string, unknown>; jobId?: string; profileName?: string; defaultName?: string;
  onSaved?: (p: Preset) => void;
}) {
  const toast = useToast();
  const [name, setName] = useState(defaultName);
  const [prompts, setPrompts] = useState(false);
  const [busy, setBusy] = useState(false);
  const [taken, setTaken] = useState("");
  const save = async (replace = false) => {
    setBusy(true);
    try {
      const p = await api.post<Preset>("/api/presets", {
        name: name.trim(), include_prompts: prompts, replace, profile_name: profileName || "",
        ...(jobId ? { job_id: jobId } : { family, settings }),
      });
      toast(replace ? `Preset “${p.name}” replaced` : `Saved as preset “${p.name}”`);
      onSaved?.(p);
    } catch (e: any) {
      if (e.status === 409) setTaken(e.message);
      else toast(e.message, true);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row">
        <input style={{ flex: 1 }} value={name} placeholder="Preset name, e.g. MOSS LoKr style" aria-label="Preset name"
          onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && !busy && save()} />
        <button className="btn primary" disabled={!name.trim() || busy} onClick={() => save()}><IconSave /> Save preset</button>
      </div>
      <label className="check"><input type="checkbox" checked={prompts} onChange={(e) => setPrompts(e.target.checked)} />
        Include the sample prompts (for training the same subject again)</label>
      <span className="help">Everything but the job's name, output name, datasets and GPU. Each dataset's resolution,
        flip and caption dropout are kept as the first dataset has them.</span>
      {taken && <ConfirmDialog title="Replace the preset?" message={`${taken}. Replace it with these settings?`} confirmLabel="Replace"
        onConfirm={() => save(true)} onClose={() => setTaken("")} />}
    </div>
  );
}

/** Presets for ``family``: save the form's settings as one, load one (``onLoad``; none when editing a job), export one
 * to a file, import files (for any model), delete one. */
export function PresetsDialog({ family, familyLabel, settings, profileName, onLoad, onClose }: {
  family: string; familyLabel: string; settings: Record<string, unknown>; profileName?: string;
  onLoad?: (p: Preset) => void; onClose: () => void;
}) {
  const toast = useToast();
  const [all, reload] = usePoll<Preset[]>("/api/presets", 0);
  const [deleting, setDeleting] = useState<Preset | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const mine = (all || []).filter((p) => p.family === family);
  const others = (all || []).length - mine.length;

  const importFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    const items: unknown[] = [];
    for (const f of Array.from(files)) {
      try {
        const v = JSON.parse(await f.text());
        items.push(...(Array.isArray(v) ? v : v?.presets && !v.format ? v.presets : [v]));
      } catch {
        toast(`${f.name} isn't a preset file`, true);
      }
    }
    if (file.current) file.current.value = "";
    if (!items.length) return;
    try {
      const r = await api.post<{ imported: Preset[]; skipped: { name: string; reason: string }[] }>("/api/presets/import", items);
      const elsewhere = r.imported.filter((p) => p.family !== family);
      const parts = [r.imported.length ? `Imported ${r.imported.map((p) => `“${p.name}”`).join(", ")}` : "",
        elsewhere.length ? `(${elsewhere.length} for another model: choose its profile to see ${elsewhere.length === 1 ? "it" : "them"})` : "",
        ...r.skipped.map((x) => `Skipped “${x.name}”: ${x.reason}`)];
      toast(parts.filter(Boolean).join(" · "), !r.imported.length);
      reload();
    } catch (e: any) {
      toast(e.message, true);
    }
  };

  const del = async (p: Preset) => {
    try {
      await api.del(`/api/presets/${p.id}`);
      toast(`Deleted preset “${p.name}”`);
      reload();
    } catch (e: any) {
      toast(e.message, true);
    }
  };

  return (
    <Modal title={`Presets · ${familyLabel}`} onClose={onClose} wide footer={
      <>
        <input ref={file} type="file" accept=".json,application/json" multiple hidden onChange={(e) => importFiles(e.target.files)} />
        <button className="btn" onClick={() => file.current?.click()}><IconUpload /> Import…</button>
        <span className="spacer" />
        <button className="btn ghost" onClick={onClose}>Close</button>
      </>
    }>
      <div className="stack" style={{ gap: 16 }}>
        <div className="stack" style={{ gap: 6 }}>
          <div className="small muted">Save these settings</div>
          <SavePreset family={family} settings={settings} profileName={profileName} onSaved={reload} />
        </div>
        <div className="stack" style={{ gap: 6 }}>
          <div className="small muted">{familyLabel} presets</div>
          {all && !mine.length && <div className="help">None yet. Save this job's settings above, or import a file exported from another machine.</div>}
          <div className="preset-list">
            {mine.map((p) => (
              <div key={p.id} className="preset-row">
                <div className="preset-text">
                  <div className="ellipsis">{p.name}</div>
                  <div className="help ellipsis">
                    {[p.settings.network_type === "lokr" ? `LoKr ${p.settings.lokr_factor}` : p.settings.finetune_enabled ? "Finetune" : p.settings.slider_enabled ? "Slider" : `LoRA ${p.settings.rank}`,
                      String(p.settings.optimizer || ""), `${p.settings.steps} steps`, p.has_prompts ? "with prompts" : "",
                      p.profile_name ? `made with ${p.profile_name}` : "", `saved ${fmtTime(p.updated)}`].filter(Boolean).join(" · ")}
                  </div>
                  {p.problem && <div className="validation error">It wouldn't make a job now: {p.problem}</div>}
                </div>
                {onLoad && <button className="btn sm primary" onClick={() => { onLoad(p); onClose(); }}
                  title={p.problem ? "Load it, then fix what the form says" : "Replace the form's settings with these (the name, datasets and GPU stay)"}>Load</button>}
                <a className="btn sm icon" href={`/api/presets/${p.id}/export`} download title="Export to a file" aria-label={`Export ${p.name}`}><IconDownload /></a>
                <button className="btn sm icon ghost" onClick={() => setDeleting(p)} title="Delete" aria-label={`Delete ${p.name}`}><IconTrash /></button>
              </div>
            ))}
          </div>
          {others > 0 && <div className="help">{others} preset{others === 1 ? " is" : "s are"} for other models: choose a profile of that model to see {others === 1 ? "it" : "them"}.</div>}
        </div>
      </div>
      {deleting && <ConfirmDialog title="Delete the preset?" message={`“${deleting.name}” is deleted. Jobs made from it aren't changed.`}
        confirmLabel="Delete" danger onConfirm={() => del(deleting)} onClose={() => setDeleting(null)} />}
    </Modal>
  );
}
