"""Presets: a job's settings saved by name, for one model family, to start new jobs from; exported as a small JSON file
and imported on another machine.

A preset is the recipe, not the run: it has no job name, output name, datasets or GPU, and leaves out what's about
the last job's subject (its sample and slider prompts, ``SUBJECT``) unless it's saved with them, and what names
something on this machine (``LOCAL``). Its settings are checked for its family as a job's are when it's saved or
imported, and again whenever presets are listed (``problem``), since what Dainamo takes can change."""

from __future__ import annotations

import json
import re
import time
from urllib.parse import quote

from fastapi import APIRouter, Body, HTTPException, Response
from pydantic import BaseModel

from ...engine.families import get_family
from .. import db
from .common import family_or_400, job_or_404, not_found
from .jobs import checked_settings

router = APIRouter(prefix="/api/presets")

FORMAT = "dainamo-preset"  # an exported preset's "format"
VERSION = 1
# about the job's subject: left out unless the preset is saved with its prompts
SUBJECT = ("sample_prompts", "slider_target", "slider_positive", "slider_negative", "slider_preserve",
           "refmod_description")
# names a dataset or folder on this machine: never kept
LOCAL = ("val_dataset", "refmod_copy_to")


class PresetIn(BaseModel):
    name: str
    family: str = ""  # with ``settings``; a job's own (``job_id``) otherwise
    settings: dict | None = None
    job_id: str = ""  # instead of ``family`` and ``settings``: a job's
    profile_name: str = ""
    include_prompts: bool = False
    replace: bool = False  # a preset of this family with this name is replaced (otherwise that's a 409)


def preset_or_404(pid: str) -> dict:
    return db.query_one("SELECT * FROM presets WHERE id=?", (pid,)) or not_found("Preset not found")


def _recipe(family: str, settings: dict, prompts: bool) -> dict:
    """``settings`` checked for ``family`` as a job's are (400 if they don't pass), without what a preset leaves out."""
    Family = family_or_400(family)
    out = checked_settings(Family, dict(settings))
    for k in LOCAL + SUBJECT:
        if k in LOCAL or not prompts or not out.get(k):  # an empty one is as good as none
            out.pop(k, None)
    return out


def _problem(p: dict) -> str:
    """Why the preset's settings wouldn't make a job now ("" if they would)."""
    try:
        _recipe(p["family"], p["settings"] or {}, True)
        return ""
    except HTTPException as e:
        return str(e.detail)


def _summary(p: dict) -> dict:
    try:
        label = get_family(p["family"]).info.label
    except KeyError:
        label = p["family"]
    s = p["settings"] or {}
    return {**p, "family_label": label, "problem": _problem(p),
            "has_prompts": any(s.get(k) for k in SUBJECT)}


def _named(family: str, name: str) -> dict | None:
    return db.query_one("SELECT * FROM presets WHERE family=? AND name=? COLLATE NOCASE", (family, name))


def _free_name(family: str, name: str) -> str:
    """``name``, or "name (2)", "name (3)", ... when a preset of ``family`` has it."""
    out, n = name, 1
    while _named(family, out):
        n += 1
        out = f"{name} ({n})"
    return out


def _insert(name: str, family: str, profile_name: str, settings: dict) -> str:
    pid = db.new_id()
    db.execute("INSERT INTO presets (id, name, family, profile_name, settings, created, updated) VALUES (?,?,?,?,?,?,?)",
               (pid, name, family, profile_name, json.dumps(settings), db.now(), db.now()))
    return pid


@router.get("")
def list_presets(family: str = ""):
    """Every preset (or ``family``'s), by name: each with its family's label, ``problem`` (why it wouldn't make a
    job now; "" if it would) and ``has_prompts``."""
    rows = db.query("SELECT * FROM presets" + (" WHERE family=?" if family else "") + " ORDER BY name COLLATE NOCASE",
                    (family,) if family else ())
    return [_summary(p) for p in rows]


@router.post("")
def save_preset(body: PresetIn):
    """Save settings as a preset: the New job form's (``family``, ``settings``) or a job's (``job_id``: its first
    dataset's resolution, flip and caption dropout, which are what a new dataset starts with)."""
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Give the preset a name")
    profile_name = body.profile_name.strip()
    if body.job_id:
        cfg = job_or_404(body.job_id)["config"] or {}
        if (cfg.get("settings") or {}).get("extract_enabled") or (cfg.get("settings") or {}).get("merge_enabled"):
            raise HTTPException(400, "An extraction or merge has no training settings to keep")
        family, settings = cfg.get("family", ""), dict(cfg.get("settings") or {})
        first = (cfg.get("datasets") or [{}])[0]
        for k in ("resolution", "flip", "caption_dropout"):
            if first.get(k) is not None:
                settings[k] = first[k]
        profile_name = profile_name or cfg.get("profile_name", "")
    elif body.settings is not None and body.family:
        family, settings = body.family, body.settings
    else:
        raise HTTPException(400, "Give the settings and their model family, or a job")
    recipe = _recipe(family, settings, body.include_prompts)
    old = _named(family, name)
    if old and not body.replace:
        raise HTTPException(409, f"A preset named {old['name']!r} exists already")
    if old:
        db.execute("UPDATE presets SET name=?, profile_name=?, settings=?, updated=? WHERE id=?",
                   (name, profile_name, json.dumps(recipe), db.now(), old["id"]))
        return _summary(preset_or_404(old["id"]))
    return _summary(preset_or_404(_insert(name, family, profile_name, recipe)))


@router.delete("/{pid}")
def delete_preset(pid: str):
    preset_or_404(pid)
    db.execute("DELETE FROM presets WHERE id=?", (pid,))
    return {"ok": True}


def exported(p: dict) -> dict:
    return {"format": FORMAT, "version": VERSION, "name": p["name"], "family": p["family"],
            "profile_name": p.get("profile_name") or "", "exported": time.strftime("%Y-%m-%d"),
            "settings": p["settings"] or {}}


@router.get("/{pid}/export")
def export_preset(pid: str):
    """The preset as a JSON file to import on another machine (``import_presets``)."""
    p = preset_or_404(pid)
    name = re.sub(r"[\\/:*?\"<>|]+", "_", p["name"]).strip() or "preset"
    name += ".dainamo-preset.json"
    ascii_name = re.sub(r"[^A-Za-z0-9._ ()-]+", "_", name)
    return Response(json.dumps(exported(p), indent=2) + "\n", media_type="application/json", headers={
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name, safe='')}"})


@router.post("/import")
def import_presets(body: dict | list = Body(...)):
    """Presets from exported files: one (``exported``), a list of them, or {"presets": [...]}. Each is checked as a
    saved one is; one that doesn't pass, or is for a model this Dainamo doesn't have, is skipped with the reason. A
    name a preset of its family has already gets " (2)" and so on. -> {imported: [preset], skipped: [{name, reason}]}"""
    items = body.get("presets") if isinstance(body, dict) and "format" not in body else body
    items = items if isinstance(items, list) else [items]
    imported, skipped = [], []
    for it in items:
        name = str(it.get("name") or "").strip() if isinstance(it, dict) else ""
        try:
            if not isinstance(it, dict) or it.get("format") != FORMAT:
                raise HTTPException(400, "It isn't a Dainamo preset")
            if int(it.get("version") or 0) > VERSION:
                raise HTTPException(400, "It's from a newer Dainamo: update this one to import it")
            if not name:
                raise HTTPException(400, "It has no name")
            family, settings = str(it.get("family") or ""), it.get("settings")
            if not isinstance(settings, dict):
                raise HTTPException(400, "It has no settings")
            try:
                get_family(family)
            except KeyError:
                raise HTTPException(400, f"It's for a model this Dainamo doesn't have ({family or 'none'})")
            recipe = _recipe(family, settings, True)  # it was saved with its prompts or without
            pid = _insert(_free_name(family, name), family, str(it.get("profile_name") or ""), recipe)
            imported.append(_summary(preset_or_404(pid)))
        except HTTPException as e:
            skipped.append({"name": name or "(unnamed)", "reason": str(e.detail)})
    if not imported and not skipped:
        raise HTTPException(400, "The file has no presets in it")
    return {"imported": imported, "skipped": skipped}
