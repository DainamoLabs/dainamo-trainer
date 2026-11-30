"""SQLite persistence: profiles, datasets, jobs, settings and Sandbox runs, with schema migrations."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid

DATA_DIR = os.environ.get("DAINAMO_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))
DATA_DIR = os.path.abspath(DATA_DIR)
DB_PATH = os.path.join(DATA_DIR, "dainamo.db")
# where finished LoRAs and finetuned models are put (``outputs``) unless the settings say elsewhere: output/ beside
# data/, or inside a data folder set with DAINAMO_DATA
OUTPUT_DIR = os.path.join(DATA_DIR if "DAINAMO_DATA" in os.environ else os.path.dirname(DATA_DIR), "output")

# Auto-Caption styles: the prompt sent with each image, and optionally a system prompt, the style's own temperature
# and max_tokens (left out: the caption provider's), and the format of the reply ("ideogram4": a JSON caption,
# checked and tidied; left out: text). Datasets remember the style they were captioned
# with (in caption_options, with the other Auto-Caption choices).
DEFAULT_CAPTION_PROMPT = ("Describe this image in one detailed paragraph for training an image generation model. "
                          "Describe the subject, setting, lighting, composition and style. Do not start with 'This image'.")
# the "long" caption of MOSS-Image's own recaptioning prompt (its USERGUIDE.md), as plain text instead of JSON
MOSS_CAPTION_STYLE = {
    "id": "moss", "name": "MOSS-Image: detailed, with text",
    "prompt": "Describe this image in one detailed paragraph for training an image generation model: the "
              "composition, key subjects, actions, setting, colors, lighting and artistic style. Include only what "
              "is visible. Quote any visible text exactly as written (don't translate, paraphrase or correct it) and "
              "describe its layout: line breaks, order, relative position, alignment, size, font, color and spacing. "
              "Don't mention watermarks. Reply with the paragraph only, without Markdown, and don't start with "
              "'This image'.",
}
# FLUX 3 Image Klein was trained on captions its prompt upsampler wrote. This is the upsampler's text-to-image
# system prompt (dainamo/assets/flux3_pup_prompts.json, "t2i") turned to describing an image: the framing (expand a
# short request) and the request-only rules (a target canvas, planning what's left open, inventing text) are
# replaced, its other rules kept word for word (tests/test_db.py checks which). Its sampling too: temperature 0, with
# max_tokens 1024 rather than its 3584, which leaves room for layout tables; a caption is 100 to 350 words.
FLUX3_CAPTION_STYLE = {
    "id": "flux3", "name": "FLUX 3 (prompt upsampler style)",
    "prompt": "Write the caption for this image.",
    "system": "You caption the training images of a text-to-image model. Describe the attached image as ONE "
              "detailed, self-contained caption: the exact text the image model receives to generate it. Output "
              "only the caption, with no greetings, explanations, refusals, questions, Markdown, headings, JSON, "
              "coordinates, ids or angle-bracket tokens, and no quotes around it.\n\n"
              "Fidelity: describe what the image shows. Keep every visible subject, attribute, count, spatial "
              "relation, style cue and piece of wording; never guess, substitute or offer alternatives, and never "
              "hedge. Add camera optics (depth of field, bokeh, blur) only when the image shows them. For a "
              "photograph, open with the medium convention (\"Full-color outdoor photograph, ...\", \"Full-color "
              "indoor photograph, ...\", \"Studio photograph, ...\", \"Close-up photograph, ...\"); keep "
              "\"Photorealistic\" for renders. Give a photograph a few ordinary, non-ideal specifics drawn from the "
              "scene's own objects instead of the stock-photo ideal. Do not invent names, brands, logos or "
              "celebrities, or name people you recognize; keep the names written in the image. Drop appraisal and "
              "sales vocabulary, and turn moods into observable physical facts. Time of day is lighting, not "
              "rendered text.\n\n"
              "Caption format: one continuous prose block in the generative voice, never \"this image shows\", \"we "
              "can see\" or \"is visible\". Lead with medium and style, then scene, lighting and camera, then the "
              "subjects with concrete colors, materials and state. Every person in focus gets an observable "
              "profile: ethnicity, gender, age range, skin tone (\"fair skin\", \"brown skin\"), hair and clothing. "
              "Make the layout reconstructable from words: frame-relative positions (frame-left, frame-right, "
              "upper, lower, foreground, midground, background), sentence-initial anchors (\"On the left, ...\", "
              "\"In the background, ...\"), relations (holds, faces, behind) and a consistent order; describe up to "
              "about ten instances one by one, beyond that give the exact count and arrangement. Out-of-focus or "
              "distant planes are shapes, colors and silhouettes, never identities or readable text, and the "
              "background takes about a sixth of the caption. Be definite: no hedging adverbs, no quality or "
              "emotion judgments, no closing sentence about mood; state negations as what is present. Rendered "
              "text: transcribe every wording verbatim inside double quotes in its original language and script, "
              "keep the line breaks of multi-line text, and give its typography, color and placement; name "
              "canonical structures (calendar, keyboard, periodic table) exactly with their full layout. All prose "
              "is English; only quoted text keeps its language. Typical length is 100 to 350 words, more for "
              "complex scenes.\n\n"
              "Output only the caption.",
    "temperature": 0,
    "max_tokens": 1024,
}

# Ideogram 4 was trained on JSON captions (dainamo/engine/families/ideogram4/caption.py has the schema). This system
# prompt is built from the rules of its reference magic prompt (ideogram4 src/ideogram4/magic_prompt_system_prompts/
# v1.txt, Apache 2.0), turned from expanding a request into describing an image, plus the style_description of its
# docs/prompting.md. Boxes are asked for x first as "bbox_2d" (how Qwen3-VL and most vision models ground objects);
# "format": "ideogram4" makes the captioner check the reply and turn them into Ideogram's y-first "bbox"
# (caption.to_caption). Temperature 0, and room for a busy scene's elements.
IDEOGRAM4_CAPTION_STYLE = {
    "id": "ideogram4", "name": "Ideogram 4 (JSON, with boxes)",
    "prompt": "Write the JSON caption for this image.",
    "system": "You caption the training images of a text-to-image model that reads structured JSON captions. "
              "Describe the attached image as ONE JSON object and reply with only that object, minified on one "
              "line: no Markdown fences, no commentary. Keep non-ASCII characters as they are, never as \\uNNNN "
              "escapes.\n\n"
              "Keys, in exactly this order:\n"
              "{\"high_level_description\":\"...\",\"style_description\":{...},\"compositional_deconstruction\":"
              "{\"background\":\"...\",\"elements\":[...]}}\n\n"
              "high_level_description: one sentence, two at most and 50 words at most, that reads like a short "
              "prompt: the subjects, the medium and the overall composition. Start with the subject, never \"this "
              "image shows\". Leave the details to the elements. Name landmarks, products, artworks and fictional "
              "characters you recognize; never name real people.\n\n"
              "style_description, for a photograph: {\"aesthetics\",\"lighting\",\"photo\",\"medium\":"
              "\"photograph\",\"color_palette\"}; for anything else: {\"aesthetics\",\"lighting\",\"medium\","
              "\"art_style\",\"color_palette\"}, keys in that order. aesthetics: a few keywords. lighting: a short "
              "phrase. photo: the framing, angle and lens cues the image shows. medium: photograph, illustration, "
              "painting, 3d_render or graphic_design. art_style: the style, briefly (\"flat vector illustration, "
              "bold outlines\"). color_palette: the image's 3 to 8 dominant colors as uppercase \"#RRGGBB\", the "
              "most prominent first.\n\n"
              "background: the scene's shell only: sky, horizon, weather, distant scenery and distant crowds, the "
              "ground or floor and its state (wet, puddles, reflections), walls, ceiling, and the scene-wide "
              "lighting. Anything that could be picked up or placed (people, animals, furniture, vehicles, signs, "
              "decor) is an element instead. Each thing is described in exactly one place.\n\n"
              "elements: a list, things at the back first. Each is\n"
              "{\"type\":\"obj\",\"bbox_2d\":[x1,y1,x2,y2],\"desc\":\"...\"} or\n"
              "{\"type\":\"text\",\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"...\",\"desc\":\"...\"}\n"
              "- One coherent subject (a person, animal, vehicle, building, plant) is one obj, its parts described "
              "in its desc; several subjects are several elements.\n"
              "- desc: 15 to 60 words, starting with what it is, then its major attributes. People: skin tone, "
              "hair, each garment with its color, expression, pose, what they hold. Objects: shape, material, "
              "color, markings. Use single quotes for words quoted in prose. No shadows, no camera or blur "
              "language, no impressions (\"stunning\", \"vibrant\", \"luminous\"): observable properties only.\n"
              "- Text: every readable piece of text is a text element, each visually separate block its own. "
              "\"text\" holds the characters exactly as written (case, punctuation, diacritics, original language "
              "and script), with \\n where a line breaks; its desc gives the size, typeface category, weight, "
              "color, placement and effects.\n"
              "- bbox_2d: the element's tight box as [x_min, y_min, x_max, y_max], integers from 0 to 1000 across "
              "the image's width (x) and height (y), origin at the top left. Give boxes to distinct, placeable "
              "things: people, animals, products, signs, logos, text blocks. Leave the box out for dense or "
              "scattered things: a crowd, a field of flowers, falling snow, stars.\n"
              "- An element may end with its own \"color_palette\" of up to 5 colors.\n\n"
              "Be definite: one value for each property, never \"or\", \"such as\", \"various\", \"possibly\" or "
              "\"appears to\". Describe only what is visible. All prose is English; only \"text\" keeps the image's "
              "language. Reply with the JSON object only.",
    "temperature": 0,
    "max_tokens": 2048,
    "format": "ideogram4",
}

CAPTION_STYLES = [
    {"id": "detailed", "name": "Detailed paragraph", "prompt": DEFAULT_CAPTION_PROMPT},
    {"id": "short", "name": "One sentence",
     "prompt": "Describe this image in one sentence for training an image generation model: the main subject, what "
               "they're doing, the setting and the style. Do not start with 'This image'."},
    {"id": "tags", "name": "Tags",
     "prompt": "List what's in this image as comma-separated tags for training an image generation model: the "
               "subject, clothing, pose, expression, setting, lighting, style and camera framing. Lowercase tags "
               "only, no sentences."},
    {"id": "video", "name": "Video: action and camera",
     "prompt": "Describe this clip in one detailed paragraph for training a video model: the subject and setting, "
               "what happens over the clip in order, the camera movement, and the lighting and style. You only see "
               "frames, so don't describe sounds. Do not start with 'This video'."},
    MOSS_CAPTION_STYLE,
    FLUX3_CAPTION_STYLE,
    IDEOGRAM4_CAPTION_STYLE,
]

DEFAULT_SETTINGS = {
    "queue": {"mode": "sequential", "gpus": [0], "max_per_gpu": 2},
    "sandbox": {"idle_minutes": 15},
    # Sandbox "Enhance prompt": the local LLM above rewrites the prompt, with an instruction per kind of workflow
    "enhancer": {
        "image": "You rewrite prompts for a text-to-image model. Expand the user's prompt into one detailed paragraph "
                 "describing the image: the subject, their appearance and pose, the setting, lighting, colours, "
                 "composition, and the camera or art style. Keep everything the user asked for, and keep names and "
                 "unusual words (they may be trigger words) exactly as written. Don't add text, logos or watermarks "
                 "unless asked. Reply with the prompt only.",
        "edit": "You rewrite instructions for an image-editing model. Make the user's edit instruction clear and "
                "specific: say exactly what to change and what to keep the same, in one or two sentences. Keep names "
                "and unusual words (they may be trigger words) exactly as written. Reply with the instruction only.",
        "video": "You rewrite prompts for a video model that also makes sound. Expand the user's prompt into one "
                 "detailed paragraph: the subject and setting, what happens over the clip in order, the camera "
                 "movement, the lighting and style, and the sounds or speech. Keep everything the user asked for, and "
                 "keep names and unusual words (they may be trigger words) exactly as written. Reply with the prompt "
                 "only.",
        "max_tokens": 400,
        "temperature": 0.7,
    },
    "notifications": {"url": "", "kind": "ntfy", "link": "", "on_completed": True, "on_failed": True,
                      "on_stopped": False},
    "captioner": {
        "endpoint": "http://127.0.0.1:8080/v1",
        "model": "",
        "api_key": "",
        "max_tokens": 600,  # a detailed paragraph, or a clip's events in order, can take 300-500
        "temperature": 0.2,
        "video_frames": 6,
        "video_mode": "frames",  # clips go as separate frames, or "sheet": one numbered grid (one-image models)
        "thinking": False,  # a reasoning model may think before it answers (captions and prompt enhancing)
        # who answers: "server" (the endpoint above, a server you run), "llama" or "encoder" (run by Dainamo)
        "provider": "server",
    },
    # llama-server run by Dainamo for the "llama" provider (llama_server.py). gpu "auto" (a free GPU, else the
    # CPU), "cpu" or an index; ctx_size 0 sizes it for the requests
    "llama": {"binary": "", "model": "", "mmproj": "", "gpu": "auto", "ctx_size": 0, "extra_args": "",
              "idle_minutes": 10},
    # a model's text encoder writing the text, for the "encoder" provider (engine/textgen.py); gpu "auto" or an index
    "text_encoder": {"path": "", "gpu": "auto", "idle_minutes": 10},
    "speech": {"model": "large-v3-turbo", "device": "auto"},  # Whisper, for clips with sound; device "auto" or "cpu"
    # ComfyUI's models folder: the model manager looks for files in it and downloads into its subfolders
    "models": {"folder": ""},
    # where a finished job's LoRA, or finetuned model, is put (``outputs``); blank: OUTPUT_DIR
    "output": {"loras": "", "models": ""},
    "caption_styles": {"default": "detailed", "styles": CAPTION_STYLES},
}

_lock = threading.RLock()


def _conn() -> sqlite3.Connection:
    os.makedirs(DATA_DIR, exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


# Schema steps, applied in order; PRAGMA user_version counts the ones a database has. Add a new step at
# the end to change the schema (never edit a released one): a SQL script, or a function taking the
# connection for changes that need Python. Name columns in INSERTs, so added columns don't break them.
MIGRATIONS: list = [
    # 1: the original tables (databases from before versioning have them already)
    """
    CREATE TABLE IF NOT EXISTS profiles (id TEXT PRIMARY KEY, name TEXT, family TEXT, data TEXT,
        created REAL, updated REAL);
    CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, name TEXT, path TEXT, managed INTEGER,
        trigger TEXT, created REAL);
    CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, name TEXT, status TEXT, family TEXT,
        profile_name TEXT, gpu TEXT, assigned_gpu INTEGER, pid INTEGER, position REAL, created REAL,
        started REAL, finished REAL, exit_code INTEGER, config TEXT);
    CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE IF NOT EXISTS sandbox_runs (id TEXT PRIMARY KEY, created REAL, started REAL, status TEXT,
        profile_id TEXT, profile_name TEXT, family TEXT, workflow TEXT, gpu INTEGER, params TEXT,
        outputs TEXT, report TEXT, message TEXT, elapsed REAL);
    """,
    # 2: caption styles and per-dataset Auto-Caption choices (see _caption_options below)
    lambda c: _caption_options(c),
    # 3: the MOSS-Image caption style, for caption styles saved before it was a default
    lambda c: _add_caption_style(c, MOSS_CAPTION_STYLE),
    # 4: each job's folder in data/jobs, named after the job (older jobs have none: their folder is their id)
    "ALTER TABLE jobs ADD COLUMN folder TEXT;",
    # 5: the FLUX 3 caption style, for caption styles saved before it was a default
    lambda c: _add_caption_style(c, FLUX3_CAPTION_STYLE),
    # 6: the Ideogram 4 caption style, for caption styles saved before it was a default
    lambda c: _add_caption_style(c, IDEOGRAM4_CAPTION_STYLE),
    # 7: presets: a job's settings saved by name, for one model family, to start new jobs from
    """
    CREATE TABLE IF NOT EXISTS presets (id TEXT PRIMARY KEY, name TEXT, family TEXT, profile_name TEXT,
        settings TEXT, created REAL, updated REAL);
    """,
]


def _caption_options(c: sqlite3.Connection) -> None:
    """Datasets remember their Auto-Caption choices (JSON: style, clip_frames, speech); a caption prompt changed
    from the old default becomes a caption style of its own, used by default."""
    c.execute("ALTER TABLE datasets ADD COLUMN caption_options TEXT")
    row = c.execute("SELECT value FROM settings WHERE key='captioner'").fetchone()
    old = (json.loads(row[0]).get("prompt") or "").strip() if row else ""
    if old and old != DEFAULT_CAPTION_PROMPT:
        styles = {"default": "mine", "styles": [{"id": "mine", "name": "My caption prompt", "prompt": old},
                                                 *CAPTION_STYLES]}
        c.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('caption_styles', ?)", (json.dumps(styles),))


def _add_caption_style(c: sqlite3.Connection, style: dict) -> None:
    """Caption styles saved in Settings replace the defaults, so a new default style is added to them here
    (once: a style deleted later stays deleted)."""
    row = c.execute("SELECT value FROM settings WHERE key='caption_styles'").fetchone()
    if not row:
        return  # the defaults apply, and they have it
    styles = json.loads(row[0])
    if not any(st.get("id") == style["id"] for st in styles.get("styles", [])):
        styles["styles"].append(style)
        c.execute("UPDATE settings SET value=? WHERE key='caption_styles'", (json.dumps(styles),))


def schema_version(c: sqlite3.Connection) -> int:
    return c.execute("PRAGMA user_version").fetchone()[0]


def migrate(c: sqlite3.Connection, steps: list | None = None, backup_to: str | None = None) -> int:
    """Bring the database up to date, one transaction per step; returns the version reached.
    With ``backup_to``, an existing database is copied there before its first step runs."""
    steps = MIGRATIONS if steps is None else steps
    version = schema_version(c)
    if version > len(steps):
        raise RuntimeError(f"The database is from a newer Dainamo Trainer (schema {version}, this version knows "
                           f"{len(steps)}). Update the app, or point DAINAMO_DATA at another folder.")
    existing = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()
    if version < len(steps) and existing and backup_to:
        with sqlite3.connect(backup_to) as copy:
            c.backup(copy)
    for n in range(version + 1, len(steps) + 1):
        step = steps[n - 1]
        c.commit()
        c.isolation_level = None  # explicit BEGIN/COMMIT, so a step and its version bump land together
        try:
            c.execute("BEGIN")
            if callable(step):
                step(c)
            else:
                for statement in _statements(step):
                    c.execute(statement)
            c.execute(f"PRAGMA user_version = {n}")
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
        finally:
            c.isolation_level = ""
    return len(steps)


def _statements(script: str) -> list[str]:
    out, buf = [], ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            out.append(buf.strip())
            buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out


_db = None


def db() -> sqlite3.Connection:
    global _db
    if _db is None:
        c = _conn()
        migrate(c, backup_to=f"{DB_PATH}.v{schema_version(c)}.bak")
        _db = c
    return _db


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in ("data", "config", "params", "outputs", "report", "caption_options", "settings"):
        if k in d and isinstance(d[k], str):
            d[k] = json.loads(d[k])
    return d


def query(sql: str, args: tuple = ()) -> list[dict]:
    with _lock:
        return [row(r) for r in db().execute(sql, args).fetchall()]


def query_one(sql: str, args: tuple = ()) -> dict | None:
    with _lock:
        return row(db().execute(sql, args).fetchone())


def execute(sql: str, args: tuple = ()) -> None:
    with _lock:
        db().execute(sql, args)
        db().commit()


def get_settings() -> dict:
    out = json.loads(json.dumps(DEFAULT_SETTINGS))
    for r in query("SELECT key, value FROM settings"):
        val = json.loads(r["value"])
        if isinstance(out.get(r["key"]), dict) and isinstance(val, dict):
            out[r["key"]].update(val)
        else:
            out[r["key"]] = val
    return out


def put_setting(key: str, value) -> None:
    execute("INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)))


def now() -> float:
    return time.time()
