"""Ideogram 4's JSON captions: the format it was trained on, checked, put in the trained key order, and written the
way the reference writes them.

The schema and its rules follow Ideogram's reference code (``src/ideogram4/caption_verifier.py`` and
``docs/prompting.md``, Apache License 2.0):

  {"high_level_description": "...",
   "style_description": {"aesthetics", "lighting", "photo" | "art_style", "medium", "color_palette"?},
   "compositional_deconstruction": {"background": "...", "elements": [
       {"type": "obj", "bbox"?: [y_min, x_min, y_max, x_max], "desc": "...", "color_palette"?: [...]},
       {"type": "text", "bbox"?: [...], "text": "...", "desc": "...", "color_palette"?: [...]}]}}

``high_level_description`` and ``style_description`` are optional, ``compositional_deconstruction`` (with both of its
keys) is required. A style has exactly one of ``photo`` (a photograph) and ``art_style`` (anything else); ``photo``
comes before ``medium``, ``art_style`` after it. Boxes are integers 0-1000 on each axis, origin top left, y first.
Colors are uppercase #RRGGBB, at most 16 for the image and 5 an element. The reference serializes with
``separators=(",", ":")`` and ``ensure_ascii=False``; key order matters to the model.

Auto-Caption asks for boxes as ``"bbox_2d": [x_min, y_min, x_max, y_max]`` (x first, the way vision-language models
ground objects, Qwen3-VL's own format) and ``to_caption`` turns them into Ideogram's y-first ``bbox``.
"""

from __future__ import annotations

import json
import re

TOP_KEYS = ("high_level_description", "style_description", "compositional_deconstruction")
STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
SCENE_KEYS = ("background", "elements")
ELEMENT_KEYS = {"obj": ("type", "bbox", "desc", "color_palette"),
                "text": ("type", "bbox", "text", "desc", "color_palette")}
PALETTE_MAX, ELEMENT_PALETTE_MAX = 16, 5
BOX_MAX = 1000
HEX = re.compile(r"^#[0-9A-F]{6}$")
# escapes of non-ASCII characters, which the reference warns about when the text has no literal ones
NON_ASCII_ESCAPE = re.compile(r"\\u(?:00[89a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F]{2}|[1-9a-fA-F][0-9a-fA-F]{3})")


def dumps(caption: dict) -> str:
    """A caption as the reference writes it: compact, non-ASCII characters as they are."""
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def parse(text: str) -> dict | None:
    """The caption in ``text`` when it's a JSON object (a caption, or meant as one), else None (plain text)."""
    text = (text or "").strip()
    if not text.startswith("{"):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def is_caption(text: str) -> bool:
    """Whether ``text`` is a JSON caption (an object with a ``compositional_deconstruction``)."""
    c = parse(text)
    return c is not None and "compositional_deconstruction" in c


# --- checking (the reference's CaptionVerifier) -----------------------------------------------------------------------
def problems(text: str) -> list[str]:
    """What's wrong with a caption as the model was trained on them (the reference verifier's warnings, worded for
    the UI); [] when it's well-formed."""
    out = []
    if NON_ASCII_ESCAPE.search(text) and not any(ord(ch) > 0x7F for ch in text):
        out.append("non-ASCII characters are written as \\u escapes: write them as they are")
    try:
        c = json.loads(text)
    except ValueError as e:
        return out + [f"not valid JSON: {e}"]
    if not isinstance(c, dict):
        return out + ["not a JSON object"]
    out += _unknown(c, TOP_KEYS, "the caption")
    if "high_level_description" in c and not isinstance(c["high_level_description"], str):
        out.append("high_level_description must be text")
    if "style_description" in c:
        out += _style_problems(c["style_description"])
    if "compositional_deconstruction" not in c:
        out.append("compositional_deconstruction is missing")
    else:
        out += _scene_problems(c["compositional_deconstruction"])
    return out


def _unknown(obj: dict, known, where: str) -> list[str]:
    extra = [k for k in obj if k not in known]
    return [f"{where} has keys the model doesn't know: {', '.join(extra)}"] if extra else []


def _order(obj: dict, order: tuple[str, ...], where: str, optional=("bbox", "color_palette")) -> list[str]:
    want = tuple(k for k in order if k not in optional or k in obj)
    have = tuple(k for k in obj if k in order)
    return [] if have == want else [f"{where}: keys in the order {', '.join(have)}; the model was trained on "
                                    f"{', '.join(want)}"]


def _palette_problems(palette, most: int, where: str) -> list[str]:
    if not isinstance(palette, list):
        return [f"{where} must be a list"]
    if len(palette) > most:
        return [f"{where} has {len(palette)} colors; at most {most}"]
    return [f"{where}: {c!r} isn't an uppercase #RRGGBB color" for c in palette
            if not (isinstance(c, str) and HEX.match(c))]


def _style_problems(sd) -> list[str]:
    if not isinstance(sd, dict):
        return ["style_description must be an object"]
    out = _unknown(sd, set(STYLE_PHOTO) | set(STYLE_ART), "style_description")
    if ("photo" in sd) == ("art_style" in sd):
        return out + ["style_description needs exactly one of photo (a photograph) and art_style (anything else)"]
    out += _order(sd, STYLE_PHOTO if "photo" in sd else STYLE_ART, "style_description", optional=("color_palette",))
    if "color_palette" in sd:
        out += _palette_problems(sd["color_palette"], PALETTE_MAX, "style_description.color_palette")
    return out


def _scene_problems(cd) -> list[str]:
    if not isinstance(cd, dict):
        return ["compositional_deconstruction must be an object"]
    if not isinstance(cd.get("background"), str):
        return ["compositional_deconstruction.background is missing or isn't text"]
    if "elements" not in cd:
        return ["compositional_deconstruction.elements is missing"]
    out = _order(cd, SCENE_KEYS, "compositional_deconstruction", optional=())
    if not isinstance(cd["elements"], list):
        return out + ["compositional_deconstruction.elements must be a list"]
    for i, el in enumerate(cd["elements"]):
        where = f"elements[{i}]"
        if not isinstance(el, dict):
            out.append(f"{where} must be an object")
            continue
        out += _unknown(el, {"type", "bbox", "text", "desc", "color_palette"}, where)
        if el.get("type") not in ELEMENT_KEYS:
            out.append(f"{where}.type must be \"obj\" or \"text\"")
            continue
        out += _order(el, ELEMENT_KEYS[el["type"]], where)
        if "bbox" in el:
            out += _box_problems(el["bbox"], where)
        if "color_palette" in el:
            out += _palette_problems(el["color_palette"], ELEMENT_PALETTE_MAX, f"{where}.color_palette")
    return out


def _box_problems(box, where: str) -> list[str]:
    if not isinstance(box, list) or len(box) != 4:
        return [f"{where}.bbox must be [y_min, x_min, y_max, x_max]"]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in box):
        return [f"{where}.bbox: whole numbers only"]
    out = [f"{where}.bbox: values are 0-{BOX_MAX}, not {box}"] if not all(0 <= v <= BOX_MAX for v in box) else []
    if box[0] > box[2]:
        out.append(f"{where}.bbox: y_min ({box[0]}) is below y_max ({box[2]})")
    if box[1] > box[3]:
        out.append(f"{where}.bbox: x_min ({box[1]}) is right of x_max ({box[3]})")
    return out


# --- tidying ---------------------------------------------------------------------------------------------------------
def _text(v) -> str:
    return " ".join(str(v).split()) if v is not None else ""


def _palette(v, most: int) -> list[str] | None:
    if not isinstance(v, list):
        return None
    out = []
    for c in v:
        c = str(c).strip().upper()
        if re.fullmatch(r"#[0-9A-F]{3}", c):  # #ABC -> #AABBCC
            c = "#" + "".join(ch * 2 for ch in c[1:])
        if HEX.match(c) and c not in out:
            out.append(c)
    return out[:most] or None


def _box(v) -> list[int] | None:
    """A y-first box, rounded, clamped to 0-1000 and with its corners in order; None when it isn't one."""
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    try:
        y0, x0, y1, x1 = (min(BOX_MAX, max(0, round(float(n)))) for n in v)
    except (TypeError, ValueError):
        return None
    y0, y1 = sorted((y0, y1))
    x0, x1 = sorted((x0, x1))
    return [y0, x0, y1, x1] if y1 > y0 and x1 > x0 else None


def tidy(c: dict) -> dict:
    """A caption in the trained form: known keys only, in the trained order; text on one line (an element's ``text``
    keeps its line breaks); colors uppercase #RRGGBB within the limits; boxes whole numbers in range with their corners
    in order (a box with no area is dropped); a style with both photo and art_style keeps the one its medium says.
    Empty optional parts are left out. The meaning is left alone: nothing is added."""
    out: dict = {}
    if _text(c.get("high_level_description")):
        out["high_level_description"] = _text(c["high_level_description"])
    sd = c.get("style_description")
    if isinstance(sd, dict):
        photo = "photo" in sd
        if photo and "art_style" in sd:  # the model takes one: the medium says which
            photo = "photo" in _text(sd.get("medium")).lower()
        style = {k: _text(sd[k]) for k in (STYLE_PHOTO if photo else STYLE_ART)[:-1] if k in sd}
        if (p := _palette(sd.get("color_palette"), PALETTE_MAX)) is not None:
            style["color_palette"] = p
        if any(style.values()):
            out["style_description"] = style
    cd = c.get("compositional_deconstruction") if isinstance(c.get("compositional_deconstruction"), dict) else {}
    elements = []
    for el in cd.get("elements") or []:
        if not isinstance(el, dict):
            continue
        kind = "text" if el.get("type") == "text" else "obj"
        item: dict = {"type": kind}
        if (box := _box(el.get("bbox"))) is not None:
            item["bbox"] = box
        if kind == "text":
            item["text"] = str(el.get("text") or "").strip()
        item["desc"] = _text(el.get("desc"))
        if (p := _palette(el.get("color_palette"), ELEMENT_PALETTE_MAX)) is not None:
            item["color_palette"] = p
        if item["desc"] or item.get("text"):
            elements.append(item)
    out["compositional_deconstruction"] = {"background": _text(cd.get("background")), "elements": elements}
    return out


# --- from a captioner's reply ----------------------------------------------------------------------------------------
def _json_in(reply: str):
    """The first JSON object in an LLM's reply (Markdown fences and text around it allowed)."""
    text = reply.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("the reply has no JSON object")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value


def to_caption(reply: str) -> str:
    """An Auto-Caption reply -> the caption to save: its x-first ``bbox_2d`` boxes turned to y-first ``bbox``, then
    ``tidy`` and ``dumps``. Raises ValueError when the reply isn't a caption."""
    try:
        c = _json_in(reply)
    except ValueError as e:
        raise ValueError(f"the reply isn't a JSON caption ({e})") from None
    if not isinstance(c, dict) or not isinstance(c.get("compositional_deconstruction"), dict):
        raise ValueError("the reply isn't a JSON caption (no compositional_deconstruction)")
    for el in c["compositional_deconstruction"].get("elements") or []:
        if isinstance(el, dict) and "bbox_2d" in el:
            b = el.pop("bbox_2d")
            if isinstance(b, (list, tuple)) and len(b) == 4:
                el["bbox"] = [b[1], b[0], b[3], b[2]]
    return dumps(tidy(c))


def with_trigger(text: str, trigger: str) -> str | None:
    """A JSON caption with ``trigger`` leading its high-level description (added when there's none), or None when
    ``text`` isn't one. Left as it is when the trigger is already in it."""
    c = parse(text)
    if c is None or "compositional_deconstruction" not in c:
        return None
    if trigger.lower() in text.lower():
        return text
    hld = _text(c.get("high_level_description"))
    c["high_level_description"] = f"{trigger}, {hld}" if hld else trigger
    return dumps({"high_level_description": c.pop("high_level_description"), **c})
