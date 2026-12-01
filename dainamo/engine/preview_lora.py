"""A frozen LoRA that training samples render with on top of the job's: MiniMax H3's Turbo LoRA, which makes a preview
in 6 steps instead of 20.

A family offers it with the profile fields ``preview_lora`` (the file), ``preview_lora_strength`` and
``preview_lora_steps`` (the sample steps while it's on). It's read once, kept in system RAM at its strength, and put on
the GPU only while samples render (``on`` / ``off``), in its layers' wrappers' ``previews`` (``lora.LoRALinear``, or a
family's host for a layer it applies adapters to itself). So it's never in a training step, a validation loss, the
concept bleed check or the saved LoRA, and training doesn't hold its VRAM.
"""

from __future__ import annotations

import os

import torch

from .lora import _wrap_existing, read_adapter

FIELD, STRENGTH_FIELD, STEPS_FIELD = "preview_lora", "preview_lora_strength", "preview_lora_steps"


def offered(driver_cls) -> bool:
    """Whether a family takes a preview LoRA (declares the ``preview_lora`` profile field)."""
    return any(f.key == FIELD for f in driver_cls.info.profile_fields)


def settings(driver_cls, profile: dict) -> tuple[str, float, int] | None:
    """(file, strength, sample steps) of a profile's preview LoRA, or None when it has none."""
    path = str(profile.get(FIELD) or "").strip() if offered(driver_cls) else ""
    if not path:
        return None
    strength = float(driver_cls.profile_value(profile, STRENGTH_FIELD, 1.0))
    steps = int(driver_cls.profile_value(profile, STEPS_FIELD, driver_cls.profile_value(profile, "sample_steps", 20)))
    return path, strength, steps


def _target(model, name: str, wrappers: dict, shape):
    """The wrapper (or family host) a frozen layer of ``shape`` goes in, or None: no such layer, or one of another
    size (checked before anything is wrapped)."""
    host = (getattr(model, "frozen_hosts", None) or {}).get(name)
    try:
        module = host if host is not None else model.get_submodule(name)
    except AttributeError:
        return None
    size = (getattr(module, "out_features", None), getattr(module, "in_features", None))
    if shape is not None and shape != size:
        return None
    return _wrap_existing(model, name, wrappers)


class PreviewLoRA:
    def __init__(self, path: str, strength: float, steps: int, log=print):
        self.path, self.strength, self.steps, self.log = path, float(strength), int(steps), log
        self.layers: dict[int, list] = {}  # id(model) -> [(wrapper, adapter in system RAM)]
        self.active: list = []  # the wrappers it's on in now

    @classmethod
    def from_profile(cls, driver, profile: dict, log=print) -> PreviewLoRA | None:
        found = settings(type(driver), profile)
        if found is None:
            return None
        from .hf_assets import resolve_path

        path, strength, steps = found
        try:
            return cls(resolve_path(path), strength, steps, log)
        except (FileNotFoundError, RuntimeError) as e:  # it only speeds up samples: they render without it
            log(f"The preview LoRA {path} can't be found ({e}), so samples render without it")
            return None

    def describe(self) -> str:
        return f"{os.path.basename(self.path)} at {self.strength:g}, in {self.steps} steps"

    def attach(self, model, wrappers: dict) -> list:
        """Its layers on ``model``: read from the file, at its strength, in system RAM (bf16), each with the wrapper
        it goes in (``wrappers``: the network's, which a rank-0 wrapper made here joins)."""
        pairs, skipped, failed = [], 0, None
        for name, adapter in read_adapter(self.path, model):
            try:
                wrapper = _target(model, name, wrappers, adapter.shape())
            except RuntimeError as e:  # a family host that couldn't get ready
                wrapper, failed = None, e
            if wrapper is None or (adapter.full is not None and adapter.full.dim() != 2):
                skipped += 1
                continue
            pairs.append((wrapper, adapter.to("cpu", torch.bfloat16, self.strength)))
        if not pairs:
            raise ValueError(f"The preview LoRA {self.path} matches no layers of this model")
        self.log(f"Preview LoRA {self.describe()}: {len(pairs)} layers"
                 + (f" ({skipped} of its layers don't fit this model and are left out)" if skipped else ""))
        if failed is not None:
            self.log(f"  {failed}")
        self.layers[id(model)] = pairs
        return pairs

    def on(self, model, wrappers: dict, device):
        """On ``model`` (the one samples render on) until ``off``: its layers copied to ``device``."""
        self.off()
        pairs = self.layers.get(id(model)) or self.attach(model, wrappers)
        for wrapper, adapter in pairs:
            wrapper.previews.append(adapter.to(device, torch.bfloat16))
        self.active = [w for w, _ in pairs]

    def off(self):
        for wrapper in self.active:
            wrapper.previews.clear()
        self.active = []
