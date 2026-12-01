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


def _fits(model, name: str, adapter) -> bool:
    """Whether ``adapter`` goes on ``name``: a Linear of this model (or a family's host for one) of its size."""
    host = (getattr(model, "frozen_hosts", None) or {}).get(name)
    try:
        module = host if host is not None else model.get_submodule(name)
    except AttributeError:
        return False
    if host is None and not hasattr(module, "in_features"):
        return False
    shape = adapter.shape()
    if adapter.full is not None and shape is None:  # a change to a tensor that isn't a Linear's weight
        return False
    return shape is None or shape == (getattr(module, "out_features", None), getattr(module, "in_features", None))


class PreviewLoRA:
    def __init__(self, path: str, strength: float, steps: int, log=print):
        self.path, self.strength, self.steps, self.log = path, float(strength), int(steps), log
        self.layers: dict[int, list] = {}  # id(model) -> [(wrapper, adapter in system RAM)]
        self.active: list = []  # the wrappers it's on in now
        self.failed: str | None = None  # why it couldn't go on: samples render without it for the rest of the run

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
        it goes in (``wrappers``: the network's, which a rank-0 wrapper made here joins). All or none: a distilled
        LoRA like the Turbo with some of its layers left out would render at its few steps without what makes them
        enough, so every layer is checked (and a family host made ready) before anything is wrapped, and any that
        can't go on raises (ValueError, or RuntimeError from a host)."""
        adapters = read_adapter(self.path, model)
        misfits = [name for name, adapter in adapters if not _fits(model, name, adapter)]
        if not adapters or len(misfits) == len(adapters):
            raise ValueError(f"{os.path.basename(self.path)} matches no layers of this model")
        if misfits:
            raise ValueError(f"{len(misfits)} of the {len(adapters)} layers of {os.path.basename(self.path)} don't fit "
                             f"this model (such as {misfits[0]}): it's for another one")
        hosts = getattr(model, "frozen_hosts", None) or {}
        for name, _ in adapters:
            if name in hosts:
                hosts[name].prepare()  # (a pruned MiniMax H3's full time embedding: may need the internet)
        pairs = [(_wrap_existing(model, name, wrappers), adapter.to("cpu", torch.bfloat16, self.strength))
                 for name, adapter in adapters]
        self.log(f"Preview LoRA {self.describe()}: {len(pairs)} layers")
        self.layers[id(model)] = pairs
        return pairs

    def on(self, model, wrappers: dict, device) -> bool:
        """On ``model`` (the one samples render on) until ``off``: its layers copied to ``device``. False when it
        can't go on (``failed`` says why, logged once); samples then render without it, at the profile's steps."""
        self.off()
        if self.failed is not None:
            return False
        pairs = self.layers.get(id(model))
        if pairs is None:
            try:
                pairs = self.attach(model, wrappers)
            except Exception as e:  # (ValueError, a host's RuntimeError, a damaged file): it only speeds samples up
                self.failed = str(e)
                self.log(f"The preview LoRA can't be used ({e}), so samples render without it, in the profile's "
                         "steps, for the rest of this run")
                return False
        for wrapper, adapter in pairs:
            wrapper.previews.append(adapter.to(device, torch.bfloat16))
        self.active = [w for w, _ in pairs]
        return True

    def off(self):
        for wrapper in self.active:
            wrapper.previews.clear()
        self.active = []
