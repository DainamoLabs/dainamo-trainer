"""comfy-kitchen's INT8 attention, for renders of a checkpoint that asks for it.

ComfyUI checkpoints can carry per-layer runtime hints, ``<layer>.comfy_attention.config`` (a uint8 JSON blob such as
``[{"attention": "comfy_kitchen_int8"}]``); ``comfy_io.load_state_dict`` collects them in ``LoadedWeights.hints``.
A layer whose hint asks for ``comfy_kitchen_int8`` was made to be rendered with comfy-kitchen's INT8 attention
(``comfy_kitchen.int8_attention``, Apache-2.0, NVIDIA): Q and K are block-Hadamard rotated, then Q / K / V go to
int8 and softmax probabilities to uint8, with the softmax maths in fp32. ComfyUI renders such a checkpoint with it,
so a preview made the same way looks like the user's ComfyUI render of the same model.

``attend`` runs it only when all of these hold, and returns None otherwise (the caller runs its own attention):
  * inside ``rendering()``, which the trainer's samples and the Sandbox's renders enter; validation and training
    never do;
  * no gradient is being taken;
  * no mask excludes a token (an all-True mask counts as none);
  * comfy-kitchen is installed (an optional dependency) and has a kernel for the GPU (compute 7.5 or newer), and
    hasn't failed during this run.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.metadata

import torch

HINT = "comfy_kitchen_int8"  # the ``attention`` value of a comfy_attention hint that asks for this kernel

_rendering = contextvars.ContextVar("int8_attention_rendering", default=False)
_state: dict = {"loaded": False, "module": None, "error": "", "failed": False, "devices": {}}


@contextlib.contextmanager
def rendering():
    """Layers that ask for INT8 attention use it inside this block (a sample or a render)."""
    token = _rendering.set(True)
    try:
        yield
    finally:
        _rendering.reset(token)


def _kitchen():
    if not _state["loaded"]:
        _state["loaded"] = True
        try:
            import comfy_kitchen

            _state["module"] = comfy_kitchen
        except Exception as e:  # not installed, or its extension won't load here
            _state["error"] = "comfy-kitchen isn't installed" if isinstance(e, ModuleNotFoundError) else \
                f"comfy-kitchen didn't load ({type(e).__name__}: {e})"
    return _state["module"]


def unavailable_reason(device: torch.device | str | None = None) -> str:
    """Why the kernel can't run on ``device`` (a CUDA device; None = the current one), or "" when it can."""
    ck = _kitchen()
    if ck is None:
        return _state["error"]
    if _state["failed"]:
        return "comfy-kitchen's INT8 attention failed earlier in this run"
    device = torch.device(device) if device is not None else None
    if (device is not None and device.type != "cuda") or not torch.cuda.is_available():
        return "INT8 attention needs a CUDA GPU"
    key = str(device)
    if key not in _state["devices"]:
        try:
            ok = bool(ck.int8_attention_is_available(device))
            why = "" if ok else "comfy-kitchen has no INT8 attention kernel for this GPU (it needs compute 7.5+)"
        except Exception as e:
            why = f"comfy-kitchen couldn't check the GPU ({type(e).__name__}: {e})"
        _state["devices"][key] = why
    return _state["devices"][key]


def notice(layers: int, device) -> str:
    """The load log's line for a checkpoint with ``layers`` attention layers asking for INT8 attention."""
    why = unavailable_reason(device)
    what = f"{layers} attention layer{'s' if layers != 1 else ''}"
    if why:
        return f"  {what} ask{'s' if layers == 1 else ''} for comfy-kitchen's INT8 attention, but {why}: samples " \
               "use PyTorch's attention"
    try:
        name = f"comfy-kitchen {importlib.metadata.version('comfy-kitchen')}"
    except Exception:
        name = "comfy-kitchen"
    return f"  {what} use{'s' if layers == 1 else ''} {name}'s INT8 attention for samples, as the checkpoint " \
           "asks (training uses PyTorch's)"


def active() -> bool:
    """Whether a layer that asks for INT8 attention would use it now (before its inputs are checked)."""
    return _rendering.get() and not torch.is_grad_enabled() and not _state["failed"]


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
           mask: torch.Tensor | None = None) -> torch.Tensor | None:
    """Attention of [B, H, S, D] q / k / v through comfy-kitchen's INT8 kernel ([B, H, S, D] out), or None when it
    doesn't apply here (see the module docstring) and the caller should run its own. ``mask`` is SDPA's
    (bool, True = attend)."""
    if not active():
        return None
    if mask is not None and (mask.dtype != torch.bool or not bool(mask.all())):
        return None
    if unavailable_reason(q.device):
        return None
    try:
        # the kernel launches on the current device, whatever q's is
        with torch.cuda.device(q.device) if q.is_cuda else contextlib.nullcontext():
            return _state["module"].int8_attention(q, k, v)
    except Exception as e:
        _state["failed"] = True
        print(f"comfy-kitchen's INT8 attention failed ({type(e).__name__}: {e}); PyTorch's attention for the rest "
              "of this run", flush=True)
        return None
