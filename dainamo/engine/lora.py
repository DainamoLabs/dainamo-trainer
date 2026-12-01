"""LoRA and LoKr networks for Dainamo.

Wraps target Linear layers (plain or ``QuantLinear``) in ``LoRALinear`` (``LoKrLinear`` for a LoKr).
Each wrapper holds the trainable adapter and, optionally, frozen "assistant" adapters (e.g. a turbo
training adapter) that are active while training and switched off when sampling or saving.

Two kinds of trainable adapter:
  * LoRA: the weight change is ``B @ A * alpha / rank``. Saved files use the PEFT-style key layout
    ComfyUI's LoRA loader understands: ``<prefix>.<module>.lora_A.weight`` / ``lora_B.weight`` /
    ``alpha``.
  * LoKr (LyCORIS's Kronecker-product adapter): the weight change is ``kron(w1, w2)``, the layer's
    output and input sizes each split in two (``factorize``); ``w1`` is the small matrix and ``w2``
    the large one, both trained in full. Saved as ``<prefix>.<module>.lokr_w1`` / ``lokr_w2``, the
    LyCORIS key layout ComfyUI loads. The product is never built at full size: the forward pass
    applies ``w2`` and ``w1`` to the input in turn (``kron_delta``).

Frozen adapters (the Sandbox's LoRAs, a training adapter) can also hold whole changes, as ComfyUI's loader
takes them and a LoRA extracted from a finetune has them (``engine.extract``): ``<module>.diff`` (a weight's, or
any tensor's) and ``<module>.diff_b`` (a bias's). On a Linear they apply in its wrapper; on anything else (a
norm's scale) the Sandbox adds them to the tensor in place (``AdapterStack``).

A saved file leaves out the layers whose adapter, as saved, changes nothing (its B, or a LoKr's w2, still all zero):
layers that never ran in training, such as FLUX.3 Klein's reference-image blocks in a text-to-image job. Loaders apply
only the layers a file has, so it's the same LoRA, smaller; ``LoRANetwork.load`` takes a layer left out as zero.
"""

from __future__ import annotations

import fnmatch
import math
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from ..fsutil import replace

KINDS = ("lora", "lokr")


def factorize(dim: int, factor: int = -1) -> tuple[int, int]:
    """``dim`` as (m, dim // m), m the largest divisor of ``dim`` no bigger than ``factor`` or its
    square root (-1: the square root alone, the most even split). This is LyCORIS's split for
    factors up to the square root."""
    limit = math.isqrt(dim) if factor <= 0 else min(factor, math.isqrt(dim))
    m = max(d for d in range(1, limit + 1) if dim % d == 0)
    return m, dim // m


def kron_delta(x: torch.Tensor, w1: torch.Tensor, w2) -> torch.Tensor:
    """``x @ kron(w1, w2).T`` without building the product: ``x``'s features, as blocks (one per w1
    input) of w2's inputs, go through ``w2`` within each block and ``w1`` across the blocks, in
    whichever order keeps the intermediate smaller. ``w2`` may be a low-rank pair (w2_a, w2_b), as
    LyCORIS files can hold."""
    low_rank = isinstance(w2, tuple)
    out_n, in_n = (w2[0].shape[0], w2[1].shape[1]) if low_rank else w2.shape
    out_m, in_m = w1.shape

    def by_w2(h):
        return h @ w2[1].t() @ w2[0].t() if low_rank else h @ w2.t()

    xs = x.unflatten(-1, (in_m, in_n))
    if in_m * out_n <= out_m * in_n:
        y = torch.einsum("pi,...iq->...pq", w1, by_w2(xs))
    else:
        y = by_w2((xs.transpose(-1, -2) @ w1.t()).transpose(-1, -2))
    return y.flatten(-2)  # (..., w1 outputs, w2 outputs) -> the layer's outputs


class Frozen:
    """A frozen adapter's weights on one layer, applied at ``scale``: a LoRA (``down``, ``up``), a LoKr
    (``w1``, and ``w2`` full or as a low-rank pair), or a whole change to the weight (``full``) or the bias
    (``bias``)."""

    def __init__(self, scale: float, down=None, up=None, w1=None, w2=None, full=None, bias=None):
        self.scale, self.down, self.up, self.w1, self.w2 = scale, down, up, w1, w2
        self.full, self.bias = full, bias

    def to(self, device, dtype, strength: float = 1.0) -> Frozen:
        """A copy on ``device`` in ``dtype``, its scale times ``strength``."""
        def mv(t):
            if t is None:
                return None
            return tuple(mv(x) for x in t) if isinstance(t, tuple) else t.to(device, dtype)
        return Frozen(self.scale * strength, mv(self.down), mv(self.up), mv(self.w1), mv(self.w2), mv(self.full),
                      mv(self.bias))

    def shape(self) -> tuple[int, ...] | None:
        """(out, in) of the Linear it's for (None: a bias, or a change to a tensor that isn't a Linear's)."""
        if self.bias is not None:
            return None
        if self.full is not None:
            return tuple(self.full.shape) if self.full.dim() == 2 else None
        if self.w1 is None:
            return (self.up.shape[0], self.down.shape[1]) if self.up.dim() == 2 and self.down.dim() == 2 else None
        n = (self.w2[0].shape[0], self.w2[1].shape[1]) if isinstance(self.w2, tuple) else tuple(self.w2.shape)
        return (self.w1.shape[0] * n[0], self.w1.shape[1] * n[1])

    def dense(self) -> torch.Tensor:
        """The change to the tensor it applies to, at full size and scaled, in fp32."""
        if self.bias is not None or self.full is not None:
            t = self.bias if self.bias is not None else self.full
            return t.float() * self.scale
        if self.w1 is None:
            return self.up.float() @ self.down.float() * self.scale
        w2 = self.w2[0].float() @ self.w2[1].float() if isinstance(self.w2, tuple) else self.w2.float()
        return torch.kron(self.w1.float(), w2) * self.scale

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.bias is not None:
            return self.bias * self.scale
        if self.full is not None:
            return x.to(self.full.dtype) @ self.full.t() * self.scale
        if self.w1 is None:
            x = x.to(self.down.dtype)
            return x @ self.down.t() @ self.up.t() * self.scale
        return kron_delta(x.to(self.w1.dtype), self.w1, self.w2) * self.scale


class LoRALinear(nn.Module):
    """A Linear with a trainable LoRA (rank 0: none, the wrapper only carries frozen adapters)."""

    kind = "lora"

    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        in_f, out_f = base.in_features, base.out_features
        self.in_features, self.out_features = in_f, out_f
        self.rank = rank
        self.alpha = alpha
        self.lora_A = nn.Linear(in_f, rank, bias=False) if rank > 0 else None
        self.lora_B = nn.Linear(rank, out_f, bias=False) if rank > 0 else None
        if rank > 0:
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.multiplier = 1.0
        self.enabled = True
        self.assistants: list[Frozen] = []
        self.assistants_enabled = True
        self.previews: list[Frozen] = []  # a preview LoRA's (``engine.preview_lora``), only while samples render

    @property
    def scale(self) -> float:
        return self.alpha / self.rank if self.rank else 0.0

    @property
    def trains(self) -> bool:
        return self.lora_A is not None

    def trainable(self) -> list[nn.Parameter]:
        return [self.lora_A.weight, self.lora_B.weight] if self.trains else []

    def delta(self, x: torch.Tensor, strength: float) -> torch.Tensor:
        """The trainable adapter's change to the layer's output at ``strength``."""
        return self.lora_B(self.lora_A(x)) * (self.scale * strength)

    def adapter_to(self, device, dtype):
        self.lora_A.to(device, dtype)
        self.lora_B.to(device, dtype)

    def adapter_state(self, dtype) -> dict[str, torch.Tensor]:
        """The trainable adapter's tensors as saved, by key suffix."""
        return {"lora_A.weight": _saved(self.lora_A.weight, dtype), "lora_B.weight": _saved(self.lora_B.weight, dtype),
                "alpha": torch.tensor(float(self.alpha))}

    adapter_keys = ("lora_A.weight", "lora_B.weight")  # the suffixes a saved layer has (``alpha`` aside)

    @staticmethod
    def changes_nothing(state: dict[str, torch.Tensor]) -> bool:
        """Whether a saved adapter (``adapter_state``) is zero: B or A all zero (a NaN counts as a change)."""
        return not (state["lora_B.weight"].any() and state["lora_A.weight"].any())

    def load_adapter(self, sd: dict[str, torch.Tensor], key: str):
        self.lora_A.weight.data.copy_(sd[f"{key}.lora_A.weight"])
        self.lora_B.weight.data.copy_(sd[f"{key}.lora_B.weight"])

    def zero_adapter(self):
        """No change, as the adapter starts: B at zero (A is kept, so training could go on from here)."""
        self.lora_B.weight.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.assistants_enabled:
            for adapter in self.assistants:
                out = out + adapter(x).to(out.dtype)
        for adapter in self.previews:
            out = out + adapter(x).to(out.dtype)
        if self.trains and self.enabled and self.multiplier != 0:
            h = self.dropout(x.to(self.trainable()[0].dtype))
            out = out + self.delta(h, self.multiplier).to(out.dtype)
        return out


class LoKrLinear(LoRALinear):
    """A Linear with a trainable LoKr, split by ``factor`` (``factorize``). ``w1`` starts random and
    ``w2`` at zero, as LyCORIS starts them, so the layer starts as it was. Both are full matrices, so
    there's no rank or alpha: loaders apply the product at scale 1."""

    kind = "lokr"

    def __init__(self, base: nn.Module, factor: int = -1, dropout: float = 0.0):
        super().__init__(base, 0, 0.0, dropout)
        self.factor = factor
        out_m, out_n = factorize(self.out_features, factor)
        in_m, in_n = factorize(self.in_features, factor)
        self.lokr_w1 = nn.Parameter(torch.empty(out_m, in_m))
        self.lokr_w2 = nn.Parameter(torch.zeros(out_n, in_n))
        nn.init.kaiming_uniform_(self.lokr_w1, a=math.sqrt(5))

    @property
    def trains(self) -> bool:
        return True

    def trainable(self) -> list[nn.Parameter]:
        return [self.lokr_w1, self.lokr_w2]

    def delta(self, x: torch.Tensor, strength: float) -> torch.Tensor:
        return kron_delta(x, self.lokr_w1, self.lokr_w2) * strength

    def adapter_to(self, device, dtype):
        for p in self.trainable():
            p.data = p.data.to(device, dtype)

    def adapter_state(self, dtype) -> dict[str, torch.Tensor]:
        return {"lokr_w1": _saved(self.lokr_w1, dtype), "lokr_w2": _saved(self.lokr_w2, dtype)}

    adapter_keys = ("lokr_w1", "lokr_w2")

    @staticmethod
    def changes_nothing(state: dict[str, torch.Tensor]) -> bool:
        return not (state["lokr_w2"].any() and state["lokr_w1"].any())

    def load_adapter(self, sd: dict[str, torch.Tensor], key: str):
        self.lokr_w1.data.copy_(sd[f"{key}.lokr_w1"])
        self.lokr_w2.data.copy_(sd[f"{key}.lokr_w2"])

    def zero_adapter(self):
        self.lokr_w2.data.zero_()


def _saved(t: torch.Tensor, dtype) -> torch.Tensor:
    return t.detach().to("cpu", dtype).contiguous()


class LoRANetwork:
    """The trainable adapters on a model's target layers: LoRAs (``kind="lora"``), or LoKrs split by
    ``factor`` (``kind="lokr"``; ``rank`` and ``alpha`` don't apply to them)."""

    def __init__(self, model: nn.Module, target_patterns: list[str], rank: int, alpha: float,
                 dropout: float = 0.0, save_prefix: str = "diffusion_model.", kind: str = "lora", factor: int = -1):
        if kind not in KINDS:
            raise ValueError(f"Unknown network type {kind!r}")
        self.model = model
        self.save_prefix = save_prefix
        self.kind, self.factor = kind, factor
        self.modules: dict[str, LoRALinear] = {}
        targets = []
        for name, module in model.named_modules():
            if not hasattr(module, "in_features") or isinstance(module, LoRALinear):
                continue
            if any(fnmatch.fnmatchcase(name, p) for p in target_patterns):
                targets.append((name, module))
        if not targets:
            raise ValueError(f"No layers matched LoRA targets {target_patterns}")
        self.wrappers: dict[str, LoRALinear] = {}  # every wrapped layer, incl. assistant-only
        for name, _ in targets:
            self.modules[name] = self._wrap(name, rank, alpha, dropout)

    def _wrap(self, name: str, rank: int, alpha: float, dropout: float = 0.0) -> LoRALinear:
        parent_name, _, attr = name.rpartition(".")
        parent = self.model.get_submodule(parent_name) if parent_name else self.model
        base = getattr(parent, attr)
        if self.kind == "lokr":
            wrapper = LoKrLinear(base, self.factor, dropout)
        else:
            wrapper = LoRALinear(base, rank, alpha, dropout)
        setattr(parent, attr, wrapper)
        self.wrappers[name] = wrapper
        return wrapper

    def to(self, device, dtype=torch.float32):
        for m in self.modules.values():
            m.adapter_to(device, dtype)
        return self

    def parameters(self):
        for m in self.modules.values():
            yield from m.trainable()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_multiplier(self, multiplier: float):
        """LoRA strength (1.0 = as trained, 0.0 = base model)."""
        for m in self.modules.values():
            m.multiplier = float(multiplier)

    def set_enabled(self, enabled: bool):
        for m in self.modules.values():
            m.enabled = enabled

    def set_assistants_enabled(self, enabled: bool):
        for m in self.wrappers.values():
            m.assistants_enabled = enabled

    def state_dict(self, dtype=torch.bfloat16, changed_only: bool = False) -> dict[str, torch.Tensor]:
        """Every layer's adapter, by saved key; ``changed_only``: without the layers whose adapter, in ``dtype``, is
        zero (all of them when every one is: a file with no layers wouldn't load as a LoRA)."""
        sd, unchanged = {}, {}
        for name, m in self.modules.items():
            k = f"{self.save_prefix}{name}"
            state = m.adapter_state(dtype)
            out = unchanged if changed_only and m.changes_nothing(state) else sd
            out.update({f"{k}.{suffix}": t for suffix, t in state.items()})
        return sd or unchanged

    def save(self, path: str, metadata: dict[str, str] | None = None, dtype=torch.bfloat16):
        """The layers whose adapter changes something (``state_dict(changed_only=True)``). Written beside ``path``,
        then put in its place: a full disk never leaves half a file under its name, and the file it replaces is let
        go of rather than written over (its hardlink in the output folder keeps it)."""
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            save_file(self.state_dict(dtype, changed_only=True), tmp, metadata=metadata or {})
            replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    @torch.no_grad()
    def copy_from(self, other: "LoRANetwork"):
        """``other``'s adapter weights, layer by layer: a network on another copy of the same model (a preview model's),
        with the same targets, rank and kind. Raises ValueError when the layers don't line up."""
        if list(self.modules) != list(other.modules) or self.kind != other.kind:
            raise ValueError(f"{len(other.modules)} {other.kind} layers to copy onto {len(self.modules)} "
                             f"{self.kind} layers that don't match them")
        for a, b in zip(self.parameters(), other.parameters()):
            if a.shape != b.shape:
                raise ValueError(f"an adapter of shape {tuple(b.shape)} onto one of {tuple(a.shape)}")
            a.copy_(b)

    def load(self, path: str):
        self.load_state_dict(load_file(path))

    def load_state_dict(self, sd: dict[str, torch.Tensor]):
        """Copy the adapters' weights in (from a saved file or ``state_dict()``), keeping dtype/device. A layer the
        file leaves out is one whose adapter was zero (``save``): it's set to zero, not left as it was. A file with
        none of this network's layers, or part of one, raises."""
        missing = []
        for name, m in self.modules.items():
            key = f"{self.save_prefix}{name}"
            if any(f"{key}.{suffix}" in sd for suffix in m.adapter_keys):
                m.load_adapter(sd, key)
            else:
                missing.append(m)
        if len(missing) == len(self.modules):
            raise ValueError(f"The LoRA has none of this network's {len(self.modules)} layers")
        for m in missing:
            m.zero_adapter()

    def attach_assistant(self, path: str, device, dtype=torch.bfloat16, multiplier: float = 1.0) -> int:
        """Attach a frozen LoRA or LoKr (e.g. a turbo training adapter). Returns number of layers matched.

        Layers the adapter touches that aren't LoRA targets get a rank-0 wrapper
        so the adapter still applies there.
        """
        matched = 0
        for name, adapter in read_adapter(path, self.model):
            wrapper = self.wrappers.get(name) or _wrap_existing(self.model, name, self.wrappers)
            if wrapper is None or (adapter.full is not None and adapter.full.dim() != 2):
                continue  # not a Linear's (a norm's scale): training adapters apply only to Linears
            wrapper.assistants.append(adapter.to(device, dtype, multiplier))
            matched += 1
        if matched == 0:
            raise ValueError(f"Training adapter {path} matched no layers of this model")
        return matched


LORA_PREFIXES = ("diffusion_model.", "transformer.")
# kohya-style files name layers lora_unet_<path_with_underscores>; LyCORIS's own trainers use lycoris_
KOHYA_PREFIXES = ("lora_unet_", "lycoris_")


def adapter_layers(sd: dict[str, torch.Tensor]) -> list[tuple[str, Frozen]]:
    """(module name, frozen adapter) for every LoRA (``lora_A``/``lora_B``), LoKr (``lokr_w1``/``lokr_w2``,
    either may be a low-rank ``_a``/``_b`` pair) and whole change (``diff``, ``diff_b``) in a PEFT/ComfyUI-style
    state dict; a layer may have several. As loaders do, alpha scales by the rank: a LoRA's, or a LoKr's
    low-rank pair's (a LoKr of full matrices: 1)."""
    if any(k.endswith(".dora_scale") for k in sd):
        raise ValueError("DoRA adapters aren't supported")
    out = []
    for key in sd:
        base, _, suffix = key.rpartition(".")
        if suffix == "diff_b":
            out.append((base, Frozen(1.0, bias=sd[key])))
        elif suffix == "diff":
            out.append((base, Frozen(1.0, full=sd[key])))
        elif key.endswith(".lora_A.weight"):
            base = key[: -len(".lora_A.weight")]
            a, b = sd[key], sd[f"{base}.lora_B.weight"]
            alpha = sd.get(f"{base}.alpha")
            out.append((base, Frozen((float(alpha) / a.shape[0]) if alpha is not None else 1.0, down=a, up=b)))
        elif suffix in ("lokr_w1", "lokr_w1_a"):
            if suffix == "lokr_w1_a" and f"{base}.lokr_w1" in sd:
                continue
            if f"{base}.lokr_t2" in sd:
                raise ValueError("LoKr adapters for convolutions (lokr_t2) aren't supported")
            w1 = sd.get(f"{base}.lokr_w1")
            if w1 is None:
                w1 = sd[f"{base}.lokr_w1_a"].float() @ sd[f"{base}.lokr_w1_b"].float()
            w2 = sd.get(f"{base}.lokr_w2")
            if w2 is None:
                w2 = (sd[f"{base}.lokr_w2_a"], sd[f"{base}.lokr_w2_b"])
            rank = (w2[1].shape[0] if isinstance(w2, tuple)
                    else sd[f"{base}.lokr_w1_b"].shape[0] if f"{base}.lokr_w1_b" in sd else None)
            alpha = sd.get(f"{base}.alpha")
            out.append((base, Frozen(float(alpha) / rank if alpha is not None and rank else 1.0, w1=w1, w2=w2)))
    return [(next((n[len(p):] for p in LORA_PREFIXES if n.startswith(p)), n), f) for n, f in out]


def linear_names(model: nn.Module) -> dict[str, str]:
    """{module name with its dots as underscores: module name} for a model's Linears (``from_kohya``)."""
    return {n.replace(".", "_"): n for n, m in model.named_modules() if hasattr(m, "in_features")}


def from_kohya(sd: dict, names: dict[str, str]) -> dict:
    """kohya-style ``lora_unet_<path_with_underscores>.lora_down/lora_up`` (or ``.lokr_w1`` ...) -> PEFT keys,
    resolving the underscored path with ``names`` (``linear_names``); keys it can't resolve are left out. The
    values (tensors, or anything else) are kept as they are."""
    out = {}
    for key, v in sd.items():
        stem, _, rest = key.partition(".")
        prefix = next((p for p in KOHYA_PREFIXES if stem.startswith(p)), None)
        if prefix is None:
            continue
        name = names.get(stem[len(prefix):])
        if name is None:
            continue
        rest = {"lora_down.weight": "lora_A.weight", "lora_up.weight": "lora_B.weight"}.get(rest, rest)
        out[f"{name}.{rest}"] = v
    return out


def read_adapter(path: str, model: nn.Module) -> list[tuple[str, Frozen]]:
    """``adapter_layers`` of a training adapter's file, kohya-style keys (``lora_unet_...``, as Fizgig's MiniMax H3
    Image adapter has) resolved against ``model``'s Linears first."""
    sd = load_file(path)
    if any(k.startswith(KOHYA_PREFIXES) for k in sd):
        sd = from_kohya(sd, linear_names(model))
    return adapter_layers(sd)


def _wrap_existing(model: nn.Module, name: str, wrappers: dict) -> LoRALinear | None:
    """A rank-0 wrapper (adapters only) around ``name``, or None if it isn't a Linear of this model. A layer the model's
    family applies frozen adapters to itself (``model.frozen_hosts``: MiniMax H3's AdaLN) gives its host instead, which
    holds them as a wrapper does; preparing it may raise RuntimeError."""
    host = (getattr(model, "frozen_hosts", None) or {}).get(name)
    if host is not None:
        host.prepare()
        wrappers[name] = host
        return host
    try:
        module = model.get_submodule(name)
    except AttributeError:
        return None
    if isinstance(module, LoRALinear):
        wrappers[name] = module
        return module
    if not hasattr(module, "in_features"):
        return None
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    wrapper = LoRALinear(module, 0, 0.0)
    setattr(parent, attr, wrapper)
    wrappers[name] = wrapper
    return wrapper


def _tensor(model: nn.Module, path: str) -> torch.Tensor | None:
    """The parameter or buffer at ``path`` ("layers.0.norm.weight"), or None."""
    owner, _, attr = path.rpartition(".")
    try:
        module = model.get_submodule(owner) if owner else model
    except AttributeError:
        return None
    t = getattr(module, attr, None)
    return t if isinstance(t, torch.Tensor) else None


class AdapterStack:
    """Frozen LoRAs and LoKrs applied at inference, each at its own strength (the Sandbox). Wrapping is
    permanent; ``set`` replaces what the wrappers apply. A change to a tensor that isn't a Linear layer's (a
    norm's scale, from a LoRA extracted from a finetune) is added to it in place, and its original is kept, to
    put back when it's cleared or switched off. Tensors are looked up by name each time: a streamed block's
    point at its copy in RAM between forward passes, which is the one changed."""

    def __init__(self, model: nn.Module, device, dtype=torch.bfloat16):
        self.model, self.device, self.dtype = model, device, dtype
        self.wrappers: dict[str, LoRALinear] = {}
        self.originals: dict[str, torch.Tensor] = {}  # tensor name -> its value without the changes
        self.changes: dict[str, torch.Tensor] = {}  # tensor name -> the sum of the changes to it (fp32)
        self.patched = False

    def clear(self):
        for w in self.wrappers.values():
            w.assistants = []
        self._put(False)
        self.originals, self.changes = {}, {}

    def set_enabled(self, enabled: bool):
        for w in self.wrappers.values():
            w.assistants_enabled = enabled
        self._put(enabled)

    def _patch(self, name: str, adapter: Frozen, strength: float) -> bool:
        """Add ``adapter``'s change to the tensor it's for, in place (on ``set_enabled``): a bias, a module's weight,
        or a tensor named as itself. False if there's no such tensor of its shape."""
        delta = adapter.dense() * strength
        paths = [f"{name}.bias"] if adapter.bias is not None else [f"{name}.weight", name]
        for path in paths:
            t = _tensor(self.model, path)
            if t is not None and t.is_floating_point() and t.numel() == delta.numel():
                break
        else:
            return False
        if path not in self.originals:
            self.originals[path] = t.detach().clone()
        delta = delta.reshape(t.shape).to(t.device)
        self.changes[path] = self.changes[path] + delta if path in self.changes else delta
        return True

    @torch.no_grad()
    def _put(self, on: bool):
        """The in-place changes on (``on``) or off."""
        if not self.originals or on == self.patched:
            return
        for path, orig in self.originals.items():
            t = _tensor(self.model, path)
            if t is None:
                continue
            value = orig.float() + self.changes[path].to(orig.device) if on else orig
            t.copy_(value.to(t.device, t.dtype))
        self.patched = on

    def _from_kohya(self, sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return from_kohya(sd, linear_names(self.model))

    def set(self, loras: list[tuple[str, dict[str, torch.Tensor], float]]) -> list[dict]:
        """Apply [(label, state dict, strength)]; returns [{label, matched, total}] per LoRA. A file that
        isn't a LoRA or LoKr, or one that matches no layer of the model, raises."""
        self.clear()
        report = []
        for label, sd, strength in loras:
            if any(k.startswith(KOHYA_PREFIXES) for k in sd):
                sd = self._from_kohya(sd)
            try:
                layers = adapter_layers(sd)
            except ValueError as e:
                self.clear()
                raise ValueError(f"{label}: {e}") from None
            if not layers:
                self.clear()
                raise ValueError(f"{label} has no LoRA weights this model can use (expects lora_A/lora_B, "
                                 "kohya lora_down/lora_up or LoKr lokr_w1/lokr_w2 keys)")
            matched = 0
            for name, adapter in layers:
                wrapper = self.wrappers.get(name) or _wrap_existing(self.model, name, self.wrappers)
                shape = adapter.shape()
                if wrapper is not None and shape is not None and shape != (wrapper.out_features, wrapper.in_features):
                    # the layer's name is this model's, its size another's: e.g. a FLUX.2 Klein 4B LoRA on the 9B
                    self.clear()
                    raise ValueError(f"LoRA {label} is for another size of this model: its {name} is "
                                     f"{shape[1]} -> {shape[0]}, this model's {wrapper.in_features} -> "
                                     f"{wrapper.out_features}")
                if wrapper is not None and (adapter.full is None or adapter.full.dim() == 2):
                    wrapper.assistants.append(adapter.to(self.device, self.dtype, float(strength)))
                    matched += 1
                elif wrapper is None and self._patch(name, adapter, float(strength)):
                    matched += 1
            if matched == 0:
                self.clear()
                raise ValueError(f"LoRA {label} matches no layers of this model (wrong model family?)")
            report.append({"label": label, "matched": matched, "total": len(layers)})
        self.set_enabled(True)
        return report
