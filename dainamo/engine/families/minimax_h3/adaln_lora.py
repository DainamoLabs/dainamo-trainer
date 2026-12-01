"""Frozen LoRAs on MiniMax H3's AdaLN projections (the Turbo LoRA has them, beside its attention and MLP layers).

``MiniMaxH3AdalnProj`` reads its Linear's weight itself, to run it in fp32, so a Linear wrapper (``lora.LoRALinear``)
around it would never run. And a pruned checkpoint's projections take an 8-wide timestep table in place of the full
model's 2688-wide ``silu(time_embedder(t))``, the input a LoRA made on the full model has rows for. So each projection
gets a host (``AdalnHost``) that takes frozen adapters' rows as a ``LoRALinear`` takes them (``assistants``,
``previews``; ``lora._wrap_existing`` finds it in ``model.frozen_hosts``), and a forward hook that adds their change to
the projection's output. The rows' input is the projection's own on a full checkpoint (after its SiLU); on a pruned one
it's the full model's at the same timestep (``TimeGrid``).

The full model's time embedding comes from Comfy-Org's unpruned file of the variant: its ``time_embedder`` (~63 MB of
a 34 GB file) is read by range requests from the pinned commit, once, and worked out on the 1025-point grid the pruned
table samples (``t = i / 1024``), which is kept (11 MB) in ``HF_HOME/dainamo``. The table's own rows are that grid
through each projection's factored weights (checked: the full and pruned final-layer AdaLN agree to 0.02% on it), so a
timestep's position on the table finds its full embedding; between grid points it's interpolated as the table is.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from urllib.parse import quote

import torch
import torch.nn.functional as F

FULL_WIDTH = 2688  # the full model's time embedding (fl2va and ref2va)
EMBEDDER_KEYS = ("time_embedder.proj_in.weight", "time_embedder.proj_in.bias", "time_embedder.proj_out.weight",
                 "time_embedder.proj_out.bias")
FREQ_DIM = 256


def cache_dir() -> str:
    from huggingface_hub import constants
    return os.path.join(constants.HF_HOME, "dainamo")


def _read_range(client, url: str, start: int, end: int) -> bytes:
    r = client.get(url, headers={"Range": f"bytes={start}-{end - 1}"})
    if r.status_code != 206 or len(r.content) != end - start:
        raise RuntimeError(f"Hugging Face answered {r.status_code} for part of {url}")
    return r.content


def fetch_time_embedder(repo: str, revision: str, path: str) -> dict[str, torch.Tensor]:
    """The ``time_embedder`` tensors of a safetensors file on Hugging Face, read by range requests (its header, then
    each tensor's bytes) rather than downloading the file."""
    import httpx
    from huggingface_hub import get_token

    headers = {"User-Agent": "dainamo-trainer"}
    if token := get_token():
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(path)}"
    out = {}
    with httpx.Client(follow_redirects=True, headers=headers, timeout=httpx.Timeout(30.0, read=120.0)) as c:
        n = struct.unpack("<Q", _read_range(c, url, 0, 8))[0]
        header = json.loads(_read_range(c, url, 8, 8 + n))
        for key in EMBEDDER_KEYS:
            entry = header.get(key)
            if entry is None or entry["dtype"] != "F32":
                raise RuntimeError(f"{path} has no float32 {key}")
            a, b = entry["data_offsets"]
            data = bytearray(_read_range(c, url, 8 + n + a, 8 + n + b))
            out[key] = torch.frombuffer(data, dtype=torch.float32).reshape(entry["shape"])
    return out


def embedding_grid(tensors: dict[str, torch.Tensor], points: int) -> torch.Tensor:
    """``silu(time_embedder(t))`` at ``t = i / (points - 1)``, as ``MiniMaxH3TimeEmbedder`` and the AdaLN's SiLU work it
    out (cos before sin, unscaled t): (points, width) float32."""
    t = torch.arange(points, dtype=torch.float64) / (points - 1)
    half = FREQ_DIM // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    h = F.silu(F.linear(emb, tensors["time_embedder.proj_in.weight"], tensors["time_embedder.proj_in.bias"]))
    return F.silu(F.linear(h, tensors["time_embedder.proj_out.weight"], tensors["time_embedder.proj_out.bias"]))


def load_grid(source: tuple[str, str, str], points: int, log=print) -> torch.Tensor:
    """The full model's time embedding on a pruned table's grid (``embedding_grid``), from the unpruned file at
    ``source`` (repo, revision, path): kept in ``cache_dir`` once worked out."""
    from safetensors.torch import load_file, save_file

    repo, revision, path = source
    stem = os.path.splitext(os.path.basename(path))[0]
    file = os.path.join(cache_dir(), f"{stem}.{revision[:12]}.time_grid_{points}.safetensors")
    if os.path.exists(file):
        try:
            return load_file(file)["grid"]
        except Exception:  # damaged: work it out again
            pass
    log(f"  reading the time embedder of {repo}/{path} from Hugging Face (~63 MB, once) for the LoRA's AdaLN rows")
    try:
        grid = embedding_grid(fetch_time_embedder(repo, revision, path), points)
    except Exception as e:
        raise RuntimeError(f"The LoRA's AdaLN rows need MiniMax H3's full time embedding, read once from Hugging "
                           f"Face ({repo}), but that failed: {e}. Connect to the internet and try again.") from e
    os.makedirs(os.path.dirname(file), exist_ok=True)
    tmp = f"{file}.{os.getpid()}.tmp"
    save_file({"grid": grid.contiguous()}, tmp, metadata={"repo": repo, "revision": revision, "path": path})
    os.replace(tmp, file)
    return grid


def table_positions(table: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
    """Where on the table (fractional row index) each row of ``temb`` lies: the model makes a timestep's embedding by
    interpolating two neighbouring rows, so it's on the segment between them; the nearest point of any segment."""
    a, u = table[:-1], table[1:] - table[:-1]
    rel = temb[:, None, :] - a[None]
    f = ((rel * u).sum(-1) / (u * u).sum(-1).clamp_min(1e-30)).clamp(0.0, 1.0)
    dist = (rel - f[..., None] * u).pow(2).sum(-1)
    j = dist.argmin(dim=1)
    return j.to(temb.dtype) + f.gather(1, j[:, None]).squeeze(1)


class TimeGrid:
    """A pruned model's input to full-width AdaLN rows: its time embedding (a point on ``adaln_t_table``) -> the full
    model's at the same timestep (``load_grid``, loaded on first use). One per model; the last result is kept, as every
    projection takes the same embedding in a forward pass."""

    def __init__(self, model, source: tuple[str, str, str], log=print):
        self.model, self.source, self.log = model, source, log
        self.grid = None
        # (when, error) of a failed load: the projections asking just after it share the answer, so a LoRA's AdaLN rows
        # try once, not once each; a minute on (back online), it's tried again
        self.failed: tuple[float, RuntimeError] | None = None
        self.on: dict = {}  # device -> (table, grid) there
        self.last = (None, None)

    def prepare(self):
        if self.grid is not None:
            return
        if self.failed is not None and time.monotonic() - self.failed[0] < 60:
            raise self.failed[1]
        try:
            self.grid = load_grid(self.source, self.model.adaln_t_table.shape[0], self.log)
        except RuntimeError as e:
            self.failed = (time.monotonic(), e)
            raise

    def __call__(self, temb: torch.Tensor) -> torch.Tensor:
        if self.last[0] is temb:
            return self.last[1]
        self.prepare()
        if temb.device not in self.on:
            self.on[temb.device] = (self.model.adaln_t_table.float().to(temb.device), self.grid.to(temb.device))
        table, grid = self.on[temb.device]
        pos = table_positions(table, temb.float())
        lo = pos.floor().long().clamp(max=grid.shape[0] - 1)
        hi = (lo + 1).clamp(max=grid.shape[0] - 1)
        frac = (pos - lo.float()).unsqueeze(1)
        out = grid[lo] * (1.0 - frac) + grid[hi] * frac
        self.last = (temb, out)
        return out


class AdalnHost:
    """Frozen adapters' rows for one AdaLN projection, held as a ``LoRALinear`` holds them: ``assistants`` (applied
    while ``assistants_enabled``) and ``previews`` (a preview LoRA's, applied while they're there). ``embed``: the rows'
    input from the projection's (None: its own, after its SiLU); ``in_features``: that input's width."""

    def __init__(self, proj, embed: TimeGrid | None, in_features: int):
        self.proj, self.embed = proj, embed
        self.in_features, self.out_features = in_features, proj.linear.out_features
        self.assistants: list = []
        self.assistants_enabled = True
        self.previews: list = []
        self.handle = proj.register_forward_hook(self._hook)

    def prepare(self):
        """Before rows are added: a pruned model's full time embedding loaded (may raise RuntimeError)."""
        if self.embed is not None:
            self.embed.prepare()

    def _hook(self, module, args, out):
        adapters = (self.assistants if self.assistants_enabled else []) + self.previews
        if not adapters:
            return out
        temb = args[0]
        x = self.embed(temb) if self.embed is not None else (F.silu(temb.float()) if module.apply_silu else temb.float())
        delta = sum(a(x).float().expand(x.shape[0], -1) for a in adapters)
        parts = delta.reshape(x.shape[0] * module.modalities, -1).chunk(module.expand, dim=-1)
        return tuple(o + d.to(o.device, o.dtype) for o, d in zip(out, parts))


def install(model, source: tuple[str, str, str] | None, log=print) -> dict[str, AdalnHost]:
    """A host on each of ``model``'s AdaLN projections, as ``model.frozen_hosts`` (by the name of the projection's
    Linear, as LoRA files name it). ``source``: the unpruned file whose time embedding a pruned model's full-width rows
    take (repo, revision, path); without one, a pruned model's projections take only rows of their own width."""
    from .transformer import MiniMaxH3AdalnProj

    pruned = getattr(model, "time_embedder", None) is None and hasattr(model, "adaln_t_table")
    grid = TimeGrid(model, source, log) if pruned and source else None
    hosts = {}
    for name, module in model.named_modules():
        if isinstance(module, MiniMaxH3AdalnProj):
            width = FULL_WIDTH if grid is not None else module.linear.in_features
            hosts[f"{name}.linear"] = AdalnHost(module, grid, width)
    model.frozen_hosts = hosts
    return hosts
