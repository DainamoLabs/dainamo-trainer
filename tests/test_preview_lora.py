"""A preview LoRA (``engine.preview_lora``: MiniMax H3's Turbo LoRA), on only while training samples render, and
MiniMax H3's AdaLN hosts (``families.minimax_h3.adaln_lora``), which take a frozen LoRA's AdaLN rows on a full and on a
pruned model. Tiny models on the CPU.

    .venv/bin/python -m pytest tests/test_preview_lora.py -v
"""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from dainamo.engine import memory, preview_lora
from dainamo.engine.families.base import FamilyDriver, FamilyInfo, ProfileField
from dainamo.engine.families.minimax_h3 import adaln_lora
from dainamo.engine.families.minimax_h3.driver import TURBO_REPO, MinimaxH3Driver
from dainamo.engine.families.minimax_h3.transformer import (
    MiniMaxH3TimeEmbedder, MiniMaxH3Transformer, MiniMaxH3TransformerParams,
)
from dainamo.engine.lora import AdapterStack, LoRALinear, LoRANetwork

CPU = torch.device("cpu")


class Blocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.ModuleDict({"proj": nn.Linear(8, 8)}) for _ in range(2)])
        self.head = nn.Linear(8, 8)  # outside the blocks: no LoRA target, but the preview LoRA has it

    def forward(self, x):
        for b in self.blocks:
            x = b["proj"](x)
        return self.head(x)


class TinyDriver(FamilyDriver):
    info = FamilyInfo("tiny", "Tiny", ["image"], [
        ProfileField("diffusion_model", "Diffusion model"),
        ProfileField("sample_steps", "Sample steps", kind="number", default=20),
        ProfileField("preview_lora", "Preview LoRA", required=False, default=""),
        ProfileField("preview_lora_strength", "Strength", kind="number", required=False, default=0.75),
        ProfileField("preview_lora_steps", "Steps", kind="number", required=False, default=6),
    ])
    lora_targets = ["blocks.*.proj"]

    def __init__(self, profile, seen):
        super().__init__(profile, CPU)
        self.seen = seen

    def sample(self, model, cond, uncond, width, height, steps, cfg, seed, frames=1, images=None, callback=None):
        x = torch.ones(1, 8)
        self.seen.append({"steps": steps, "out": model(x)})
        return torch.zeros(1)

    def load_vae(self):
        pass

    def unload_vae(self):
        pass

    def to_media(self, latents):
        return [latents]


def turbo_file(path, keys=("blocks.0.proj", "blocks.1.proj", "head"), rank=2):
    """A LoRA laid out as the Turbo LoRA is: bare module names, no alpha (so scale 1)."""
    torch.manual_seed(1)
    sd = {}
    for k in keys:
        sd[f"{k}.lora_A.weight"] = torch.randn(rank, 8, dtype=torch.bfloat16)
        sd[f"{k}.lora_B.weight"] = torch.randn(8, rank, dtype=torch.bfloat16)
    save_file(sd, str(path))
    return str(path)


def trainer(tmp_path, profile):
    from dainamo.engine.trainer import Trainer

    seen = []
    t = Trainer.__new__(Trainer)
    t.driver = TinyDriver(profile, seen)
    t.job, t.device, t.finetune, t.opt, t.log = {"profile": profile}, CPU, False, None, lambda *_: None
    t.negative_prompt, t.preview, t.preview_parked = "", None, []
    t.text_emb = lambda key: torch.zeros(1)
    t.write_status = lambda: None
    torch.manual_seed(0)
    model = Blocks()
    network = LoRANetwork(model, TinyDriver.lora_targets, 4, 4)
    torch.nn.init.normal_(network.modules["blocks.0.proj"].lora_B.weight)  # a LoRA that has learned something
    t.preview_lora = preview_lora.PreviewLoRA.from_profile(t.driver, profile)
    return t, model, network, seen


SPEC = {"prompt": "a", "width": 16, "height": 16, "seed": 0, "lora_scale": 1.0, "frames": 1, "images": []}


def test_the_preview_lora_is_on_only_while_samples_render_and_at_its_steps(tmp_path):
    path = turbo_file(tmp_path / "turbo.safetensors")
    t, model, network, seen = trainer(tmp_path, {"preview_lora": path})
    x = torch.ones(1, 8)
    with torch.no_grad():
        before = model(x)
        t.render_media(model, network, [SPEC], preview=True)
        after = model(x)
    assert seen[0]["steps"] == 6  # the preview LoRA's steps, not the profile's 20
    # on in the render, at its strength (0.75): the change is the LoRA's own, layer by layer
    assert not torch.allclose(seen[0]["out"], before)
    assert all(not w.previews for w in network.wrappers.values())  # off again: a training step is as before
    assert torch.equal(before, after)
    # the layer outside the LoRA's targets got a rank-0 wrapper, which only the preview LoRA uses
    assert isinstance(model.head, LoRALinear) and model.head.rank == 0 and "head" not in network.modules
    assert "head" not in "".join(network.state_dict())

    # at strength 0.75: the render equals the model with the LoRA's layers merged at 0.75
    from safetensors.torch import load_file
    sd = load_file(path)
    with torch.no_grad():
        h = x
        for i, b in enumerate(model.blocks):
            w = b["proj"]
            delta = (sd[f"blocks.{i}.proj.lora_B.weight"].float() @ sd[f"blocks.{i}.proj.lora_A.weight"].float())
            h = w.base(h) + h @ (0.75 * delta).t() + (w.delta(h, 1.0) if w.trains else 0)
        delta = sd["head.lora_B.weight"].float() @ sd["head.lora_A.weight"].float()
        want = model.head.base(h) + h @ (0.75 * delta).t()
    assert torch.allclose(seen[0]["out"], want, rtol=0.02, atol=0.1)  # the adapter runs in bf16


def test_slider_images_and_profiles_without_it_render_as_before(tmp_path):
    path = turbo_file(tmp_path / "turbo.safetensors")
    t, model, network, seen = trainer(tmp_path, {"preview_lora": path})
    with torch.no_grad():
        plain = model(torch.ones(1, 8))
        t.render_media(model, network, [SPEC])  # not a preview: a slider's training images
    assert seen[-1]["steps"] == 20 and torch.equal(seen[-1]["out"], plain)

    t, model, network, seen = trainer(tmp_path, {"sample_steps": 12})
    assert t.preview_lora is None
    with torch.no_grad():
        plain = model(torch.ones(1, 8))
        t.render_media(model, network, [SPEC], preview=True)
    assert seen[-1]["steps"] == 12 and torch.equal(seen[-1]["out"], plain)
    assert not isinstance(model.head, LoRALinear)  # nothing was attached


def test_a_finetune_samples_without_it(tmp_path):
    t, *_ = trainer(tmp_path, {"preview_lora": turbo_file(tmp_path / "turbo.safetensors")})
    t.finetune = True
    seen = t.driver.seen
    model = Blocks()

    class Full:  # FullModel's interface as render_media uses it
        def set_assistants_enabled(self, on): pass
        def set_multiplier(self, m): pass

    with torch.no_grad():
        t.render_media(model, Full(), [SPEC], preview=True)
    assert seen[-1]["steps"] == 20


def test_profile_settings_and_defaults():
    assert preview_lora.settings(TinyDriver, {}) is None
    assert preview_lora.settings(TinyDriver, {"preview_lora": "/x.safetensors"}) == ("/x.safetensors", 0.75, 6)
    assert preview_lora.settings(TinyDriver, {"preview_lora": "/x", "preview_lora_strength": "1",
                                              "preview_lora_steps": 8}) == ("/x", 1.0, 8)
    assert preview_lora.offered(MinimaxH3Driver)
    assert preview_lora.settings(MinimaxH3Driver, {"preview_lora": "/t"}) == ("/t", 0.75, 6)
    from dainamo.engine.families.minimax_h3_image.driver import MinimaxH3ImageDriver
    assert not preview_lora.offered(MinimaxH3ImageDriver)  # the Turbo LoRA is the video model's


def test_the_turbo_lora_downloads_are_pinned_and_go_in_loras():
    turbo = [d for d in MinimaxH3Driver.downloads if d.field == "preview_lora"]
    assert len(turbo) == 2 and all(d.repo == TURBO_REPO and d.kind_folder == "loras" and len(d.sha256) == 64
                                   and len(d.revision) == 40 for d in turbo)
    assert [d.name for d in turbo if d.recommended] == ["minimax_h3_turbo_v4_step600_ema.safetensors"]


def test_memory_counts_the_preview_lora_while_sampling_and_in_ram(tmp_path):
    from test_memory import TinyDriver as MemDriver, write_model

    class Turbo(MemDriver):
        info = FamilyInfo("tinyturbo", "Tiny", ["image"], MemDriver.info.profile_fields + TinyDriver.info.profile_fields[2:])

    model = str(tmp_path / "m.safetensors")
    write_model(model)
    lora = turbo_file(tmp_path / "turbo.safetensors")
    settings = {"rank": 4, "resolution": 64}
    plain = memory.project(Turbo, {"diffusion_model": model}, settings)
    with_it = memory.project(Turbo, {"diffusion_model": model, "preview_lora": lora}, settings)
    size = memory.adapter_bytes(lora) / memory.GB
    phases = {ph["id"]: ph for ph in with_it["phases"]}
    assert dict(phases["sampling"]["parts"])["Preview LoRA"] == pytest.approx(size)
    assert "Preview LoRA" not in dict(phases["training"]["parts"])  # off the GPU while training
    assert dict(phases["training"]["ram"])["Preview LoRA"] == pytest.approx(size)
    assert plain["phases"] == [{**ph, "parts": [p for p in ph["parts"] if p[0] != "Preview LoRA"],
                                **({"ram": [r for r in ph["ram"] if r[0] != "Preview LoRA"]} if "ram" in ph else {})}
                               for ph in with_it["phases"]]
    ft = memory.project(Turbo, {"diffusion_model": model, "preview_lora": lora},
                        {**settings, "finetune_enabled": True, "optimizer": "adafactor"})
    assert not any(name == "Preview LoRA" for ph in ft["phases"] for name, _ in ph["parts"] + ph.get("ram", []))


# --- MiniMax H3's AdaLN -----------------------------------------------------------------------------------------------

def tiny_h3(pruned: bool, seed=0):
    torch.manual_seed(seed)
    kw = dict(hidden_size=32, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
              ffn_hidden_size=64, timestep_input_dim=16, time_embed_hidden_size=32, time_embed_dim=16,
              rope_inv_freq_len=4)
    if pruned:
        kw.update(adaln_t_table_size=11, time_embed_dim=4)
    m = MiniMaxH3Transformer(MiniMaxH3TransformerParams(**kw)).eval()
    if pruned:  # a smooth curve, as the released tables are
        t = torch.linspace(0, 1, 11)[:, None]
        m.adaln_t_table.copy_(torch.cat([torch.cos(3 * t + k) for k in range(4)], dim=1) + 0.1 * t)
    for p in m.parameters():
        if p.dim() == 2 and p.abs().sum() == 0:
            nn.init.normal_(p, std=0.02)
    return m


def adaln_rows(width, out, rank=2, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rank, width, generator=g), torch.randn(out, rank, generator=g)


def test_a_full_models_adaln_takes_rows_on_its_own_input():
    """The projection reads its Linear's weight itself, so a wrapper around the Linear would never run: the host adds
    the rows' change (on silu(temb), the Linear's input) to its output instead."""
    m = tiny_h3(pruned=False)
    hosts = adaln_lora.install(m, None)
    assert set(hosts) == {"blocks.0.adaln_proj.linear", "blocks.1.adaln_proj.linear", "final_layer.adaln_proj.linear"}
    proj = m.blocks[0].adaln_proj
    a, b = adaln_rows(proj.linear.in_features, proj.linear.out_features)
    temb = m._time_embedding(torch.tensor([0.3, 0.8]))
    with torch.no_grad():
        plain = proj(temb)
        stack = AdapterStack(m, CPU, torch.float32)  # the Sandbox's LoRAs
        report = stack.set([("turbo", {"blocks.0.adaln_proj.linear.lora_A.weight": a,
                                       "blocks.0.adaln_proj.linear.lora_B.weight": b}, 0.5)])
        got = proj(temb)
        merged = F.linear(F.silu(temb), proj.linear.weight + 0.5 * b @ a, proj.linear.bias)
    assert report[0]["matched"] == 1 and isinstance(proj.linear, nn.Linear)  # no wrapper around it
    want = merged.view(-1, proj.expand * proj.hidden).chunk(proj.expand, dim=-1)
    assert all(torch.allclose(g, w, atol=1e-4) for g, w in zip(got, want))
    with torch.no_grad():
        stack.set_enabled(False)
        assert all(torch.equal(g, p) for g, p in zip(proj(temb), plain))


def test_a_pruned_models_adaln_takes_full_width_rows_through_the_time_grid(monkeypatch):
    """On a pruned model the rows take the full model's embedding at the timestep the table embedding is of: found by
    its place on the table and interpolated on the grid, as the table is."""
    m = tiny_h3(pruned=True)
    grid = torch.randn(11, adaln_lora.FULL_WIDTH)
    monkeypatch.setattr(adaln_lora, "load_grid", lambda source, points, log=print: grid)
    hosts = adaln_lora.install(m, ("repo", "rev", "file"))
    proj = m.final_layer.adaln_proj
    host = hosts["final_layer.adaln_proj.linear"]
    assert host.in_features == adaln_lora.FULL_WIDTH
    a, b = adaln_rows(adaln_lora.FULL_WIDTH, proj.linear.out_features)
    t = torch.tensor([0.325, 0.9])
    temb = m._time_embedding(t)
    pos = t * 10
    full = grid[pos.floor().long()] * (1 - pos.frac())[:, None] + grid[pos.floor().long() + 1] * pos.frac()[:, None]
    assert torch.allclose(adaln_lora.table_positions(m.adaln_t_table, temb), pos, atol=1e-4)
    path_net = LoRANetwork(m, ["blocks.*.attn.qkv_proj"], 2, 2)
    with torch.no_grad():
        plain = proj(temb)
        pl = preview_lora.PreviewLoRA("unused", 0.75, 6)
        from dainamo.engine.lora import Frozen
        pl.layers[id(m)] = [(host, Frozen(1.0, down=a, up=b).to("cpu", torch.bfloat16, 0.75))]
        pl.on(m, path_net.wrappers, CPU)
        got = proj(temb)
        pl.off()
        again = proj(temb)
    delta = (0.75 * full @ a.t() @ b.t()).view(-1, proj.expand * proj.hidden).chunk(proj.expand, dim=-1)
    # (the rows run in bf16: within its rounding of the change)
    assert all(((g - p - d).abs().max() < 0.01 * d.abs().max()) for g, p, d in zip(got, plain, delta))
    assert all(torch.equal(g, p) for g, p in zip(again, plain))


def test_without_a_time_embedding_a_pruned_adaln_turns_full_width_rows_down_cleanly():
    """MiniMax H3 Image has no unpruned file to read it from: a full-width row is another size, refused before
    anything is wrapped, and the model still runs."""
    m = tiny_h3(pruned=True)
    adaln_lora.install(m, None)
    rows = adaln_rows(adaln_lora.FULL_WIDTH, m.blocks[0].adaln_proj.linear.out_features)
    stack = AdapterStack(m, CPU)
    with pytest.raises(ValueError, match="another size"):
        stack.set([("turbo", {"blocks.0.adaln_proj.linear.lora_A.weight": rows[0],
                              "blocks.0.adaln_proj.linear.lora_B.weight": rows[1]}, 1.0)])
    assert isinstance(m.blocks[0].adaln_proj.linear, nn.Linear)
    with torch.no_grad():
        m.blocks[0].adaln_proj(m._time_embedding(torch.tensor([0.5])))


def test_the_time_grid_is_the_time_embedders_output_through_the_adalns_silu():
    torch.manual_seed(0)
    te = MiniMaxH3TimeEmbedder(adaln_lora.FREQ_DIM, 24, 12)
    tensors = {f"time_embedder.{k}": v for k, v in te.state_dict().items()}
    assert set(tensors) == set(adaln_lora.EMBEDDER_KEYS)
    grid = adaln_lora.embedding_grid(tensors, 1025)
    t = torch.tensor([0.0, 0.5, 1.0])
    with torch.no_grad():
        want = F.silu(te(t))
    assert torch.allclose(grid[[0, 512, 1024]], want, atol=1e-5)


def test_the_time_grid_is_kept_once_worked_out(tmp_path, monkeypatch):
    calls = []
    torch.manual_seed(0)
    te = MiniMaxH3TimeEmbedder(adaln_lora.FREQ_DIM, 24, 12)
    tensors = {f"time_embedder.{k}": v for k, v in te.state_dict().items()}
    monkeypatch.setattr(adaln_lora, "cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(adaln_lora, "fetch_time_embedder", lambda *a: calls.append(a) or tensors)
    source = ("Comfy-Org/MiniMax-H3", "e5eb578a89295337b8ff433a035929ce0279e0b6", "diffusion_models/x.safetensors")
    first = adaln_lora.load_grid(source, 11, log=lambda *_: None)
    second = adaln_lora.load_grid(source, 11, log=lambda *_: None)
    assert len(calls) == 1 and torch.equal(first, second) and first.shape == (11, 12)


def test_the_turbo_lora_layout_reaches_the_blocks_the_refiner_and_the_adaln(tmp_path):
    """The Turbo LoRA's keys (bare ``blocks.N...``, no alpha): its attention and MLP rows go in the blocks' and the
    token refiner's wrappers, its AdaLN rows in the hosts."""
    m = tiny_h3(pruned=False)
    adaln_lora.install(m, None)
    sd = {}
    for name, mod in m.named_modules():
        if name.endswith(("attn.qkv_proj", "mlp.fc2", "adaln_proj.linear")):
            sd[f"{name}.lora_A.weight"] = torch.randn(2, mod.in_features, dtype=torch.bfloat16)
            sd[f"{name}.lora_B.weight"] = torch.randn(mod.out_features, 2, dtype=torch.bfloat16)
    path = str(tmp_path / "turbo.safetensors")
    save_file(sd, path)
    net = LoRANetwork(m, MinimaxH3Driver.lora_targets, 2, 2)
    pl = preview_lora.PreviewLoRA(path, 0.75, 6, log=lambda *_: None)
    pl.on(m, net.wrappers, CPU)
    held = {n for n, w in net.wrappers.items() if w.previews}
    assert held == {k.rsplit(".lora_", 1)[0] for k in sd}
    assert any(n.startswith("token_refiner.") for n in held) and any("adaln_proj" in n for n in held)
    pl.off()
    assert not any(w.previews for w in net.wrappers.values())
    # the training adapter is switched off for samples; the preview LoRA isn't affected by that switch
    net.set_assistants_enabled(False)
    pl.on(m, net.wrappers, CPU)
    assert all(w.previews for n, w in net.wrappers.items() if n in held)
    pl.off()


def test_a_sample_opens_in_the_sandbox_with_the_turbo_lora_at_its_steps(tmp_path):
    """The Sandbox re-creates a training sample as it rendered: the Turbo LoRA beside the job's checkpoint, at its
    strength, in its steps."""
    import json
    import os

    from fastapi.testclient import TestClient

    from dainamo.server import db
    from dainamo.server.app import app
    from dainamo.server.queue import job_dir

    turbo = turbo_file(tmp_path / "minimax_h3_turbo_v4_step600_ema.safetensors")
    data = {"variant": "fl2va", "diffusion_model": "/models/h3.safetensors", "preview_lora": turbo}
    with TestClient(app) as client:
        client.post("/api/profiles", json={"name": "h3 turbo", "family": "minimax_h3", "data": data})
        jid = db.new_id()
        cfg = {"family": "minimax_h3", "profile_name": "h3 turbo", "profile": data, "datasets": [], "settings": {}}
        db.execute("INSERT INTO jobs (id, name, status, family, gpu, position, created, config) VALUES (?,?,?,?,?,?,?,?)",
                   (jid, "clip", "completed", "minimax_h3", "99", 0.0, db.now(), json.dumps(cfg)))
        out = os.path.join(job_dir(jid), "output")
        os.makedirs(out)
        open(os.path.join(out, "clip.safetensors"), "wb").close()
        sample = {"prompt": "a fox", "width": 640, "height": 384, "seed": 1, "lora_scale": 1.0, "frames": 39}
        with open(os.path.join(job_dir(jid), "status.json"), "w") as f:
            json.dump({"samples": [{"step": 100, "index": 0, "file": "s.mp4", **sample}],
                       "checkpoints": [{"step": 100, "file": "clip.safetensors", "final": True}]}, f)
        p = client.get(f"/api/jobs/{jid}/sandbox?step=100&index=0").json()
        assert p["steps"] == 6
        assert p["loras"] == [{"path": os.path.join(out, "clip.safetensors"), "strength": 1.0},
                              {"path": turbo, "strength": 0.75}]
        assert any("preview LoRA" in n for n in p["notes"])
        with open(os.path.join(job_dir(jid), "status.json"), "w") as f:  # a sample the Turbo LoRA couldn't go on in
            json.dump({"samples": [{"step": 100, "index": 0, "file": "s.mp4", "preview_lora": False, **sample}],
                       "checkpoints": [{"step": 100, "file": "clip.safetensors", "final": True}]}, f)
        p = client.get(f"/api/jobs/{jid}/sandbox?step=100&index=0").json()
        assert p["steps"] == 20 and len(p["loras"]) == 1 and any("rendered without" in n for n in p["notes"])
        cfg["profile"] = {k: v for k, v in data.items() if k != "preview_lora"}
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(cfg), jid))
        p = client.get(f"/api/jobs/{jid}/sandbox?step=100&index=0").json()
        assert p["steps"] == 20 and len(p["loras"]) == 1
        db.execute("DELETE FROM jobs WHERE id=?", (jid,))


def test_offline_a_pruned_model_samples_without_the_turbo_lora_rather_than_part_of_it(tmp_path, monkeypatch):
    """Its AdaLN rows need the full time embedding from Hugging Face: offline, the whole LoRA stays off for the run
    (tried once), not its other layers alone at its few steps; nothing is wrapped."""
    m = tiny_h3(pruned=True)
    calls = []

    def offline(*a):
        calls.append(a)
        raise OSError("no network")

    monkeypatch.setattr(adaln_lora, "cache_dir", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr(adaln_lora, "fetch_time_embedder", offline)
    adaln_lora.install(m, ("repo", "rev", "file.safetensors"), log=lambda *_: None)
    sd = {}
    for name, mod in m.named_modules():
        if name.endswith("attn.qkv_proj"):
            sd[f"{name}.lora_A.weight"] = torch.randn(2, mod.in_features, dtype=torch.bfloat16)
            sd[f"{name}.lora_B.weight"] = torch.randn(mod.out_features, 2, dtype=torch.bfloat16)
        elif name.endswith("adaln_proj.linear"):
            sd[f"{name}.lora_A.weight"] = torch.randn(2, adaln_lora.FULL_WIDTH, dtype=torch.bfloat16)
            sd[f"{name}.lora_B.weight"] = torch.randn(mod.out_features, 2, dtype=torch.bfloat16)
    path = str(tmp_path / "turbo.safetensors")
    save_file(sd, path)
    lines = []
    net = LoRANetwork(m, MinimaxH3Driver.lora_targets, 2, 2)
    wrapped = set(net.wrappers)
    pl = preview_lora.PreviewLoRA(path, 0.75, 6, log=lines.append)
    assert pl.on(m, net.wrappers, CPU) is False
    assert not any(w.previews for w in net.wrappers.values()) and set(net.wrappers) == wrapped
    assert len(lines) == 1 and "no network" in lines[0] and "without it" in lines[0]
    assert pl.on(m, net.wrappers, CPU) is False and len(calls) == 1 and len(lines) == 1  # not tried (or said) again


def test_a_preview_lora_for_another_model_is_left_off_whole(tmp_path):
    """Some of its layers another size (or not in the model): none go on, and nothing is wrapped."""
    m = Blocks()
    net = LoRANetwork(m, TinyDriver.lora_targets, 2, 2)
    for keys, why in ((("blocks.0.proj", "elsewhere.proj"), "1 of the 2 layers"), (("nowhere",), "matches no layers")):
        path = turbo_file(tmp_path / "other.safetensors", keys)
        lines = []
        pl = preview_lora.PreviewLoRA(path, 1.0, 6, log=lines.append)
        assert pl.on(m, net.wrappers, CPU) is False and why in pl.failed
        assert not any(w.previews for w in net.wrappers.values()) and not isinstance(m.head, LoRALinear)
    sd = {"blocks.0.proj.lora_A.weight": torch.randn(2, 8), "blocks.0.proj.lora_B.weight": torch.randn(8, 2),
          "blocks.1.proj.lora_A.weight": torch.randn(2, 5), "blocks.1.proj.lora_B.weight": torch.randn(8, 2)}
    save_file(sd, str(tmp_path / "narrow.safetensors"))  # (a layer of another width)
    pl = preview_lora.PreviewLoRA(str(tmp_path / "narrow.safetensors"), 1.0, 6, log=lambda *_: None)
    assert pl.on(m, net.wrappers, CPU) is False and "1 of the 2 layers" in pl.failed and "blocks.1.proj" in pl.failed


def test_samples_render_at_the_profiles_steps_when_the_preview_lora_cant_go_on(tmp_path):
    path = turbo_file(tmp_path / "turbo.safetensors", ("blocks.0.proj", "elsewhere"))
    t, model, network, seen = trainer(tmp_path, {"preview_lora": path, "sample_steps": 12})
    with torch.no_grad():
        plain = model(torch.ones(1, 8))
        t.render_media(model, network, [SPEC], preview=True)
        t.render_media(model, network, [SPEC], preview=True)
    assert [x["steps"] for x in seen] == [12, 12] and torch.equal(seen[-1]["out"], plain)
    assert t.rendered_with_preview_lora is False


def test_a_missing_preview_lora_leaves_samples_as_they_were(tmp_path):
    lines = []
    d = TinyDriver({"preview_lora": str(tmp_path / "gone.safetensors")}, [])
    assert preview_lora.PreviewLoRA.from_profile(d, d.profile, lines.append) is None
    assert "samples render without it" in lines[0]
