"""MiniMax H3's training recipe from Fizgig's measurements: the blocks a LoRA trains (``train_blocks``, 20-49 by
default), a clean-end share on its timestep schedules, and its defaults (Automagic v3, EMA 0.98, rank 16).

    .venv/bin/python -m pytest tests/test_h3_recipe.py -v
"""

import os
import tempfile

os.environ.setdefault("DAINAMO_DATA", tempfile.mkdtemp(prefix="dainamo-test-"))

import pytest  # noqa: E402
import torch  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from dainamo.engine.families import get_family  # noqa: E402
from dainamo.engine.families.base import parse_blocks  # noqa: E402
from dainamo.engine.families.minimax_h3 import packing as P  # noqa: E402
from dainamo.engine.families.minimax_h3.driver import MinimaxH3Driver, own_clean_share  # noqa: E402
from dainamo.engine.families.minimax_h3_image.driver import MinimaxH3ImageDriver  # noqa: E402
from dainamo.engine.lora import LoRANetwork  # noqa: E402
from dainamo.server.routes.jobs import _restart_reasons, checked_settings  # noqa: E402


def test_block_lists_parse_and_bad_ones_say_why():
    assert parse_blocks("20-49", 50) == list(range(20, 50))
    assert parse_blocks(" 3-5, 22,31-32 ,4", 50) == [3, 4, 5, 22, 31, 32]
    for bad, why in (("20-50", "0 to 49"), ("9-3", "0 to 49"), ("x", "isn't a block"), (" , ", "at least one"),
                     ("-1", "isn't a block")):
        with pytest.raises(ValueError, match=why):
            parse_blocks(bad, 50)


def test_the_adapter_trains_only_the_blocks_chosen():
    all_ = MinimaxH3Driver.adapter_targets({})
    assert all_ == MinimaxH3Driver.lora_targets
    t = MinimaxH3Driver.adapter_targets({"train_blocks": "20-49"})
    assert len(t) == 4 * 30 and "blocks.20.attn.qkv_proj" in t and "blocks.49.mlp.fc2" in t
    assert not any(x.startswith("blocks.19.") or "*" in x for x in t)
    # a family without FamilyInfo.blocks ignores the setting
    assert MinimaxH3ImageDriver.adapter_targets({"train_blocks": "20-49"}) == MinimaxH3ImageDriver.lora_targets

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.qkv_proj, self.attn.out_proj = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
            self.mlp = torch.nn.Module()
            self.mlp.fc1, self.mlp.fc2 = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block() for _ in range(50)])

        def forward(self, x):
            for b in self.blocks:
                x = b.mlp.fc2(b.mlp.fc1(b.attn.out_proj(b.attn.qkv_proj(x))))
            return x

    model = Net()
    net = LoRANetwork(model, MinimaxH3Driver.adapter_targets({"train_blocks": "20-49"}), rank=2, alpha=2)
    assert sorted({int(n.split(".")[1]) for n in net.wrappers}) == list(range(20, 50))
    # the backward stops at the first trained block, and every LoRA there still learns
    for w in net.wrappers.values():
        torch.nn.init.normal_(w.lora_B.weight)
    model(torch.randn(2, 4, requires_grad=False)).sum().backward()
    assert all(p.grad is not None for p in net.parameters())


def test_the_server_takes_tidies_and_refuses_block_lists():
    F = get_family("minimax_h3")
    s = checked_settings(F, {})
    assert (s["train_blocks"], s["optimizer"], s["learning_rate"], s["ema_enabled"], s["ema_decay"], s["rank"]) == \
        ("20-49", "automagic3", 1e-6, True, 0.98, 16)
    assert checked_settings(F, {"train_blocks": "22,20-21, 30"})["train_blocks"] == "20-22, 30"
    assert checked_settings(F, {"train_blocks": ""})["train_blocks"] == ""
    with pytest.raises(HTTPException, match="Blocks to train"):
        checked_settings(F, {"train_blocks": "40-60"})
    with pytest.raises(HTTPException, match="doesn't take a block list"):
        checked_settings(get_family("krea2"), {"train_blocks": "1-3"})
    # a job from before the setting keeps training every block when it's edited
    old = {"family": "minimax_h3", "settings": {"rank": 32}}
    assert checked_settings(F, {"rank": 32}, old)["train_blocks"] == ""
    # changing the blocks is a new network: the job starts again
    was = {"family": "minimax_h3", "profile_id": "p", "settings": {"train_blocks": "20-49"}}
    assert any("network" in r for r in _restart_reasons(was, {**was, "settings": {"train_blocks": "6-49"}}))
    assert not _restart_reasons({**was, "settings": {}}, {**was, "settings": {"extra_layers": False, "train_blocks": ""}})


def test_the_clean_end_share_reshapes_each_schedule_on_both_sides_of_half():
    d = MinimaxH3Driver({"variant": "fl2va"}, torch.device("cpu"))
    said = []
    d.log = said.append
    n = 40_000
    for mode, own in (("shift", 1 / 13), ("uniform", 0.5)):
        assert own_clean_share(mode) == pytest.approx(own)
    assert 0 < own_clean_share("logit_normal") < 0.01
    for mode in ("shift", "logit_normal", "uniform"):
        torch.manual_seed(0)
        t = d.sample_timesteps(n, None, {"timestep_sampling": mode})
        assert ((t < 0.5).float().mean().item()) == pytest.approx(own_clean_share(mode), abs=0.01)
        torch.manual_seed(0)
        t = d.sample_timesteps(n, None, {"timestep_sampling": mode, "clean_share": 60})
        assert (t < 0.5).float().mean().item() == pytest.approx(0.6, abs=0.01)
    assert len(said) == 1 and "60%" in said[0] and "7.7%" in said[0]
    # above 0.5 the shape is the schedule's: the share-free draw conditioned on sigma >= 0.5
    torch.manual_seed(1)
    plain = d.sample_timesteps(n, None, {"timestep_sampling": "shift"})
    shared = d.sample_timesteps(n, None, {"timestep_sampling": "shift", "clean_share": 60})
    hi_a, hi_b = plain[plain >= 0.5], shared[shared >= 0.5]
    for q in (0.1, 0.5, 0.9):
        assert torch.quantile(hi_a, q).item() == pytest.approx(torch.quantile(hi_b, q).item(), abs=0.01)
    # no share: the released schedule, shift 12 of uniform
    torch.manual_seed(2)
    u = torch.rand(8)
    torch.manual_seed(2)
    assert torch.allclose(d.sample_timesteps(8, None, {}), P.shift_sigma(u, 12.0).clamp(1e-3, 1.0))


def test_the_family_offers_the_share_on_every_mode_and_says_its_own():
    info = get_family("minimax_h3").info
    assert set(info.clean_share_modes) == {"shift", "logit_normal", "uniform"}
    assert info.clean_share_own["shift"] == 7.7 and info.clean_share_own["uniform"] == 50.0
    assert info.blocks["count"] == 50 and info.to_json()["blocks"]["count"] == 50
    assert checked_settings(get_family("minimax_h3"), {"clean_share": 60})["clean_share"] == 60.0
