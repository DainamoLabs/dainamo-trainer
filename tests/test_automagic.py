"""Automagic v3 (``engine.automagic3``, vendored from ai-toolkit): the file as upstream has it, its learning rate
adapting on a LoRA that learns, its saved state carrying the adapted rate, the job settings it takes, and a job
training with it reporting the rate it adapted to.

    .venv/bin/python -m pytest tests/test_automagic.py -v
"""

import hashlib
import json
import os

import pytest
import torch
import torch.nn as nn

from dainamo.engine.automagic3 import Automagic3
from dainamo.engine.lora import LoRANetwork

# sha256 of ai-toolkit's toolkit/optimizers/automagic3.py at 4a7f285: the vendored copy below its header
UPSTREAM_SHA256 = "5427a7e12db8d497a90aefdb832ba2f45a386046e4d15ba3d15b636fa9a6b6c2"
HEADER_LINES = 4


def test_the_vendored_file_is_upstreams_unchanged():
    import dainamo.engine.automagic3 as mod
    raw = open(mod.__file__, "rb").read()
    header, body = raw.split(b"\n", HEADER_LINES)[:HEADER_LINES], raw.split(b"\n", HEADER_LINES)[HEADER_LINES]
    assert all(line.startswith(b"#") for line in header)
    assert hashlib.sha256(body).hexdigest() == UPSTREAM_SHA256


def _lora_problem(seed=5):
    """A LoRA on a frozen Linear fitting a low-rank change of the layer from noisy batches, as training's gradients
    are noisy (random noise levels and images). -> (params, step loss, clean loss). On a noise-free full batch its
    rate climbs to the ceiling once the LoRA has fitted: a LoRA's A and B can trade scale without changing its output,
    so their updates keep agreeing."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 64)).requires_grad_(False)
    target = nn.Linear(64, 64)
    target.load_state_dict(model[0].state_dict())
    with torch.no_grad():
        target.weight += 0.3 * torch.randn(64, 2) @ torch.randn(2, 64) / 8
    net = LoRANetwork(model, ["0"], rank=4, alpha=4)
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    held_out = torch.randn(1024, 64)

    def step_loss():
        x = torch.randn(16, 64)
        return (model(x) - target(x).detach() - 0.5 * torch.randn(16, 64)).square().mean()

    def clean_loss():
        with torch.no_grad():
            return (model(held_out) - target(held_out)).square().mean().item()

    return params, step_loss, clean_loss


def _train(opt, step_loss, steps):
    for _ in range(steps):
        opt.zero_grad()
        step_loss().backward()
        opt.step()


def test_a_lora_learns_and_the_rate_adapts():
    params, step_loss, clean_loss = _lora_problem()
    opt = Automagic3(params, lr=1e-4, fused=False)
    first = clean_loss()
    rates = []
    for _ in range(4):
        _train(opt, step_loss, 250)
        rates.append(opt.get_avg_learning_rate())
    assert clean_loss() < 0.01 * first
    # up from where it started while the LoRA has a long way to go, then down as it settles
    assert rates[0] > 10 * 1e-4 and rates[-1] < rates[0]


def test_the_floor_holds():
    params, step_loss, _ = _lora_problem()
    opt = Automagic3(params, lr=1e-3, min_lr=5e-4, fused=False)
    for _ in range(100):
        _train(opt, step_loss, 10)
        assert opt.get_avg_learning_rate() >= 5e-4 * (1 - 1e-6)


def test_its_saved_state_carries_the_adapted_rate():
    params, step_loss, _ = _lora_problem()
    opt = Automagic3(params, lr=1e-4, fused=False)
    _train(opt, step_loss, 40)
    adapted = opt.get_avg_learning_rate()
    again = Automagic3(params, lr=1e-2, fused=False)  # a learning rate edited meanwhile: the adapted one wins
    again.load_state_dict(opt.state_dict())
    assert again.get_avg_learning_rate() == pytest.approx(adapted)


def test_jobs_take_it_with_a_floor_and_without_a_schedule():
    from fastapi import HTTPException
    from dainamo.engine import memory
    from dainamo.server.validation import AUTOMAGIC_MIN_LR, check_settings
    base = {"steps": 10, "rank": 8, "alpha": 8, "learning_rate": 5e-4, "batch_size": 1, "resolution": 384}
    s = check_settings({**base, "optimizer": "automagic3", "lr_scheduler": "cosine", "warmup_steps": 50}, 16)
    assert (s["optimizer"], s["min_lr"], s["lr_scheduler"], s["warmup_steps"]) == \
        ("automagic3", AUTOMAGIC_MIN_LR, "constant", 0)
    assert check_settings({**base, "optimizer": "automagic3", "min_lr": "5e-5"}, 16)["min_lr"] == 5e-5
    for bad in (0, -1, 1e-3, "x", float("nan")):  # above 0 and at most the learning rate
        with pytest.raises(HTTPException, match="min_lr|lowest learning rate"):
            check_settings({**base, "optimizer": "automagic3", "min_lr": bad}, 16)
    # another optimizer has no floor, and keeps its schedule
    s = check_settings({**base, "optimizer": "adamw", "min_lr": 1e-3, "lr_scheduler": "cosine"}, 16)
    assert "min_lr" not in s and s["lr_scheduler"] == "cosine"
    with pytest.raises(HTTPException, match="finetune uses"):
        check_settings({**base, "optimizer": "automagic3", "finetune_enabled": True}, 16)
    assert memory.OPTIMIZER_BYTES["automagic3"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the trainer needs a GPU")
def test_a_job_trains_with_it_and_logs_the_rate_it_adapted_to(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from dainamo.engine import trainer as trainer_mod
    from test_trainer import TinyFamily, _images

    monkeypatch.setattr(trainer_mod, "get_family", lambda name: TinyFamily)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _images(str(tmp_path / "train"), [(200, 30, 30), (190, 40, 20), (60, 160, 60)])
    job = {"name": "t", "family": "tiny", "profile": {},
           "datasets": [{"path": str(tmp_path / "train"), "trigger": "", "repeats": 1, "resolution": 64}],
           "settings": {"steps": 30, "rank": 2, "alpha": 2, "resolution": 64, "seed": 1, "optimizer": "automagic3",
                        "learning_rate": 1e-3, "min_lr": 1e-4, "save_every": 0, "sample_every": 0}}
    (job_dir / "job.json").write_text(json.dumps(job))
    assert trainer_mod.Trainer(str(job_dir)).run() == "completed"
    out = load_file(str(job_dir / "output" / "t.safetensors"))
    assert any(v.abs().sum() > 0 for k, v in out.items() if "lora_B" in k)  # it trained
    lrs = [json.loads(line)["lr"] for line in (job_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(lrs) == 30 and min(lrs) >= 1e-4 * (1 - 1e-6)
    assert len(set(lrs)) > 1  # the adapted rate, not the setting
    assert os.path.exists(job_dir / "status.json")
