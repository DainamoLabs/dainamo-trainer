"""Muon (``engine.muon``): the Newton-Schulz orthogonalisation, a step against a plain per-matrix reference of
``torch.optim.Muon``'s update, same-shape matrices batched giving the same steps, AdamW for what isn't a matrix, its
saved state, and a LoRA learning with it.

    .venv/bin/python -m pytest tests/test_muon.py -v
"""

import copy
import math

import pytest
import torch
import torch.nn as nn

from dainamo.engine.lora import LoRANetwork
from dainamo.engine.muon import Muon, lr_scale, orthogonalize


def test_orthogonalize_flattens_the_singular_values_of_wide_and_tall_matrices():
    torch.manual_seed(0)
    for shape in ((32, 300), (300, 32), (64, 64)):
        k = min(shape)
        u, _ = torch.linalg.qr(torch.randn(shape[0], k))
        v, _ = torch.linalg.qr(torch.randn(shape[1], k))
        g = u @ torch.diag(torch.logspace(-2, 1, k)) @ v.T  # singular values spread 1000x
        sv = torch.linalg.svdvals(orthogonalize(g).float())
        # under 6x after: 5 steps don't lift the very smallest all the way to 1, nor does Muon need them to
        assert sv.max() < 1.3 and sv.max() / sv.min() < 6, (shape, sv.min(), sv.max())
        assert orthogonalize(g).shape == g.shape


def test_orthogonalize_batches_matrices_as_one_at_a_time():
    torch.manual_seed(1)
    g = torch.randn(5, 16, 48)
    batched = orthogonalize(g)
    for i in range(5):
        assert torch.allclose(batched[i].float(), orthogonalize(g[i]).float(), atol=2e-2)


def _reference_step(p, grad, buf, lr, wd, momentum, nesterov=True):
    """torch.optim.Muon's update for one matrix (PyTorch 2.9, adjust_lr_fn="match_rms_adamw")."""
    buf.lerp_(grad, 1 - momentum)
    update = grad.lerp(buf, momentum) if nesterov else buf
    o = orthogonalize(update)
    p.mul_(1 - lr * wd)
    p.add_(o.to(p.dtype), alpha=-lr * 0.2 * math.sqrt(max(p.shape)))


def test_steps_match_the_reference_update_with_momentum_and_weight_decay():
    torch.manual_seed(2)
    ws = [torch.randn(24, 8, requires_grad=True), torch.randn(24, 8, requires_grad=True),
          torch.randn(8, 40, requires_grad=True)]
    ref = [w.detach().clone() for w in ws]
    bufs = [torch.zeros_like(w) for w in ref]
    opt = Muon(ws, lr=0.01, weight_decay=0.1, momentum=0.9)
    for step in range(4):
        grads = [torch.randn_like(w) for w in ws]
        for w, g in zip(ws, grads):
            w.grad = g.clone()
        opt.step()
        for r, g, b in zip(ref, grads, bufs):
            _reference_step(r, g, b, 0.01, 0.1, 0.9)
        for w, r in zip(ws, ref):
            assert torch.allclose(w.detach(), r, atol=1e-5), step


def test_lr_scales():
    assert lr_scale(3072, 32, "match_rms_adamw") == pytest.approx(0.2 * math.sqrt(3072))
    assert lr_scale(32, 3072, "original") == 1.0 and lr_scale(3072, 32, "original") == pytest.approx(math.sqrt(96))
    with pytest.raises(ValueError):
        Muon([torch.zeros(2, 2, requires_grad=True)], adjust_lr="nope")


def test_what_isnt_a_matrix_steps_with_adamw():
    torch.manual_seed(3)
    b = torch.randn(10, requires_grad=True)
    ref = b.detach().clone().requires_grad_(True)
    ours, adamw = Muon([b], lr=0.01, weight_decay=0.1), torch.optim.AdamW([ref], lr=0.01, weight_decay=0.1)
    for _ in range(3):
        g = torch.randn(10)
        b.grad, ref.grad = g.clone(), g.clone()
        ours.step()
        adamw.step()
    assert torch.allclose(b, ref, atol=1e-6)


def test_its_state_saves_and_carries_on_exactly():
    torch.manual_seed(4)
    w = torch.randn(12, 6, requires_grad=True)
    opt = Muon([w], lr=0.02)
    w.grad = torch.randn(12, 6)
    opt.step()
    saved, at = copy.deepcopy(opt.state_dict()), w.detach().clone()  # (state_dict holds the live tensors)
    g = torch.randn(12, 6)
    w.grad = g.clone()
    opt.step()
    after = w.detach().clone()

    w2 = at.clone().requires_grad_(True)
    again = Muon([w2], lr=0.02)
    again.load_state_dict(saved)
    w2.grad = g.clone()
    again.step()
    assert torch.equal(w2.detach(), after)


def test_a_lora_learns_with_it():
    """A LoRA on a frozen Linear fitting a low-rank change of the layer. Its steps are sized like AdamW's once AdamW
    has settled (RMS about 0.2 lr), so early on, as here, it moves more slowly than AdamW at the same rate."""
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(64, 64)).requires_grad_(False)
    target = nn.Linear(64, 64)
    target.load_state_dict(model[0].state_dict())
    with torch.no_grad():
        target.weight += 0.3 * torch.randn(64, 2) @ torch.randn(2, 64) / 8
    net = LoRANetwork(model, ["0"], rank=4, alpha=4)
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = Muon(params, lr=1e-2)
    x = torch.randn(256, 64)

    def loss():
        return (model(x) - target(x).detach()).square().mean()

    first = loss().item()
    for _ in range(300):
        opt.zero_grad()
        l = loss()
        l.backward()
        opt.step()
    assert loss().item() < 0.01 * first


def test_jobs_take_muon_for_an_adapter_but_not_a_finetune():
    from fastapi import HTTPException
    from dainamo.engine import memory
    from dainamo.server.validation import check_settings
    base = {"steps": 10, "rank": 8, "alpha": 8, "learning_rate": 1e-4, "batch_size": 1, "resolution": 384}
    assert check_settings({**base, "optimizer": "muon"}, 16)["optimizer"] == "muon"
    with pytest.raises(HTTPException, match="finetune"):
        check_settings({**base, "optimizer": "muon", "finetune_enabled": True}, 16)
    assert memory.OPTIMIZER_BYTES["muon"] == 4  # its fp32 momentum
    # the clean-end share reaches check_settings with the family's modes
    s = check_settings({**base, "timestep_sampling": "pretrain", "clean_share": 40}, 16, clean_share_modes=["pretrain"])
    assert s["clean_share"] == 40
    assert check_settings({**base, "clean_share": 40}, 16)["clean_share"] == 0  # a family without one
