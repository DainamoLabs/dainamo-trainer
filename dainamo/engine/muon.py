"""Muon: momentum whose update for each weight matrix is orthogonalised (Jordan et al., 2024, "Muon: An optimizer for
hidden layers in neural networks"), as ``torch.optim.Muon`` (PyTorch 2.9) does it, for the torch Dainamo runs on.

Each step, a matrix's momentum buffer takes the gradient (``buf = momentum * buf + (1 - momentum) * grad``), the
update is the buffer (or with Nesterov, the gradient moved toward it by ``momentum``), and a quintic Newton-Schulz
iteration replaces the update with its nearest semi-orthogonal matrix, in bf16. The step is scaled by ``adjust_lr``:
"match_rms_adamw" (Moonlight, Liu et al., 2025: ``0.2 * sqrt(max(rows, cols))``) makes the update's RMS that of a
typical AdamW step, so AdamW's learning rates carry over; "original" is Keller Jordan's ``sqrt(max(1, rows / cols))``.
Weight decay is decoupled. Matrices of the same shape are orthogonalised together, in one batched matmul: a LoRA has
hundreds of small ones. Anything that isn't a matrix steps with AdamW, as Muon is meant to be paired.

MOSS-Image was pretrained with Muon (its technical report), which is why it's offered: a model may finetune best with
the optimizer it was trained with.
"""

from __future__ import annotations

import math

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)  # the quintic's coefficients, tuned for a fast rise of small singular values
ADJUST_LR = ("match_rms_adamw", "original")


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """The nearest semi-orthogonal matrix to each of ``g`` (..., rows, cols), approximately (its singular values end
    up roughly between 0.7 and 1.2, which Muon doesn't mind), by ``steps`` Newton-Schulz iterations in bf16."""
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:  # iterate on the wide side: X X^T is the smaller product
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)  # spectral norm at most 1
    a, b, c = NS_COEFFS
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if tall else x


def lr_scale(rows: int, cols: int, adjust_lr: str) -> float:
    if adjust_lr == "original":
        return math.sqrt(max(1.0, rows / cols))
    return 0.2 * math.sqrt(max(rows, cols))


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.0, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, adjust_lr: str = "match_rms_adamw",
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        if lr <= 0 or not 0 <= momentum < 1 or ns_steps < 1 or adjust_lr not in ADJUST_LR:
            raise ValueError(f"Invalid Muon settings: lr={lr}, momentum={momentum}, ns_steps={ns_steps}, "
                             f"adjust_lr={adjust_lr!r}")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, adjust_lr=adjust_lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
            same_shape: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    self._adamw(p, group)
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                grad = p.grad.to(buf.dtype)
                buf.lerp_(grad, 1 - mom)
                update = grad.lerp(buf, mom) if group["nesterov"] else buf
                same_shape.setdefault((tuple(p.shape), p.device), []).append((p, update))
            for (shape, _), pairs in same_shape.items():
                ortho = orthogonalize(torch.stack([u for _, u in pairs]), group["ns_steps"])
                step = lr * lr_scale(*shape, group["adjust_lr"])
                for (p, _), o in zip(pairs, ortho):
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(o.to(p.dtype), alpha=-step)
        return loss

    def _adamw(self, p: torch.Tensor, group: dict):
        state = self.state[p]
        if "step" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        state["step"] += 1
        b1, b2 = group["betas"]
        m, v = state["exp_avg"], state["exp_avg_sq"]
        grad = p.grad.to(m.dtype)
        m.lerp_(grad, 1 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
        t = state["step"]
        denom = (v / (1 - b2 ** t)).sqrt_().add_(group["eps"])
        if group["weight_decay"]:
            p.mul_(1 - group["lr"] * group["weight_decay"])
        p.addcdiv_(m.to(p.dtype), denom.to(p.dtype), value=-group["lr"] / (1 - b1 ** t))
