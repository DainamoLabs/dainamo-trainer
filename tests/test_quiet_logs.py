"""transformers' notice that an optional kernel package isn't installed is quieted (``dainamo.engine``); its other
warnings aren't.

    .venv/bin/python -m pytest tests/test_quiet_logs.py -v
"""

import logging

import pytest
import torch


def test_kernel_fallback_notices_are_quiet_and_other_warnings_arent():
    import dainamo.engine  # noqa: F401
    from transformers.integrations import hub_kernels  # noqa: F401  (the logger is transformers')
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    logger = logging.getLogger("transformers.integrations.hub_kernels")
    seen = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())
    logger.addHandler(handler)  # transformers' loggers don't propagate to the root's handlers
    try:
        q = k = torch.randn(1, 8, 2, 16)
        v = torch.randn(1, 8, 2, 16)
        g, beta = -torch.rand(1, 8, 2), torch.rand(1, 8, 2)
        qwen.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, chunk_size=4)  # the reference: no fla here
        # as transformers words it (its own call warns once a process, so may have already)
        logger.warning("`causal_conv1d_fn` is falling back to its reference PyTorch implementation because "
                       "`causal_conv1d` is not installed. This is correct but much slower; install `causal_conv1d` "
                       "for the optimized kernel.")
        logger.warning("something else")
    finally:
        logger.removeHandler(handler)
    assert seen == ["something else"]


if __name__ == "__main__":
    pytest.main([__file__])
