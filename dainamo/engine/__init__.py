"""Dainamo's training engine.

Importing it quiets transformers' notice that a model's optional kernel package (flash-linear-attention, causal_conv1d)
isn't installed, so its PyTorch reference code runs. For Qwen3.5, MOSS-Image's text encoder, that's its gated
delta-rule layers: they only run to encode captions and prompts, and fla 0.5 measured 15-20% faster at that on an
RTX 3090 (about 12 ms of 70 for a caption), not the "much slower" the notice suggests, so it isn't a dependency.
"""

import logging


class _KernelFallbackFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "is falling back to its reference PyTorch implementation" not in record.getMessage()


logging.getLogger("transformers.integrations.hub_kernels").addFilter(_KernelFallbackFilter())
