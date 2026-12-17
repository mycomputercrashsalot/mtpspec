"""mtpspec — greedy-exact speculative decoding off a model's own MTP head.

An MTP (multi-token prediction) head — the DeepSeek-V3-style chain some
checkpoints and trainers attach as `model.mtp_layers` — predicts several
tokens ahead from the trunk's hidden state at one position. That is
exactly a drafter for speculative decoding: no separate draft model, no
extra weights to serve.

The loop drafts k proposals from the chain, runs ONE trunk forward over
[pending, drafts], and accepts the longest prefix that matches the trunk's
argmax. Greedy output is token-for-token identical to plain greedy
decoding — the head can only change SPEED, never the result.

Core dependency is torch alone; transformers is only needed if you load
models with it (and for the test suite).
"""

from .core import spec_generate, spec_generate_cycles
from .resolve import has_mtp, resolve_embed, resolve_lm_head, resolve_mtp
from .sampled import spec_generate_sampled
from .stream import spec_generate_stream
from .synth import build_tiny_model_with_mtp

__version__ = "0.1.1"

__all__ = [
    "has_mtp",
    "resolve_mtp",
    "resolve_embed",
    "resolve_lm_head",
    "spec_generate",
    "spec_generate_cycles",
    "spec_generate_stream",
    "spec_generate_sampled",
    "build_tiny_model_with_mtp",
]
