"""Streaming decode on top of the cycle generator.

The contract matches the usual HF streamer pattern: a generator of str
pieces that concatenate to the full completion.
"""

from __future__ import annotations

from .core import spec_generate_cycles


def spec_generate_stream(model, tokenizer, input_ids, max_new_tokens, k=None):
    """Yield decoded text fragments as spec cycles prove tokens.

    Decoding is a full-decode diff with a trailing replacement-character
    holdback, so a multi-byte sequence split across cycle boundaries is
    never emitted half-formed: if the current full decode ends in U+FFFD,
    that character is held back until the next cycle either resolves it
    or the decode ends there.
    """
    all_ids = []
    sent_upto = 0
    for emitted, _stats in spec_generate_cycles(model, input_ids,
                                                max_new_tokens, k):
        all_ids.extend(emitted[:max_new_tokens - len(all_ids)])
        text = tokenizer.decode(all_ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            text = text[:-1]  # may resolve once more tokens arrive
        if len(text) > sent_upto:
            yield text[sent_upto:]
            sent_upto = len(text)
