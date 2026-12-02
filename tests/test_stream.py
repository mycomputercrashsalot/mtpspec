"""Stream + cycles consumers: the pieces must reassemble to the whole.
"""

import torch

from mtpspec import spec_generate, spec_generate_cycles, spec_generate_stream


class _StubTok:
    """decode() maps ids to distinct single characters — good enough to
    prove reassembly without a real tokenizer's vocab."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids)


def test_stream_pieces_concatenate_to_full_decode(tiny_model):
    prompt = torch.randint(0, 512, (1, 10))
    ids, _ = spec_generate(tiny_model, prompt, 20, k=2)
    tok = _StubTok()
    pieces = list(spec_generate_stream(tiny_model, tok, prompt, 20, k=2))
    assert "".join(pieces) == tok.decode(ids.tolist())


def test_cycles_sum_equals_spec_generate(tiny_model):
    prompt = torch.randint(0, 512, (1, 12))
    ids, _ = spec_generate(tiny_model, prompt, 25, k=3)
    collected, stats = [], None
    for emitted, stats in spec_generate_cycles(tiny_model, prompt, 25, k=3):
        collected.extend(emitted)
    assert collected[:25] == ids.tolist()
    assert stats["emitted"] >= 25
