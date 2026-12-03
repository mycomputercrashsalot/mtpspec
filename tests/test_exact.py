"""Greedy-exactness: spec output must equal plain model.generate, always.

These run on CPU with tiny models. They prove the verify gate, not speed:
a random head (accepts nothing) and a degenerate head (eh_proj zeroed so
every depth sees the same input) must both still produce greedy-exact
output — the strongest form of the "the head can only change SPEED" claim.
"""

import pytest
import torch

from mtpspec import has_mtp, spec_generate


def _greedy_reference(model, input_ids, max_new_tokens):
    return model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
    )[0, input_ids.shape[1]:]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_random_head_is_greedy_exact(tiny_model, k):
    model = tiny_model
    assert has_mtp(model)
    prompt = torch.randint(0, 512, (1, 10))
    spec_ids, stats = spec_generate(model, prompt, 40, k=k)
    ref = _greedy_reference(model, prompt, 40)
    assert spec_ids.tolist() == ref.tolist()
    # stats sanity: every cycle drafts the effective k (module 0 re-proposes
    # the pending, so a 3-depth chain drafts at most 2 usable tokens)
    eff_k = min(k, 3 - 1)
    assert stats["k"] == eff_k
    assert stats["emitted"] == 40
    assert stats["drafted"] == stats["cycles"] * eff_k
    assert stats["accepted"] <= stats["drafted"]


@pytest.mark.parametrize("k", [1, 3])
def test_degenerate_head_is_greedy_exact(zeroed_model, k):
    model = zeroed_model
    prompt = torch.randint(0, 512, (1, 12))
    spec_ids, stats = spec_generate(model, prompt, 30, k=k)
    ref = _greedy_reference(model, prompt, 30)
    assert spec_ids.tolist() == ref.tolist()


def test_max_new_tokens_is_respected(tiny_model):
    prompt = torch.randint(0, 512, (1, 8))
    spec_ids, stats = spec_generate(tiny_model, prompt, 17, k=3)
    assert len(spec_ids) == 17
    assert stats["emitted"] == 17


def test_no_mtp_head_raises_cleanly():
    from transformers import GPT2Config, GPT2LMHeadModel
    cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=16, n_layer=1, n_head=2)
    plain = GPT2LMHeadModel(cfg)
    assert not has_mtp(plain)
    with pytest.raises(ValueError, match="no MTP head"):
        spec_generate(plain, torch.zeros(1, 4, dtype=torch.long), 5)
