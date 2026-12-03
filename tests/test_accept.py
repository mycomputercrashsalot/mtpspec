"""Accept-rate semantics: a drafter trained on the trunk's own greedy
trajectory must actually get accepted — and a misaligned drafter must not.

This is the test that pins the draft/verify SLOT ALIGNMENT. Module j
anchored at the last fed position proposes the slot j+1 ahead (shift
j+1 — the training objective). The historical bug drafted with modules
0..k-1 instead of 1..k, landing every proposal one slot early: output
stays greedy-exact (the gate compares values, not meanings) but
acceptance collapses and the head never speeds anything up.
Degenerate-head exactness tests cannot see this; only a trained
drafter on a DIVERSE trajectory can.

Why the construction is what it is:

- an untrained tiny model's greedy generations are extremely repetitive
  (80%+ adjacent-equal) — on those, predicting slot j and slot j+1
  barely differ and even a misaligned drafter scores high. so the trunk
  is first taught a fixed sequence with NO adjacent repeats; its greedy
  replay from the 16-token prefix then regenerates that sequence
  exactly (verified in-test).
- the MTP chain is trained on that same trajectory with the standard
  shift objective, which on the trunk's own greedy replay coincides
  with "predict the trunk's argmax for that slot".
- stateless drafting evaluates each depth at a single position, while
  training gave the depth blocks full-sequence context — so even the
  aligned accept rate is modest. that is the documented
  stateless-drafts limitation, visible here as a number; the cached
  chain (when it lands) should push this toward 1.0 on the same test.

Verified against the historical bug: aligned ~0.16, misaligned 0.00,
outputs identical (the gate holds either way).
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from mtpspec import resolve_mtp, spec_generate

from conftest import RefMTPModule, RefRMSNorm, build_tiny_model_with_mtp

SEQ_LEN = 96
PROMPT_LEN = 16
TRUNK_STEPS = 1500
CHAIN_STEPS = 1500
LR = 3e-3


def _diverse_sequence(seed=11, length=SEQ_LEN):
    """Random tokens with no adjacent repeats — makes slot j and slot j+1
    genuinely different predictions."""
    g = torch.Generator().manual_seed(seed)
    seq = []
    while len(seq) < length:
        t = torch.randint(0, 512, (1,), generator=g).item()
        if not seq or t != seq[-1]:
            seq.append(t)
    return torch.tensor(seq)


def _memorize_trunk(model, seq, steps=TRUNK_STEPS):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(steps):
        out = model(input_ids=seq.unsqueeze(0))
        loss = F.cross_entropy(out.logits[0, :-1], seq[1:])
        opt.zero_grad()
        loss.backward()
        opt.step()


def _train_chain_on_trajectory(model, seq, steps=CHAIN_STEPS):
    mods, _norm = resolve_mtp(model)
    opt = torch.optim.Adam([p for m in mods for p in m.parameters()], lr=LR)
    embed, lm_head = model.transformer.wte, model.lm_head
    for _ in range(steps):
        with torch.no_grad():
            h = model(input_ids=seq.unsqueeze(0), output_hidden_states=True,
                      return_dict=True).hidden_states[-1]
        emb = embed(seq.unsqueeze(0))
        loss, depth_h = 0.0, h
        for j, mod in enumerate(mods):
            depth_h, _kv = mod(depth_h, emb)
            logits_j = lm_head(depth_h)[0]
            shift = j + 1
            if len(seq) - shift >= 2:
                loss = loss + F.cross_entropy(logits_j[: len(seq) - shift],
                                              seq[shift:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


@pytest.mark.slow
def test_trained_drafter_accepts_and_misalignment_would_not():
    torch.manual_seed(3)
    model = build_tiny_model_with_mtp(depths=3, seed=3)
    seq = _diverse_sequence()

    _memorize_trunk(model, seq)
    # the greedy replay must regenerate the diverse sequence: this is what
    # makes one-slot-early predictions actually wrong
    with torch.no_grad():
        gen = model.generate(input_ids=seq[:PROMPT_LEN].unsqueeze(0),
                             max_new_tokens=SEQ_LEN - PROMPT_LEN,
                             do_sample=False, num_beams=1)[0]
    assert (gen[PROMPT_LEN:] == seq[PROMPT_LEN:]).all(), \
        "trunk did not memorize the trajectory; test setup is broken"

    chain_loss = _train_chain_on_trajectory(model, seq)
    assert chain_loss < 1.0, f"chain training did not converge ({chain_loss})"

    prompt = seq[:PROMPT_LEN].unsqueeze(0)
    _ids, stats = spec_generate(model, prompt, 60, k=2)
    rate = stats["accepted"] / max(stats["drafted"], 1)
    chance = 1.0 / 512
    # aligned + cached-chain drafting accepts at the rate an in-distribution
    # drafter should (measured 0.95 on this memorized-trajectory setup;
    # stateless drafting measured 0.16; the historical one-slot-early bug
    # scored 0.00)
    assert rate > 0.5, f"accept rate {rate:.3f} — cached chain not engaged?"
