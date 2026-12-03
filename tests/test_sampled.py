"""Sampled mode: distribution match against plain trunk sampling.

Both samplers run with fixed seeds, so the comparison is deterministic —
no flakes, just bounds tuned with headroom around the measured distance
of a correct implementation.
"""

import torch

from mtpspec import spec_generate_sampled

from conftest import build_tiny_model_with_mtp

N_SAMPLES = 400


def _frequencies(model, prompt, sampler, n=N_SAMPLES):
    counts = {}
    for s in range(n):
        g = torch.Generator().manual_seed(5000 + s)
        ids, _ = sampler(model, prompt, 1, k=1, generator=g)
        t = ids[0].item()
        counts[t] = counts.get(t, 0) + 1
    return counts


def _plain_sample(model, prompt, max_new, k, generator):
    torch.manual_seed(generator.initial_seed())
    # top_k=0 / top_p=1.0: sample the FULL softmax, matching the spec
    # sampler — HF's default top_k=50 would truncate the distribution and
    # the comparison would measure truncation, not correctness
    out = model.generate(input_ids=prompt, max_new_tokens=max_new,
                         do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                         num_beams=1)
    return out[0][prompt.shape[1]:], None


def test_sampled_distribution_matches_trunk_sampling():
    model = build_tiny_model_with_mtp(depths=3, seed=0)
    prompt = torch.randint(0, 512, (1, 16))

    spec_counts = _frequencies(
        model, prompt,
        lambda m, p, n, k, generator: spec_generate_sampled(
            m, p, n, k=k, temperature=1.0, generator=generator))
    ref_counts = _frequencies(model, prompt, _plain_sample)

    tokens = sorted(set(spec_counts) | set(ref_counts))
    tv = 0.5 * sum(abs(spec_counts.get(t, 0) - ref_counts.get(t, 0))
                   for t in tokens) / N_SAMPLES
    # a correct rejection sampler draws from the same distribution; two
    # 400-sample empiricals of the same distribution sit well under this
    assert tv < 0.25, f"total variation {tv:.3f} too large"


def test_sampled_is_reproducible_with_seed():
    model = build_tiny_model_with_mtp(depths=3, seed=0)
    prompt = torch.randint(0, 512, (1, 12))
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    a, _ = spec_generate_sampled(model, prompt, 30, k=2, generator=g1)
    b, _ = spec_generate_sampled(model, prompt, 30, k=2, generator=g2)
    assert a.tolist() == b.tolist()


def test_sampled_accepts_and_emits():
    model = build_tiny_model_with_mtp(depths=3, seed=0)
    prompt = torch.randint(0, 512, (1, 12))
    g = torch.Generator().manual_seed(9)
    ids, stats = spec_generate_sampled(model, prompt, 40, k=2, generator=g)
    assert len(ids) == 40
    assert stats["emitted"] == 40
    assert stats["accepted"] + stats["resampled"] >= stats["cycles"]
