"""Tests for the bench harness: structure, k handling, table format.

The synthetic model's drafts are random, so these tests assert plumbing
facts (rows, clamping, exactness, table shape) — not performance.
"""

from mtpspec.bench import bench_baseline, bench_k, format_markdown
from mtpspec.resolve import resolve_mtp
from mtpspec.synth import build_tiny_model_with_mtp

import pytest
import torch


@pytest.fixture(scope="module")
def model():
    return build_tiny_model_with_mtp(depths=3, seed=0)


def test_bench_rows_structure(model):
    depths = len(resolve_mtp(model)[0])
    assert depths == 3
    ids = torch.randint(0, 512, (1, 8))
    base = bench_baseline(model, {"input_ids": ids}, 16, "cpu", repeats=1)
    assert base["k"] == 0 and base["accept_rate"] is None
    assert base["tok_s"] > 0

    row = bench_k(model, ids, 16, 1, "cpu", repeats=1)
    assert row["k"] == 1
    assert 0.0 <= row["accept_rate"] <= 1.0
    assert row["tok_per_cycle"] >= 1.0  # verify gate: at least the pending token
    assert row["geometric_model"] > 0


def test_bench_k_clamped_to_chain(model):
    # k beyond the usable chain depth clamps to depths-1 (=2 here)
    ids = torch.randint(0, 512, (1, 8))
    row = bench_k(model, ids, 8, 99, "cpu", repeats=1)
    assert row["k"] == 2


def test_bench_greedy_exact(model):
    # the verify gate: speculative output is identical to plain greedy
    ids = torch.randint(0, 512, (1, 8))
    with torch.inference_mode():
        plain = model.generate(**{"input_ids": ids}, max_new_tokens=16,
                               do_sample=False, num_beams=1)[0][ids.shape[1]:].tolist()
        _, stats = None, None
        from mtpspec import spec_generate
        spec_ids, _ = spec_generate(model, ids, 16, k=2)
    assert spec_ids.tolist() == plain


def test_format_markdown_shape(model):
    ids = torch.randint(0, 512, (1, 8))
    rows = [bench_baseline(model, {"input_ids": ids}, 8, "cpu", repeats=1),
            bench_k(model, ids, 8, 1, "cpu", repeats=1)]
    table = format_markdown("cpu", "float32", rows, 8, True)
    lines = table.splitlines()
    assert lines[0].startswith("device=cpu")
    assert "| k |" in lines[2] and "|---|" in lines[3]
    assert any("| plain |" in ln for ln in lines)
    assert any("| k=1 |" in ln for ln in lines)
    assert "greedy-exact vs plain: True" in lines[-1]
