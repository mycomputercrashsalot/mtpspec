"""Benchmark harness for MTP speculative decode.

Two modes:

* **synthetic** (default, no checkpoint needed) — a tiny GPT-2 with an
  attached random MTP chain (`mtpspec.synth`). The drafts are useless, so
  absolute speedup says nothing; what it *does* measure is the plumbing:
  per-depth overhead, verify-gate cost, and how tok/s and accept rate move
  as the draft depth k changes on your hardware.
* **--model** — a real checkpoint with an MTP chain attached (loaded with
  `trust_remote_code` so the chain survives). This is where the numbers
  that matter come from.

Both sweep k from 1 to the chain depth minus 1 (a chain of D depths drafts
at most D-1: module 0 re-proposes the pending token), report wall time,
tokens/s, accept rate, measured tokens/cycle against the geometric model
E = (1 - r^(k+1)) / (1 - r), and peak memory. Memory reporting is exact on
CUDA, a process-lifetime high-water mark on CPU, and unavailable on MPS.

Run: `python -m mtpspec.bench [--model PATH] [--klist 1,2,3] [--device ...]`
"""

import argparse
import resource
import time

import torch

from . import has_mtp, spec_generate
from .resolve import resolve_mtp
from .synth import build_tiny_model_with_mtp


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _peak_reset(device):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device == "cpu":
        # process-lifetime high-water mark: coarse, never resets, but
        # monotone growth between runs is still informative
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10
    return None  # mps: no public allocator stats


def bench_k(model, input_ids, max_new_tokens, k, device, repeats=3):
    """Time one k value; returns a result row dict."""
    # warmup (compiles caches, allocates kv)
    with torch.inference_mode():
        spec_generate(model, input_ids, max_new_tokens=min(16, max_new_tokens), k=k)
    _sync(device)

    best = None
    for _ in range(repeats):
        _peak_reset(device)
        _sync(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            spec_ids, stats = spec_generate(model, input_ids, max_new_tokens, k=k)
        _sync(device)
        wall = time.perf_counter() - t0
        if best is None or wall < best[0]:
            best = (wall, spec_ids, stats)

    wall, spec_ids, stats = best
    n = max_new_tokens
    r = stats["accepted"] / max(stats["drafted"], 1)
    k_eff = stats["k"]
    geo = ((1 - r ** (k_eff + 1)) / (1 - r)) if r < 1 else float(k_eff + 1)
    return {
        "k": k_eff,
        "wall_s": wall,
        "tok_s": n / wall,
        "accept_rate": r,
        "cycles": stats["cycles"],
        "tok_per_cycle": stats["emitted"] / max(stats["cycles"], 1),
        "geometric_model": geo,
        "peak_mb": _peak_mb(device),
    }


def bench_baseline(model, input_ids, max_new_tokens, device, repeats=3):
    """Plain greedy without drafting — the speedup denominator."""
    best = None
    for _ in range(repeats):
        _peak_reset(device)
        _sync(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**input_ids, max_new_tokens=max_new_tokens,
                                 do_sample=False, num_beams=1)
        _sync(device)
        wall = time.perf_counter() - t0
        if best is None or wall < best[0]:
            best = (wall, out)
    wall, _ = best
    return {"k": 0, "wall_s": wall, "tok_s": max_new_tokens / wall,
            "accept_rate": None, "cycles": None, "tok_per_cycle": None,
            "geometric_model": None, "peak_mb": _peak_mb(device)}


def load_model(path, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, trust_remote_code=True).to(device).eval()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if not has_mtp(model):
        raise SystemExit("this model has no MTP chain (mtp_layers) — nothing to bench")
    return model, tok


def format_markdown(device, dtype_name, rows, n_tokens, greedy_exact):
    lines = [
        f"device={device} dtype={dtype_name} tokens={n_tokens}",
        "",
        "| k | wall s | tok/s | accept | tok/cycle | geometric | peak MB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        acc = "-" if r["accept_rate"] is None else f"{r['accept_rate']:.1%}"
        tpc = "-" if r["tok_per_cycle"] is None else f"{r['tok_per_cycle']:.2f}"
        geo = "-" if r["geometric_model"] is None else f"{r['geometric_model']:.2f}"
        mem = "-" if r["peak_mb"] is None else f"{r['peak_mb']:.0f}"
        label = "plain" if r["k"] == 0 else f"k={r['k']}"
        lines.append(f"| {label} | {r['wall_s']:.3f} | {r['tok_s']:.1f} | "
                     f"{acc} | {tpc} | {geo} | {mem} |")
    if greedy_exact is not None:
        lines.append("")
        lines.append(f"greedy-exact vs plain: {greedy_exact}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mtpspec.bench",
        description="MTP speculative-decode benchmark (synthetic model or --model)")
    ap.add_argument("--model", default=None,
                    help="checkpoint with an mtp chain (omit for the synthetic model)")
    ap.add_argument("--prompt", default="the quick brown fox jumps over")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--klist", default=None,
                    help="comma-separated draft depths, e.g. 1,2,3 (default: 1..D-1)")
    ap.add_argument("--device", default=None,
                    help="cuda | mps | cpu (default: best available)")
    ap.add_argument("--dtype", default="float32",
                    choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--repeats", type=int, default=3,
                    help="timing repeats per k (best of N is reported)")
    ap.add_argument("--depths", type=int, default=3,
                    help="synthetic chain depth (synthetic mode only)")
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available()
                             else "cpu")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]

    if args.model:
        model, tok = load_model(args.model, device, dtype)
        input_ids = tok(args.prompt, return_tensors="pt").to(device)["input_ids"]
        depths = len(resolve_mtp(model)[0])
    else:
        model = build_tiny_model_with_mtp(depths=args.depths).to(device).eval()
        # the synthetic vocab is 512 — a real tokenizer's ids overflow it.
        # a fixed id sequence stands in for the prompt (drafts are random
        # here anyway, so the ids only need to be in range and varied).
        g = torch.Generator().manual_seed(7)
        input_ids = torch.randint(0, 512, (1, 8), generator=g).to(device)
        depths = len(resolve_mtp(model)[0])

    if args.klist:
        k_values = [int(k) for k in args.klist.split(",") if int(k) > 0]
    else:
        k_values = list(range(1, depths)) or [1]

    rows = [bench_baseline(model, {"input_ids": input_ids},
                           args.max_new_tokens, device, repeats=args.repeats)]
    greedy_ref = None
    greedy_exact = None
    for k in k_values:
        k = min(k, depths - 1) if depths > 1 else 1
        row = bench_k(model, input_ids, args.max_new_tokens, k, device,
                      repeats=args.repeats)
        rows.append(row)
        if greedy_ref is None:
            with torch.inference_mode():
                greedy_ref = model.generate(
                    **{"input_ids": input_ids},
                    max_new_tokens=args.max_new_tokens, do_sample=False,
                    num_beams=1)[0][input_ids.shape[1]:].tolist()
        with torch.inference_mode():
            spec_ids, stats = spec_generate(model, input_ids,
                                            args.max_new_tokens, k=k)
        greedy_exact = (spec_ids.tolist() == greedy_ref)

    print(format_markdown(device, args.dtype, rows, args.max_new_tokens,
                          greedy_exact))
    if not args.model:
        print("\n(synthetic model: drafts are random — accept-rate and speedup "
              "numbers measure the plumbing, not draft quality)")


if __name__ == "__main__":
    main()
