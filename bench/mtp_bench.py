#!/usr/bin/env python3
"""bench: spec-decode speed vs plain greedy on a real model.

Usage (a checkpoint with an MTP chain attached, e.g. one built by
single-gpu-llm-toolkit's mtp_head.py):

    python bench/mtp_bench.py --model ./checkpoints/model_with_mtp \
        --prompt "the quick brown fox" --max-new-tokens 256 --k 3

NOTE on loading: the checkpoint must be loaded by code that KNOWS the
chain — plain AutoModelForCausalLM.from_pretrained drops mtp_layers
weights as "unexpected keys" and the model arrives headless. Load with
the toolkit's loader (trust_remote_code + its modeling file) or any
custom code that preserves the mtp_layers keys.

Runs plain greedy and MTP speculative greedy over the same prompt,
reports wall time, tokens/s, the accept rate, and the analytic expected
tokens per cycle for that accept rate: E = (1 - r^(k+1)) / (1 - r) under
the geometric acceptance model. The measured tokens/cycle should track
that curve; a big gap means the chain's drafts are correlated in ways
the geometric model ignores (worth knowing, not a bug).

Works on CPU or GPU — speedup conclusions need the hardware the model
runs on; correctness conclusions come from the test suite, not this.
"""

import argparse
import time

import torch

from mtpspec import has_mtp, spec_generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="the quick brown fox")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available()
                             else "cpu")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True).to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if not has_mtp(model):
        raise SystemExit("this model has no MTP chain (mtp_layers) — nothing to bench")

    inputs = tok(args.prompt, return_tensors="pt").to(device)

    # ── plain greedy
    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.perf_counter()
    with torch.inference_mode():
        ref = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                             do_sample=False, num_beams=1)
    torch.cuda.synchronize() if device == "cuda" else None
    t_plain = time.perf_counter() - t0

    # ── speculative greedy
    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.perf_counter()
    with torch.inference_mode():
        spec_ids, stats = spec_generate(model, inputs["input_ids"],
                                        args.max_new_tokens, k=args.k)
    torch.cuda.synchronize() if device == "cuda" else None
    t_spec = time.perf_counter() - t0

    n = args.max_new_tokens
    r = stats["accepted"] / max(stats["drafted"], 1)
    k_eff = stats["k"]
    expected_per_cycle = ((1 - r ** (k_eff + 1)) / (1 - r)) if r < 1 else k_eff + 1

    print(f"\ndevice={device} dtype={args.dtype} tokens={n} k={k_eff}")
    print(f"plain greedy : {t_plain:7.2f}s  {n / t_plain:7.1f} tok/s")
    print(f"spec greedy  : {t_spec:7.2f}s  {n / t_spec:7.1f} tok/s")
    print(f"speedup      : {t_plain / t_spec:5.2f}x")
    print(f"accept rate  : {r:.1%}  ({stats['accepted']}/{stats['drafted']})")
    print(f"cycles       : {stats['cycles']}  measured tok/cycle "
          f"{stats['emitted'] / max(stats['cycles'], 1):.2f}  "
          f"geometric-model {expected_per_cycle:.2f}")
    print(f"greedy-exact : {spec_ids.tolist() == ref[0][inputs['input_ids'].shape[1]:].tolist()}")


if __name__ == "__main__":
    main()
