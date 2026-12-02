"""The verify-gated decode loop.

One function does everything: `spec_generate_cycles` is a generator that
runs draft/verify cycles and yields each cycle's proven tokens. Everything
else (`spec_generate`, `mtpspec.stream.spec_generate_stream`) is a thin
consumer of it.
"""

from __future__ import annotations

import torch

from .resolve import resolve_embed, resolve_lm_head, resolve_mtp


def spec_generate_cycles(model, input_ids, max_new_tokens, k=None):
    """Generator: run spec-decode cycles, yielding (emitted, stats) per cycle.

    `emitted` is the list of new token ids this cycle proved (the accepted
    drafts plus the correction; the bootstrap pending comes out as the
    first yield). `stats` is one live dict mutated in place — read it after
    the generator is exhausted.

    Contract on the MTP chain (the DeepSeek-V3-style layout): depth module
    j is callable as `m(h, token_emb) -> (h', kv)` where `h` is the trunk's
    final hidden state at one position, `token_emb` the embedding of the
    token at that position, and the module's output predicts the token
    `j+1` positions ahead of the anchor. The toolkit's modeling_custom and
    mtp_head build exactly this shape.

    Greedy exactness: every emitted token is the trunk's argmax or a draft
    that equaled it, so the output is token-for-token identical to plain
    greedy decoding. The head can only change SPEED, never the result.
    """
    mtp, _norm = resolve_mtp(model)
    if mtp is None:
        raise ValueError(
            "this model has no MTP head (no mtp_layers found) — spec decoding "
            "needs a checkpoint with an MTP chain attached")
    depths = len(mtp)
    k = min(k if k else depths, depths)
    if k < 1:
        raise ValueError("k must be >= 1")
    embed = resolve_embed(model)
    lm_head = resolve_lm_head(model)

    stats = {"cycles": 0, "drafted": 0, "accepted": 0, "emitted": 0,
             "depths": depths, "k": k}

    with torch.no_grad():
        # ── prefill: trunk over the prompt; everything anchors here
        out = model(input_ids=input_ids, use_cache=True,
                    output_hidden_states=True, return_dict=True)
        cache = out.past_key_values
        L = input_ids.shape[1]        # cache length == accepted prefix length
        pending = out.logits[:, -1, :].argmax(dim=-1)      # token for position L
        h_anchor = out.hidden_states[-1][:, -1:, :]        # [1,1,H] at position L-1
        last_anchor_tok = input_ids[:, -1:]                 # token at position L-1

        # the first pending is the only token no previous cycle emitted
        stats["emitted"] = 1
        yield [pending.item()], stats

        while stats["emitted"] < max_new_tokens:
            # ── draft: the chain at anchor position L-1. Depth module j's
            # output predicts shift j+1, so module j at the anchor proposes
            # x_{L+j}: module 0 proposes x_L (already known — pending),
            # module 1..k-1 propose x_{L+1}..x_{L+k}. Every depth pairs
            # with the SAME anchor embedding (the token at L-1), matching
            # the training-time pairing.
            drafts = []
            depth_h = h_anchor
            anchor_emb = embed(last_anchor_tok)             # [1,1,H]
            for i in range(1, k + 1):
                depth_h, _kv = mtp[i - 1](depth_h, anchor_emb)
                logits_i = lm_head(depth_h)                 # [1,1,V]
                drafts.append(logits_i[:, -1, :].argmax(dim=-1))

            # ── verify: one trunk forward over [pending, d_1..d_k]
            feed = torch.cat([pending.unsqueeze(0)]
                             + [d.unsqueeze(0) for d in drafts], dim=1)
            out = model(input_ids=feed, past_key_values=cache, use_cache=True,
                        output_hidden_states=True, return_dict=True)
            # fed position j holds the token at position L+j; its logits are
            # the distribution for x_{L+j+1}. t_1 comes from feeding pending;
            # t_{j+1} from feeding d_j.
            verify_argmax = out.logits[:, :, :].argmax(dim=-1)  # [1, k+1]

            m = 0
            while m < k and drafts[m].item() == verify_argmax[0, m].item():
                m += 1
            correction = verify_argmax[0, m:m + 1]          # t_{m+1}, always exists

            # ── emit: d_1..d_m + correction (m+1 tokens). the pending itself
            # was already emitted — by the previous cycle's correction (or by
            # the prefill bootstrap for the first one).
            emitted = [d.item() for d in drafts[:m]] + [correction.item()]
            stats["cycles"] += 1
            stats["drafted"] += k
            stats["accepted"] += m
            stats["emitted"] += len(emitted)
            yield emitted, stats

            # ── roll state forward
            # the cache now holds 0..L+k (it was fed pending + all k drafts).
            # accepted-and-fed: through position L+m (pending at L, d_1..d_m
            # at L+1..L+m) — crop the rejected tail. The correction sits at
            # position L+m+1: it is accepted but NOT fed, so it becomes the
            # new pending. the new anchor is the last fed position L+m:
            # hidden from fed index m, token = feed[:, m].
            new_L = L + m + 1
            cache.crop(new_L)
            pending = correction
            h_anchor = out.hidden_states[-1][:, m:m + 1, :]
            last_anchor_tok = feed[:, m:m + 1]
            L = new_L


def spec_generate(model, input_ids, max_new_tokens, k=None):
    """Greedy speculative decoding. Returns (generated_ids, stats).

    generated_ids: 1-D LongTensor of at most max_new_tokens tokens, exactly
    what plain greedy decoding would emit.
    stats: dict with cycles, drafted, accepted, emitted, depths, k.
    """
    out_tokens = []
    stats = None
    for emitted, stats in spec_generate_cycles(model, input_ids, max_new_tokens, k):
        out_tokens.extend(emitted)
    if len(out_tokens) > max_new_tokens:
        out_tokens = out_tokens[:max_new_tokens]
        stats["emitted"] = max_new_tokens
    return torch.tensor(out_tokens, dtype=torch.long), stats
