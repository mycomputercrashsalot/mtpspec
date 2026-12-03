"""Sampled speculative decoding (rejection sampling).

The greedy loop proves exactness; this extends the same verify-gated
structure to sampling. Per slot j the chain's depth output gives a
proposal distribution q_j (softmax of lm_head at temperature); the trunk
verify forward gives the target conditional p_j. A proposal x_j ~ q_j is
accepted with probability min(1, p_j(x_j)/q_j(x_j)); on the first
rejection the correction is resampled from norm(max(p_j - q_j, 0)).
Every accepted-or-resampled token is distributed exactly per the trunk,
so completions match sampling from the trunk directly at the same
temperature.

The chain's per-slot proposals are computed from the cached chain state
before the cycle's samples exist, so q_j does not depend on the earlier
samples within the cycle — a history-independent proposal, which the
sequential rejection identity handles fine: each slot's test uses the
q_j the token was actually drawn from.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .core import _call_depth, _crop_cache
from .resolve import resolve_embed, resolve_lm_head, resolve_mtp


def _probs(logits, temperature):
    """[B, V] or [1, 1, V] logits -> [V] probabilities at temperature."""
    v = logits.reshape(-1, logits.shape[-1])
    return F.softmax(v[0] / max(temperature, 1e-8), dim=-1)


def _sample(probs, generator):
    idx = torch.multinomial(probs, 1, generator=generator)
    return idx


def spec_generate_sampled(model, input_ids, max_new_tokens, k=None,
                          temperature=1.0, generator=None):
    """Sampled speculative decoding. Returns (generated_ids, stats).

    generated_ids: 1-D LongTensor of at most max_new_tokens tokens whose
    distribution matches sampling from the trunk at `temperature`.
    stats additionally carries `resampled`: corrections drawn from the
    residual distribution (i.e. draft rejections).
    """
    mtp, _norm = resolve_mtp(model)
    if mtp is None:
        raise ValueError("this model has no MTP head (no mtp_layers found)")
    depths = len(mtp)
    k = min(k if k else depths - 1, depths - 1)
    if k < 1:
        raise ValueError(
            "the MTP chain needs at least 2 depths to draft (module 0 only "
            "re-proposes the pending token); this model has " + str(depths))
    embed = resolve_embed(model)
    lm_head = resolve_lm_head(model)

    stats = {"cycles": 0, "drafted": 0, "accepted": 0, "emitted": 0,
             "resampled": 0, "depths": depths, "k": k}

    out_tokens = []

    with torch.no_grad():
        # ── prefill
        out = model(input_ids=input_ids, use_cache=True,
                    output_hidden_states=True, return_dict=True)
        cache = out.past_key_values
        L = input_ids.shape[1]
        pending_dist = _probs(out.logits[:, -1, :], temperature)
        pending = _sample(pending_dist, generator)

        # ── chain prefill (mirrors the greedy loop)
        chain_caches = [None] * depths
        h_batch = out.hidden_states[-1]
        emb_batch = embed(input_ids)
        draft_h = [None] * depths
        for i, mod in enumerate(mtp):
            h_batch, kv = _call_depth(mod, h_batch, emb_batch, chain_caches[i])
            chain_caches[i] = kv
            draft_h[i] = h_batch[:, -1:, :]

        stats["emitted"] = 1
        out_tokens.append(pending.item())

        while stats["emitted"] < max_new_tokens:
            # ── draft: sample from each depth's proposal distribution
            drafts = []
            draft_dists = []
            for i in range(1, k + 1):
                q = _probs(lm_head(draft_h[i]), temperature)
                draft_dists.append(q)
                drafts.append(_sample(q, generator))

            # ── verify: one trunk forward over [pending, drafts]
            feed = torch.cat([pending.unsqueeze(0)]
                             + [d.unsqueeze(0) for d in drafts], dim=1)
            out = model(input_ids=feed, past_key_values=cache, use_cache=True,
                        output_hidden_states=True, return_dict=True)
            # target conditionals: fed position j gives p(·|prefix, x_<=j)
            target_dists = [_probs(out.logits[:, j, :], temperature)
                            for j in range(k + 1)]

            # ── sequential acceptance
            m = 0
            while m < k:
                d = drafts[m]
                p_at_d = target_dists[m][d]
                q_at_d = draft_dists[m][d]
                if torch.rand(1, generator=generator).item() < min(
                        1.0, (p_at_d / q_at_d).item()):
                    m += 1
                else:
                    break

            if m < k:
                # rejected at slot m: resample from the residual
                residual = torch.clamp(target_dists[m] - draft_dists[m], min=0)
                total = residual.sum()
                if total > 0:
                    correction = _sample(residual / total, generator)
                    stats["resampled"] += 1
                else:
                    # q dominated p everywhere at this slot (can happen at
                    # low temperature): fall back to the target itself
                    correction = _sample(target_dists[m], generator)
            else:
                # all drafts accepted: bonus token from the last target
                correction = _sample(target_dists[k], generator)

            emitted = [d.item() for d in drafts[:m]] + [correction.item()]
            stats["cycles"] += 1
            stats["drafted"] += k
            stats["accepted"] += m
            stats["emitted"] += len(emitted)
            out_tokens.extend(emitted)

            # ── roll: crop trunk cache, ingest accepted positions
            new_L = L + m + 1
            _crop_cache(cache, new_L)
            h_new = out.hidden_states[-1][:, 0:m + 1, :]
            emb_new = embed(feed[:, 0:m + 1])
            for i, mod in enumerate(mtp):
                h_new, kv = _call_depth(mod, h_new, emb_new, chain_caches[i])
                chain_caches[i] = kv
                draft_h[i] = h_new[:, -1:, :]
            pending = correction
            L = new_L

    if len(out_tokens) > max_new_tokens:
        out_tokens = out_tokens[:max_new_tokens]
        stats["emitted"] = max_new_tokens
    return torch.tensor(out_tokens, dtype=torch.long), stats
