"""The verify-gated decode loop.

One function does everything: `spec_generate_cycles` is a generator that
runs draft/verify cycles and yields each cycle's proven tokens. Everything
else (`spec_generate`, `mtpspec.stream.spec_generate_stream`) is a thin
consumer of it.
"""

from __future__ import annotations

import torch

from .resolve import resolve_embed, resolve_lm_head, resolve_mtp


def _crop_cache(cache, new_len):
    """Crop a transformers DynamicCache to an absolute length.

    Older transformers took the final absolute size (crop(new_len));
    newer releases flipped the semantics to crop(-n) meaning "remove n
    tokens from the end" and raise on positive values. Try the legacy
    form, fall back to the removal form.
    """
    try:
        cache.crop(new_len)
    except ValueError:
        cache.crop(-(cache.get_seq_length() - new_len))


def _call_depth(mod, h, token_emb, past_key_value=None):
    """Call one MTP depth module with the package's chain contract.

    Preferred signature: mod(h, token_emb, past_key_value=kv) -> (h', kv).
    Modules with the older two-argument signature still work — they are
    simply drafted statelessly (no cross-cycle context; exactness is never
    affected, only the accept rate).
    """
    try:
        return mod(h, token_emb, past_key_value=past_key_value)
    except TypeError:
        return mod(h, token_emb)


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
    # Draft slots are x_{L+1}..x_{L+k}. Module j anchored at the last fed
    # position L-1 predicts x_{L+j} (shift j+1 — the training objective in
    # shift_labels), so module 0's proposal is the pending itself (already
    # decided) and the USABLE proposals for those slots come from modules
    # 1..k. A head shallower than 2 depths cannot draft anything the trunk
    # has not already decided.
    k = min(k if k else depths - 1, depths - 1)
    if k < 1:
        raise ValueError(
            "the MTP chain needs at least 2 depths to draft (module 0 only "
            "re-proposes the pending token); this model has " + str(depths))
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

        # ── chain prefill: ingest the prompt positions through the MTP
        # chain, one KV cache per depth. Each depth's block sees the full
        # ingested history — the same contiguous-positions context the
        # chain is trained with — so drafting happens in distribution.
        # The ingest IS the draft computation: module j's output at the
        # last ingested position (the anchor) is its proposal base for
        # x_{anchor+j+1}.
        chain_caches = [None] * depths
        h_batch = out.hidden_states[-1]                     # [1, L, H]
        emb_batch = embed(input_ids)                        # [1, L, H]
        draft_h = [None] * depths                           # per-depth anchor outputs
        for i, mod in enumerate(mtp):
            h_batch, kv = _call_depth(mod, h_batch, emb_batch, chain_caches[i])
            chain_caches[i] = kv
            draft_h[i] = h_batch[:, -1:, :]                 # [1,1,H] at the anchor

        # the first pending is the only token no previous cycle emitted
        stats["emitted"] = 1
        yield [pending.item()], stats

        while stats["emitted"] < max_new_tokens:
            # ── draft: modules 1..k from the chain's anchor outputs. Module
            # j anchored at the last fed position L-1 predicts x_{L+j}
            # (shift j+1, the training objective), so module 0 re-proposes
            # the pending and modules 1..k propose x_{L+1}..x_{L+k} —
            # exactly the slots the verify step below assigns them.
            # Semantically aligned drafts are what make the accept rate
            # meaningful; misaligned drafts would still verify exactly (the
            # gate compares values, not meanings) but accept at chance.
            drafts = []
            for i in range(1, k + 1):
                logits_i = lm_head(draft_h[i])              # [1,1,V]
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
            # the trunk cache now holds 0..L+k (it was fed pending + all k
            # drafts). accepted-and-fed: through position L+m (pending at L,
            # d_1..d_m at L+1..L+m) — crop the rejected tail. The correction
            # sits at position L+m+1: it is accepted but NOT fed, so it
            # becomes the new pending.
            new_L = L + m + 1
            _crop_cache(cache, new_L)

            # ── chain ingest: push the accepted-and-fed positions L..L+m
            # through the MTP chain (trunk hiddens for them came out of the
            # verify forward). Only accepted positions are ingested, so the
            # chain stays exactly aligned with the trunk's accepted prefix —
            # rejected drafts never touch the chain KV. Each depth's output
            # at the new anchor becomes the next cycle's draft base.
            h_new = out.hidden_states[-1][:, 0:m + 1, :]    # [1, m+1, H]
            emb_new = embed(feed[:, 0:m + 1])               # [1, m+1, H]
            for i, mod in enumerate(mtp):
                h_new, kv = _call_depth(mod, h_new, emb_new, chain_caches[i])
                chain_caches[i] = kv
                draft_h[i] = h_new[:, -1:, :]

            pending = correction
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
