"""Find the MTP chain and the trunk's embedding / lm_head on any HF-style model.

Family variance lives here, not in the decode loop: if a new model family
attaches its MTP head somewhere new, this is the only file that changes.
"""

from __future__ import annotations


def resolve_mtp(model):
    """Return (list_of_MTP_depth_modules, shared_final_norm_or_None).

    Looks for `mtp_layers` on the CausalLM wrapper, the bare family model
    (Llama's `.model`, GPT-2's `.transformer`), or the top object —
    whichever carries it. The chain is expected as a ModuleList whose
    integer-keyed entries are the depth modules, in order. A shared final
    norm hung on the ModuleList itself (`mtp_layers.norm`, the pattern the
    single-gpu-llm-toolkit's modeling_custom uses) is returned separately
    so it does not count as a depth.

    Returns (None, None) when the model has no MTP head.
    """
    candidates = [
        getattr(model, "mtp_layers", None),
        getattr(getattr(model, "model", None), "mtp_layers", None),
        getattr(getattr(model, "transformer", None), "mtp_layers", None),
    ]
    mods = next((c for c in candidates if c is not None), None)
    if mods is None:
        return None, None
    norm = getattr(mods, "norm", None)
    # nn.ModuleList.__iter__ yields _modules.values(), which includes any
    # attribute registered on it — a shared final norm setattr'd there would
    # silently count as a depth. Keep only the integer-keyed list entries.
    inner = getattr(mods, "_modules", None)
    if inner is not None:
        # dict insertion order is '0','1',… then any setattr'd extras
        mods = [v for k, v in inner.items() if k.isdigit()]
    else:
        mods = list(mods)
    return mods, norm


def has_mtp(model) -> bool:
    """True when this model carries an MTP chain spec decoding can draft from."""
    return resolve_mtp(model)[0] is not None


def resolve_embed(model):
    """The token-embedding module (Llama/Gemma embed_tokens, GPT-2 wte, ...)."""
    for holder in (getattr(model, "model", None), getattr(model, "transformer", None), model):
        for name in ("embed_tokens", "wte", "word_embeddings", "embed_in"):
            m = getattr(holder, name, None)
            if m is not None:
                return m
    raise ValueError("cannot find the token-embedding module on this model")


def resolve_lm_head(model):
    m = getattr(model, "lm_head", None)
    if m is None:
        raise ValueError("cannot find lm_head on this model")
    return m
