"""Shared fixtures: a tiny GPT-2 with an attached MTP chain.

The reference MTP module implements the DeepSeek-style layout the package
drafts from: enorm (input norm) -> eh_proj (hidden-combine projection)
-> one transformer block -> lnorm (output norm), callable as
`m(h, token_emb) -> (h', kv)` with the output predicting `j+1` positions
ahead of the anchor. Random weights make it a useless drafter — which is
the point: the exactness tests prove the verify gate holds even when the
head proposes garbage.
"""

import copy
import inspect

import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel


class RefRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class RefMTPModule(nn.Module):
    """One MTP depth: enorm -> eh_proj -> block -> lnorm.

    Mirrors the single-gpu-llm-toolkit's modeling_custom._MTPModule shape
    (itself the DeepSeek-V3 pattern) so the tests exercise the same call
    contract real checkpoints carry. Block kwargs are probed from the
    donor's signature — the same trick the toolkit uses to stay
    family-agnostic.
    """

    def __init__(self, hidden, donor_block):
        super().__init__()
        self.enorm = RefRMSNorm(hidden)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.block = donor_block
        self.lnorm = RefRMSNorm(hidden)
        self._block_fwd_params = inspect.signature(donor_block.forward).parameters

    def forward(self, h, token_emb, past_key_value=None):
        h_norm = self.enorm(h)
        x = torch.cat([h_norm, token_emb], dim=-1)
        x = self.eh_proj(x)

        block_kwargs = {}
        params = self._block_fwd_params
        if "position_embeddings" in params:
            block_kwargs["position_embeddings"] = None
        if "use_cache" in params:
            block_kwargs["use_cache"] = True
        if "past_key_value" in params and past_key_value is not None:
            block_kwargs["past_key_value"] = past_key_value

        out = self.block(x, **block_kwargs)
        present_key_value = None
        if isinstance(out, tuple):
            x = out[0]
            if len(out) > 1:
                present_key_value = out[1]
        elif hasattr(out, "last_hidden_state"):
            x = out.last_hidden_state
            present_key_value = getattr(out, "past_key_values", None)
        else:
            x = out  # bare tensor: [B, T, H]
        x = self.lnorm(x)
        return x, present_key_value


def build_tiny_model_with_mtp(depths=3, seed=0, zero_eh=False):
    """Tiny GPT-2 + a random (or degenerate) MTP chain. CPU, milliseconds."""
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=512, n_positions=128, n_embd=32,
                     n_layer=2, n_head=4)
    model = GPT2LMHeadModel(cfg)
    model.eval()
    chain = []
    for _ in range(depths):
        # deepcopy: the depth blocks train independently of the trunk. passing
        # the live block would let chain training mutate the trunk itself —
        # a moving target for the argmax-mimic tests.
        donor = copy.deepcopy(model.transformer.h[-1])
        mod = RefMTPModule(cfg.n_embd, donor)
        if zero_eh:
            with torch.no_grad():
                mod.eh_proj.weight.zero_()
        chain.append(mod)
    model.mtp_layers = torch.nn.ModuleList(chain)
    model.mtp_layers.norm = RefRMSNorm(cfg.n_embd)
    return model


@pytest.fixture(scope="session")
def tiny_model():
    return build_tiny_model_with_mtp(depths=3, seed=0)


@pytest.fixture(scope="session")
def zeroed_model():
    return build_tiny_model_with_mtp(depths=3, seed=1, zero_eh=True)
