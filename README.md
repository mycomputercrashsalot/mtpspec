# mtpspec

greedy-exact speculative decoding off a model's own MTP head.

an MTP (multi-token prediction) head — the deepseek-v3-style chain that
some checkpoints and trainers attach as `model.mtp_layers` — predicts
several tokens ahead from the trunk's hidden state at one position. that
is exactly a drafter for speculative decoding: no separate draft model,
no extra weights to serve, nothing new at inference time.

## the guarantee

the loop drafts k proposals from the chain, runs ONE trunk forward over
[pending, drafts], and accepts the longest prefix that matches the trunk's
greedy argmax. every emitted token is the trunk's argmax or a draft that
equaled it, so output is token-for-token identical to plain greedy
decoding. the head can only change SPEED, never the result. the test
suite proves this with random heads (accept nothing) and degenerate
heads — if the verify gate survives those, it survives anything.

acceptance stats come back with every call so the speed/tradeoff is
visible, not vibes.

## install

```
pip install mtpspec
```

core dependency is torch alone. transformers is only needed to load
models with it (and for the test suite).

## use

```python
from mtpspec import has_mtp, spec_generate, spec_generate_stream

model = load_your_model_somehow()   # any HF-style causal LM
if has_mtp(model):                  # finds model.mtp_layers
    ids, stats = spec_generate(model, input_ids, max_new_tokens=200, k=4)
    print(stats["accepted"], "/", stats["drafted"], "drafts accepted")

    for piece in spec_generate_stream(model, tokenizer, input_ids, 200, k=4):
        print(piece, end="", flush=True)
```

`spec_generate_cycles` is the underlying generator if you want tokens per
cycle instead of the whole tensor.

## what heads work

any chain attached as `mtp_layers` (on the causal-lm wrapper, the bare
family model, or the top object) where depth module j is callable as
`m(h, token_emb) -> (h', kv)`:

- `h` — trunk final hidden state at one position, `[1, 1, hidden]`
- `token_emb` — embedding of the token at that position, `[1, 1, hidden]`
- output predicts the token `j+1` positions ahead of the anchor

that's the deepseek-v3 layout, and it's what
[single-gpu-llm-toolkit](https://github.com/mycomputercrashsalot/single-gpu-llm-toolkit)
builds (mtp_head.py builds the weights, modeling_custom trains them,
this package serves them). a shared final norm setattr'd on the
modulelist (`mtp_layers.norm`) is tolerated and not counted as a depth.

the decode loop itself needs no attention-mask plumbing and no family
knowledge — resolvers find the embed/lm_head/mtp chain, the loop only
needs `output_hidden_states`, `use_cache`, and a croppable kv cache
(`DynamicCache.crop`, present in recent transformers).

## honest limits

- greedy only. sampled spec decode needs a different acceptance rule
  (rejection sampling against the trunk distribution) — deliberately
  not v1, because greedy-exactness is the property that's provable on
  a cpu in a quarter second.
- v1 evaluates the chain statelessly: each depth's block sees only the
  current anchor position, no cross-cycle KV. drafts are weaker than a
  fully cached chain; the verify gate keeps output exact either way.
  accept-rate stats make the cost visible.
- speedup numbers need real hardware and a trained head. correctness
  is what this repo proves; the accept rate tells you the rest on your
  own model.

## develop

```
pip install -e '.[test]'
pytest
```

mit license.
