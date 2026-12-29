"""Turns next-token predictions into a stream of tokens."""

import torch

from .sampling import sample

# Long prompts go through in pieces, because attention memory grows with the
# number of tokens in one pass times the number of tokens so far.
PREFILL_CHUNK = 256


def generate(model, prompt, max_new, stop_ids=(), temperature=0.0, top_p=1.0, seed=None):
    """Yield up to max_new token ids, ending early (and silently) at a stop id."""
    if not prompt:
        raise ValueError("prompt is empty")
    total = len(prompt) + max_new
    if total > model.config.max_tokens:
        raise ValueError(f"{total} tokens requested, model supports {model.config.max_tokens}")
    rng = torch.Generator()
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)

    cache = model.new_cache(batch=1, capacity=total)
    for chunk in torch.tensor([prompt]).split(PREFILL_CHUNK, dim=1):
        logits = model(chunk, cache, last_only=True)
    for remaining in range(max_new, 0, -1):
        token = sample(logits[0, -1], temperature, top_p, rng)
        if token in stop_ids:
            return
        yield token
        if remaining > 1:
            logits = model(torch.tensor([[token]]), cache, last_only=True)
