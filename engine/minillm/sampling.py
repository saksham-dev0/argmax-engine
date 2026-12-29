"""Chooses the next token from the model's scores."""

import torch


def sample(logits, temperature, top_p, rng):
    """Pick a token id from logits [vocabulary].

    Temperature 0 always takes the best token. Otherwise the scores are
    sharpened or flattened by temperature, and only the smallest set of tokens
    whose probability reaches top_p stays in play.
    """
    if temperature == 0:
        return logits.argmax().item()
    # Subtracting the maximum keeps the best token at 0, so nothing overflows.
    probs = ((logits - logits.max()) / max(temperature, 1e-5)).softmax(-1)
    if top_p < 1:
        ordered, ids = probs.sort(descending=True)
        before = ordered.cumsum(-1) - ordered  # probability already covered
        ordered[1:][before[1:] >= top_p] = 0  # the best token always stays
        return ids[torch.multinomial(ordered, 1, generator=rng)].item()
    return torch.multinomial(probs, 1, generator=rng).item()
