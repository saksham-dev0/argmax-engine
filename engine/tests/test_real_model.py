"""Exit tests on real weights, compared with Hugging Face."""

import pytest
import torch
from conftest import NEW_TOKENS, PROMPTS

from minillm.generate import generate

TOLERANCE = 1e-3  # absolute, on logits that reach roughly 28


@pytest.mark.parametrize("name", PROMPTS)
def test_logits_match_hugging_face(reference, model, name):
    tokens, want, _ = reference[name]
    got = model(tokens)
    worst = (got - want).abs().max().item()
    print(f"{name}: {tokens.shape[1]} tokens, largest difference {worst:.2e}, largest logit {want.abs().max():.1f}")
    assert worst < TOLERANCE
    assert torch.equal(got.argmax(-1), want.argmax(-1))


@pytest.mark.parametrize("name", PROMPTS)
def test_greedy_text_matches_hugging_face(reference, model, name):
    tokens, _, want = reference[name]
    stop = {151645, 151643}
    got = list(generate(model, tokens[0].tolist(), NEW_TOKENS, stop))
    assert got == [t for t in want if t not in stop]
    assert got
