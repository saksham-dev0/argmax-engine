import pytest
import torch
from test_model import reference

from minillm import scheduler
from minillm.generate import generate
from minillm.model import load_model
from minillm.sampling import sample


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    reference(d)
    return load_model(d)


def test_cached_steps_match_a_full_pass(tiny):
    tokens = torch.randint(0, 97, (2, 30))
    want = tiny(tokens)
    caches = [tiny.new_cache(30), tiny.new_cache(30)]
    parts = [tiny(tokens[:, a:b], caches) for a, b in ((0, 11), (11, 12), (12, 13), (13, 25), (25, 30))]
    assert [c.length for c in caches] == [30, 30]
    assert torch.allclose(torch.cat(parts, 1), want, atol=1e-4 * want.abs().max().item())


def test_mixed_batch_matches_separate_passes(tiny):
    """Prompts and single tokens, at different positions, in one pass."""
    seqs = [torch.randint(0, 97, (n,)).tolist() for n in (20, 7, 13)]
    done = [19, 0, 5]
    caches = [tiny.new_cache(20) for _ in seqs]
    for s, d, c in zip(seqs, done, caches):
        if d:
            tiny.step([(s[:d], c)])
    got = tiny.step([(s[d:], c) for s, d, c in zip(seqs, done, caches)])
    want = torch.stack([tiny(torch.tensor([s]))[0, -1] for s in seqs])
    assert torch.allclose(got, want, atol=1e-4 * want.abs().max().item())


def test_growing_a_cache_keeps_its_contents(tiny):
    tokens = torch.randint(0, 97, (20,)).tolist()
    cache = tiny.new_cache(10)
    tiny.step([(tokens[:10], cache)])
    cache.grow(20)
    got = tiny.step([(tokens[10:], cache)])
    assert torch.allclose(got[0], tiny(torch.tensor([tokens]))[0, -1], atol=1e-3)


def test_cache_overflow_is_an_error(tiny):
    cache = tiny.new_cache(4)
    with pytest.raises(ValueError, match="4"):
        tiny.step([([0] * 5, cache)])
    assert cache.length == 0


def uncached(model, prompt, n):
    ids = list(prompt)
    for _ in range(n):
        ids.append(model(torch.tensor([ids]))[0, -1].argmax().item())
    return ids[len(prompt):]


def test_generation_matches_recomputing_everything(tiny, monkeypatch):
    monkeypatch.setattr(scheduler, "PREFILL_TOKENS", 4)  # prompt spans several chunks
    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13]
    assert list(generate(tiny, prompt, 20)) == uncached(tiny, prompt, 20)


def test_generation_stops_at_a_stop_token(tiny):
    full = uncached(tiny, [1, 2, 3], 10)
    stop = full[4]
    assert list(generate(tiny, [1, 2, 3], 10, {stop})) == full[: full.index(stop)]


def test_generation_fills_the_context_exactly(tiny):
    prompt = [1] * 120  # the tiny model supports 128 tokens
    assert len(list(generate(tiny, prompt, 8))) == 8
    with pytest.raises(ValueError):
        list(generate(tiny, prompt, 9))
    with pytest.raises(ValueError):
        list(generate(tiny, [], 1))


def test_seed_makes_sampling_repeatable(tiny):
    run = lambda seed: list(generate(tiny, [1, 2, 3], 30, temperature=2.0, seed=seed))
    assert run(1) == run(1)
    assert run(1) != run(2)


LOGITS = torch.log(torch.tensor([0.1, 0.5, 0.15, 0.25]))


def frequencies(temperature, top_p, n=4000):
    rng = torch.Generator().manual_seed(0)
    picks = torch.tensor([sample(LOGITS, temperature, top_p, rng) for _ in range(n)])
    return torch.bincount(picks, minlength=4) / n


def test_zero_temperature_picks_the_best():
    assert sample(LOGITS, 0.0, 1.0, None) == 1


def test_tiny_temperature_is_stable():
    assert sample(LOGITS * 1000, 1e-300, 1.0, torch.Generator()) == 1


def test_samples_follow_the_probabilities():
    assert torch.allclose(frequencies(1.0, 1.0), LOGITS.exp(), atol=0.03)


def test_temperature_flattens():
    assert torch.allclose(frequencies(2.0, 1.0), (LOGITS / 2).softmax(-1), atol=0.03)


@pytest.mark.parametrize("top_p, kept", [(0.4, [1]), (0.7, [1, 3]), (0.8, [1, 2, 3]), (0.0, [1])])
def test_top_p_keeps_the_smallest_sufficient_set(top_p, kept):
    want = torch.zeros(4)
    want[kept] = LOGITS.exp()[kept]
    assert torch.allclose(frequencies(1.0, top_p), want / want.sum(), atol=0.03)
