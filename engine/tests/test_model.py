"""Checks our forward pass against Hugging Face on tiny random models."""

import json

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from minillm.model import Config, ConfigError, load_model
from minillm.weights import WeightsError

TINY = dict(
    vocab_size=97, hidden_size=48, intermediate_size=80, num_hidden_layers=3,
    num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=128,
    rms_norm_eps=1e-3, rope_theta=5000.0, tie_word_embeddings=True,
)


def reference(directory, **changes):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(**{**TINY, **changes})).float().eval()
    with torch.no_grad():  # default init zeroes the biases, which would hide bugs
        for p in model.parameters():
            p.normal_(0, 0.3)
    model.save_pretrained(directory)
    return model


@pytest.mark.parametrize(
    "changes",
    [{}, {"tie_word_embeddings": False}, {"num_key_value_heads": 6}, {"num_key_value_heads": 1}],
    ids=["grouped", "untied", "full-kv", "single-kv"],
)
@torch.no_grad()
def test_logits_match_hugging_face(tmp_path, changes):
    hf = reference(tmp_path, **changes)
    tokens = torch.randint(0, 97, (2, 40))
    want = hf(tokens).logits
    got = load_model(tmp_path)(tokens)
    assert got.shape == want.shape
    assert (got - want).abs().max() < 1e-4 * want.abs().max()


@torch.no_grad()
def test_later_tokens_do_not_change_earlier_logits(tmp_path):
    reference(tmp_path)
    model = load_model(tmp_path)
    a = torch.randint(0, 97, (1, 20))
    b = a.clone()
    b[0, 12:] = (b[0, 12:] + 1) % 97
    first, second = model(a), model(b)
    assert torch.allclose(first[:, :12], second[:, :12], atol=1e-5)
    assert not torch.allclose(first[:, 12:], second[:, 12:], atol=1e-2)


def test_refuses_input_longer_than_the_model_supports(tmp_path):
    reference(tmp_path)
    with pytest.raises(ValueError, match="128"):
        load_model(tmp_path)(torch.zeros(1, 129, dtype=torch.long))


@pytest.mark.parametrize(
    "changes",
    [
        {"model_type": "llama"},
        {"hidden_act": "gelu"},
        {"use_sliding_window": True},
        {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
        {"num_attention_heads": 5},
        {"num_key_value_heads": 4},
    ],
)
def test_refuses_unsupported_models(changes):
    raw = {**TINY, "model_type": "qwen2", "hidden_act": "silu"}
    assert Config.from_dict(raw).hidden_size == 48
    with pytest.raises(ConfigError):
        Config.from_dict({**raw, **changes})


def test_refuses_weights_that_do_not_fit_the_config(tmp_path):
    reference(tmp_path)
    path = tmp_path / "config.json"
    raw = json.loads(path.read_text())
    path.write_text(json.dumps({**raw, "num_hidden_layers": 2}))
    with pytest.raises(WeightsError):
        load_model(tmp_path)
