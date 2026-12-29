"""The Qwen2 transformer forward pass.

Shapes in comments use B = batch, T = tokens in this pass, P = tokens so far
including this pass, H = heads, K = key/value heads, S = query heads sharing
each key/value head (H = K * S), W = width of one head.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .weights import WeightsError, load_safetensors


class ConfigError(ValueError):
    """The model needs something this engine does not implement."""


@dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    max_tokens: int
    norm_eps: float
    rope_theta: float
    tied_embeddings: bool

    @classmethod
    def from_dict(cls, raw):
        """Read a Hugging Face config.json, refusing features we would get wrong."""
        # Newer files nest the rotary settings, older ones keep them flat.
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        for name, value, supported in (
            ("model_type", raw.get("model_type"), "qwen2"),
            ("hidden_act", raw.get("hidden_act", "silu"), "silu"),
            ("use_sliding_window", raw.get("use_sliding_window", False), False),
            ("rope_type", rope_type, "default"),
        ):
            if value != supported:
                raise ConfigError(f"{name}={value!r} is not supported, only {supported!r}")
        try:
            config = cls(
                vocab_size=raw["vocab_size"],
                hidden_size=raw["hidden_size"],
                intermediate_size=raw["intermediate_size"],
                num_layers=raw["num_hidden_layers"],
                num_heads=raw["num_attention_heads"],
                num_kv_heads=raw["num_key_value_heads"],
                max_tokens=raw["max_position_embeddings"],
                norm_eps=raw["rms_norm_eps"],
                rope_theta=rope["rope_theta"] if "rope_theta" in rope else raw["rope_theta"],
                tied_embeddings=raw["tie_word_embeddings"],
            )
        except KeyError as e:
            raise ConfigError(f"config is missing {e}") from e
        if config.hidden_size % config.num_heads or config.head_size % 2:
            raise ConfigError("hidden_size must split into heads of even width")
        if config.num_heads % config.num_kv_heads:
            raise ConfigError("attention heads must share key/value heads evenly")
        return config

    @property
    def head_size(self):
        return self.hidden_size // self.num_heads


class RMSNorm(nn.Module):
    """Scales each vector to unit root-mean-square, then by a learned weight."""

    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Cache:
    """Keys and values of earlier tokens, so each pass handles only new ones."""

    def __init__(self, config, batch, capacity):
        shape = (config.num_layers, batch, config.num_kv_heads, capacity, config.head_size)
        self.capacity = capacity
        self.length = 0
        self._keys = torch.empty(shape)
        self._values = torch.empty(shape)

    def extend(self, layer, k, v):
        """Store one layer's new keys and values, and return all of them so far."""
        end = self.length + k.shape[2]
        self._keys[layer, :, :, self.length : end] = k
        self._values[layer, :, :, self.length : end] = v
        return self._keys[layer, :, :, :end], self._values[layer, :, :, :end]


def rotary_angles(config, start, end):
    """Cosines and sines, [T, W/2], of the angle for each position and frequency."""
    steps = torch.arange(0, config.head_size, 2, dtype=torch.float32) / config.head_size
    frequencies = 1.0 / config.rope_theta**steps
    angles = torch.outer(torch.arange(start, end, dtype=torch.float32), frequencies)
    return angles.cos(), angles.sin()


def rotate(x, rotary):
    """Encode position by rotating pairs of features. x is [B, heads, T, W].

    Feature i is paired with feature i + W/2, matching how the published
    weights were laid out.
    """
    cos, sin = rotary
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    """Grouped-query attention: several query heads share each key/value head."""

    def __init__(self, c, layer):
        super().__init__()
        self.layer = layer
        self.head_size = c.head_size
        self.sharing = c.num_heads // c.num_kv_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_size)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_size)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_size)
        self.o_proj = nn.Linear(c.num_heads * c.head_size, c.hidden_size, bias=False)

    def _heads(self, x):
        return x.unflatten(-1, (-1, self.head_size)).transpose(1, 2)  # [B, heads, T, W]

    def forward(self, x, rotary, mask, cache):
        q = rotate(self._heads(self.q_proj(x)), rotary)
        k = rotate(self._heads(self.k_proj(x)), rotary)
        v = self._heads(self.v_proj(x))
        if cache is not None:
            k, v = cache.extend(self.layer, k, v)
        # Line up the S query heads of each key/value head as extra rows. This
        # avoids copying the keys and values S times on every step.
        q = q.unflatten(1, (-1, self.sharing))  # [B, K, S, T, W]
        shape = q.shape
        scores = q.flatten(2, 3) @ k.transpose(-2, -1) / self.head_size**0.5  # [B, K, S*T, P]
        weights = (scores.unflatten(2, shape[2:4]) + mask).softmax(dim=-1)
        out = (weights.flatten(2, 3) @ v).view(shape).flatten(1, 2)  # [B, H, T, W]
        return self.o_proj(out.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    """SwiGLU feed-forward: one projection gates the other."""

    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        return self.down_proj(gate * gate.sigmoid() * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.norm_eps)
        self.self_attn = Attention(c, layer)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, rotary, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), rotary, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Transformer(nn.Module):
    """Attribute names follow the names of the tensors in the weights file."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(Block(config, i) for i in range(config.num_layers))
        self.model.norm = RMSNorm(config.hidden_size, config.norm_eps)
        if not config.tied_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def new_cache(self, batch, capacity):
        return Cache(self.config, batch, capacity)

    def forward(self, tokens, cache=None, last_only=False):
        """Map token ids [B, T] to next-token logits [B, T, vocabulary].

        With a cache, tokens continue whatever the cache already holds. With
        last_only, logits are computed for the final position alone.
        """
        start = cache.length if cache is not None else 0
        end = start + tokens.shape[1]
        limit = min(self.config.max_tokens, cache.capacity) if cache is not None else self.config.max_tokens
        if end > limit:
            raise ValueError(f"{end} tokens given, limit is {limit}")
        rotary = rotary_angles(self.config, start, end)
        # Minus infinity where a token would look at a later one.
        mask = torch.full((end - start, end), float("-inf")).triu(start + 1)

        x = self.model.embed_tokens(tokens)
        for layer in self.model.layers:
            x = layer(x, rotary, mask, cache)
        if cache is not None:
            cache.length = end
        if last_only:
            x = x[:, -1:]
        x = self.model.norm(x)
        if self.config.tied_embeddings:
            return x @ self.model.embed_tokens.weight.T
        return self.lm_head(x)


def load_model(directory):
    """Build the model described by directory and load its weights as float32."""
    directory = Path(directory)
    config = Config.from_dict(json.loads((directory / "config.json").read_text()))

    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise WeightsError(f"no .safetensors files in {directory}")
    weights = {}
    for file in files:
        for name, tensor in load_safetensors(file).items():
            if name in weights:
                raise WeightsError(f"{name} appears in more than one file")
            weights[name] = tensor.to(torch.float32)

    with torch.device("meta"):  # shapes only, so memory is not allocated twice
        model = Transformer(config)
    try:
        model.load_state_dict(weights, strict=True, assign=True)
    except RuntimeError as e:
        raise WeightsError(f"weights do not fit the config: {e}") from e
    return model.eval().requires_grad_(False)
