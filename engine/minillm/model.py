"""The Qwen2 transformer forward pass.

One pass can carry several sequences of different lengths. Their new tokens are
laid end to end, [N, D], because most layers treat each token separately. Only
attention splits them up again, so no padding is ever computed.

Shapes in comments use N = tokens in this pass, T = those of one sequence,
P = that sequence's tokens so far including this pass, D = model width,
H = heads, K = key/value heads, S = query heads sharing each key/value head
(H = K * S), W = width of one head.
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


def multiply(x, weight, bias=None):
    """x @ weight.T + bias, for x of [N, in] and weight of [out, in].

    On a CPU the general routine first rearranges the whole weight matrix,
    which only pays off from three rows up. PyTorch already avoids that for one
    row. Without the special case, two users would be slower than taking turns.
    """
    if len(x) == 2:
        return torch.stack([nn.functional.linear(row, weight, bias) for row in x])
    return nn.functional.linear(x, weight, bias)


class Linear(nn.Linear):
    def forward(self, x):
        return multiply(x, self.weight, self.bias)


class RMSNorm(nn.Module):
    """Scales each vector to unit root-mean-square, then by a learned weight."""

    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Cache:
    """One sequence's keys and values, so each pass handles only new tokens."""

    def __init__(self, config, capacity=0):
        self.capacity = capacity
        self.length = 0
        shape = (config.num_kv_heads, capacity, config.head_size)
        self._layers = [(torch.empty(shape), torch.empty(shape)) for _ in range(config.num_layers)]

    def grow(self, capacity):
        """Make room for capacity tokens in total, keeping what is stored."""
        if capacity <= self.capacity:
            return
        # One layer at a time, so old and new copies barely overlap in memory.
        for i, pair in enumerate(self._layers):
            self._layers[i] = tuple(self._resized(old, capacity) for old in pair)
        self.capacity = capacity

    def _resized(self, old, capacity):
        new = torch.empty(old.shape[0], capacity, old.shape[2])
        new[:, : self.length] = old[:, : self.length]
        return new

    def extend(self, layer, k, v):
        """Store one layer's new keys and values, and return all of them so far."""
        end = self.length + k.shape[1]
        keys, values = self._layers[layer]
        keys[:, self.length : end] = k
        values[:, self.length : end] = v
        return keys[:, :end], values[:, :end]


def rotary_angles(config, positions):
    """Cosines and sines, [N, 1, W/2], of the angle for each position and frequency."""
    steps = torch.arange(0, config.head_size, 2, dtype=torch.float32) / config.head_size
    frequencies = 1.0 / config.rope_theta**steps
    angles = torch.outer(positions.to(torch.float32), frequencies).unsqueeze(1)
    return angles.cos(), angles.sin()


def rotate(x, rotary):
    """Encode position by rotating pairs of features. x is [N, heads, W].

    Feature i is paired with feature i + W/2, matching how the published
    weights were laid out.
    """
    cos, sin = rotary
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def causal_mask(start, end):
    """[T, P], with minus infinity where a token would look at a later one."""
    if end - start == 1:
        return None  # a single new token has nothing later to hide
    return torch.full((end - start, end), float("-inf")).triu(start + 1)


class Attention(nn.Module):
    """Grouped-query attention: several query heads share each key/value head."""

    def __init__(self, c, layer):
        super().__init__()
        self.layer = layer
        self.head_size = c.head_size
        self.sharing = c.num_heads // c.num_kv_heads
        self.q_proj = Linear(c.hidden_size, c.num_heads * c.head_size)
        self.k_proj = Linear(c.hidden_size, c.num_kv_heads * c.head_size)
        self.v_proj = Linear(c.hidden_size, c.num_kv_heads * c.head_size)
        self.o_proj = Linear(c.num_heads * c.head_size, c.hidden_size, bias=False)

    def _heads(self, x):
        return x.unflatten(-1, (-1, self.head_size))  # [N, heads, W]

    def forward(self, x, rotary, parts):
        q = rotate(self._heads(self.q_proj(x)), rotary)
        k = rotate(self._heads(self.k_proj(x)), rotary)
        v = self._heads(self.v_proj(x))
        out = [
            self._attend(q[tokens], k[tokens].transpose(0, 1), v[tokens].transpose(0, 1), mask, cache)
            for tokens, mask, cache in parts
        ]
        return self.o_proj(torch.cat(out))

    def _attend(self, q, k, v, mask, cache):
        """Attention within one sequence. q is [T, H, W], k and v are [K, T, W]."""
        if cache is not None:
            k, v = cache.extend(self.layer, k, v)
        # Line up the S query heads of each key/value head as extra rows. This
        # avoids copying the keys and values S times on every step.
        q = q.transpose(0, 1).unflatten(0, (-1, self.sharing))  # [K, S, T, W]
        shape = q.shape
        scores = q.flatten(1, 2) @ k.transpose(-2, -1) / self.head_size**0.5  # [K, S*T, P]
        if mask is not None:
            scores = (scores.unflatten(1, shape[1:3]) + mask).flatten(1, 2)
        out = (scores.softmax(dim=-1) @ v).view(shape).flatten(0, 1)  # [H, T, W]
        return out.transpose(0, 1).flatten(1)  # [T, D]


class MLP(nn.Module):
    """SwiGLU feed-forward: one projection gates the other."""

    def __init__(self, c):
        super().__init__()
        self.gate_proj = Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = Linear(c.intermediate_size, c.hidden_size, bias=False)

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

    def forward(self, x, rotary, parts):
        x = x + self.self_attn(self.input_layernorm(x), rotary, parts)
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
            self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def new_cache(self, capacity=0):
        return Cache(self.config, capacity)

    def step(self, batch):
        """Run several sequences in one pass.

        batch is a list of (new token ids, cache). Returns the next-token
        logits after each sequence's last token, [sequences, vocabulary].
        """
        x = self._run([torch.tensor(tokens) for tokens, _ in batch], [cache for _, cache in batch])
        last = torch.tensor([len(tokens) for tokens, _ in batch]).cumsum(0) - 1
        return self._logits(x[last])

    def forward(self, tokens, caches=None):
        """Map token ids [B, T] to the logits at every position, [B, T, vocabulary]."""
        x = self._run(list(tokens), caches or [None] * len(tokens))
        return self._logits(x).unflatten(0, tokens.shape)

    def _run(self, sequences, caches):
        """Final hidden states, [N, D], of the new tokens of every sequence."""
        parts, positions, offset = [], [], 0
        for tokens, cache in zip(sequences, caches):
            start = cache.length if cache is not None else 0
            end = start + len(tokens)
            limit = self.config.max_tokens
            if cache is not None:
                limit = min(limit, cache.capacity)
            if end > limit:
                raise ValueError(f"{end} tokens given, limit is {limit}")
            parts.append((slice(offset, offset + len(tokens)), causal_mask(start, end), cache))
            positions.append(torch.arange(start, end))
            offset += len(tokens)
        rotary = rotary_angles(self.config, torch.cat(positions))

        x = self.model.embed_tokens(torch.cat(sequences))
        for layer in self.model.layers:
            x = layer(x, rotary, parts)
        for tokens, cache in zip(sequences, caches):
            if cache is not None:
                cache.length += len(tokens)
        return self.model.norm(x)

    def _logits(self, x):
        if self.config.tied_embeddings:
            return multiply(x, self.model.embed_tokens.weight)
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
