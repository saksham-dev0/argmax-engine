"""The Qwen2 transformer forward pass.

Shapes in comments use B = batch, T = tokens, D = model width, H = heads,
K = key/value heads, W = width of one head.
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


def rotary_angles(config, length):
    """Cosines and sines, [T, W/2], of the angle for each position and frequency."""
    steps = torch.arange(0, config.head_size, 2, dtype=torch.float32) / config.head_size
    frequencies = 1.0 / config.rope_theta**steps
    angles = torch.outer(torch.arange(length, dtype=torch.float32), frequencies)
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

    def __init__(self, c):
        super().__init__()
        self.head_size = c.head_size
        self.sharing = c.num_heads // c.num_kv_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_size)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_size)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_size)
        self.o_proj = nn.Linear(c.num_heads * c.head_size, c.hidden_size, bias=False)

    def _heads(self, x):
        return x.unflatten(-1, (-1, self.head_size)).transpose(1, 2)  # [B, heads, T, W]

    def forward(self, x, rotary, mask):
        q = rotate(self._heads(self.q_proj(x)), rotary)
        k = rotate(self._heads(self.k_proj(x)), rotary)
        v = self._heads(self.v_proj(x))
        k = k.repeat_interleave(self.sharing, dim=1)  # K heads -> H heads
        v = v.repeat_interleave(self.sharing, dim=1)
        scores = q @ k.transpose(-2, -1) / self.head_size**0.5  # [B, H, T, T]
        weights = (scores + mask).softmax(dim=-1)
        return self.o_proj((weights @ v).transpose(1, 2).flatten(2))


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
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.norm_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, rotary, mask):
        x = x + self.self_attn(self.input_layernorm(x), rotary, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Transformer(nn.Module):
    """Attribute names follow the names of the tensors in the weights file."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.model.norm = RMSNorm(config.hidden_size, config.norm_eps)
        if not config.tied_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, tokens):
        """Map token ids [B, T] to next-token logits [B, T, vocabulary]."""
        length = tokens.shape[1]
        if length > self.config.max_tokens:
            raise ValueError(f"{length} tokens given, model supports {self.config.max_tokens}")
        rotary = rotary_angles(self.config, length)
        # Minus infinity above the diagonal: no token may look at later ones.
        mask = torch.full((length, length), float("-inf")).triu(1)

        x = self.model.embed_tokens(tokens)
        for layer in self.model.layers:
            x = layer(x, rotary, mask)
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
