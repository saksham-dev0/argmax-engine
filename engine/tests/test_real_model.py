"""E1's exit test: real weights, compared with Hugging Face position by position."""

import gc
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from minillm.model import load_model

MODEL = Path(__file__).parents[2] / "models" / "Qwen2.5-0.5B-Instruct"
TOLERANCE = 1e-3  # absolute, on logits that reach roughly 20

PROMPTS = {
    "plain": "The capital of France is",
    "chat": "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n",
    "unicode": "नमस्ते दुनिया — 你好，世界 🚀",
    "code": "def fib(n):\n    if n < 2:\n        return n\n    return",
    "long": "The quick brown fox jumps over the lazy dog. " * 60,
}


@pytest.mark.skipif(not MODEL.exists(), reason="run `make hf-model` first")
@torch.no_grad()
def test_logits_match_hugging_face():
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokens = {k: torch.tensor([tok.encode(v).ids]) for k, v in PROMPTS.items()}

    # One model in memory at a time: each needs about 2 GB as float32.
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).eval()
    want = {k: hf(t).logits for k, t in tokens.items()}
    del hf
    gc.collect()

    model = load_model(MODEL)
    for name, t in tokens.items():
        got = model(t)
        worst = (got - want[name]).abs().max().item()
        print(f"{name}: {t.shape[1]} tokens, largest difference {worst:.2e}, largest logit {want[name].abs().max():.1f}")
        assert worst < TOLERANCE, name
        assert torch.equal(got.argmax(-1), want[name].argmax(-1)), name
