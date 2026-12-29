"""Shared real-model fixtures.

The Hugging Face reference answers are computed first and the reference model
is freed before ours loads, because each needs about 2 GB as float32.
"""

import gc
from pathlib import Path

import pytest
import torch

from minillm.model import load_model

MODEL = Path(__file__).parents[2] / "models" / "Qwen2.5-0.5B-Instruct"

PROMPTS = {
    "plain": "The capital of France is",
    "chat": "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n",
    "unicode": "नमस्ते दुनिया — 你好，世界 🚀",
    "code": "def fib(n):\n    if n < 2:\n        return n\n    return",
    "long": "The quick brown fox jumps over the lazy dog. " * 60,
}
NEW_TOKENS = 32


@pytest.fixture(scope="session")
def model_dir():
    if not (MODEL / "model.safetensors").exists():
        pytest.skip("run `make hf-model` first")
    return MODEL


@pytest.fixture(scope="session")
def reference(model_dir):
    """{prompt name: (tokens, logits, greedy continuation)} from Hugging Face."""
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).eval()
    out = {}
    with torch.no_grad():
        for name, text in PROMPTS.items():
            tokens = torch.tensor([tok.encode(text).ids])
            greedy = hf.generate(
                tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=NEW_TOKENS, do_sample=False,
                repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                eos_token_id=[151645, 151643], pad_token_id=151643,
            )
            out[name] = tokens, hf(tokens).logits, greedy[0, tokens.shape[1]:].tolist()
    del hf
    gc.collect()
    return out


@pytest.fixture(scope="session")
def model(reference, model_dir):
    return load_model(model_dir)
