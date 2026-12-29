"""Show the most likely next tokens for a prompt."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import load_model

DEFAULT_MODEL = Path(__file__).parents[2] / "models" / "Qwen2.5-0.5B-Instruct"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="minillm", description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="model directory")
    args = parser.parse_args(argv)
    if not args.prompt:
        parser.error("prompt is empty")

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    logits = load_model(args.model)(torch.tensor([tokenizer.encode(args.prompt).ids]))
    top = logits[0, -1].softmax(-1).topk(5)
    for p, token in zip(top.values.tolist(), top.indices.tolist()):
        print(f"{p:6.1%}  {tokenizer.decode([token])!r}")


if __name__ == "__main__":
    main()
