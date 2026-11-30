"""Generate text from a trained MiniGPT checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hf_backend import load_hf_checkpoint, stream_hf_generate
from model import GPTConfig, MiniGPT
from tokenizer import load_tokenizer
from train import pick_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with MiniGPT.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/one.pt"))
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=True)
    if checkpoint.get("type") == "hf":
        model, tokenizer, _ = load_hf_checkpoint(checkpoint, device)
        print(args.prompt, end="", flush=True)
        for ev in stream_hf_generate(
            model=model,
            tokenizer=tokenizer,
            device=device,
            mode="complete",
            prompt_text=args.prompt,
            messages=None,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        ):
            tok = ev.get("token", "")
            if tok:
                print(tok, end="", flush=True)
        print()
        return

    config = GPTConfig(**checkpoint["config"])
    tokenizer = load_tokenizer(checkpoint["tokenizer"])

    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print(args.prompt, end="", flush=True)
    generated_ids: list[int] = []
    printed = ""
    for next_id in model.generate(
        idx,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    ):
        generated_ids.append(int(next_id.item()))
        decoded = tokenizer.decode(generated_ids)
        if not decoded.endswith("\ufffd") and len(decoded) > len(printed):
            print(decoded[len(printed) :], end="", flush=True)
            printed = decoded
    print()


if __name__ == "__main__":
    main()
