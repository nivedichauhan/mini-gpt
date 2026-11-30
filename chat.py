"""Interactive terminal chat loop for MiniGPT."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hf_backend import load_hf_checkpoint, stream_hf_generate
from model import GPTConfig, MiniGPT
from tokenizer import Tokenizer, load_tokenizer
from train import pick_device


def default_checkpoint() -> Path:
    for candidate in (Path("checkpoints/one.pt"), Path("checkpoints/chat.pt")):
        if candidate.exists():
            return candidate
    return Path("checkpoints/ckpt.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive chat with MiniGPT.")
    parser.add_argument("--ckpt", type=Path, default=default_checkpoint())
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Send input as-is without wrapping in 'User: ...\\nAssistant: '.",
    )
    return parser.parse_args()


def load_model(ckpt_path: Path, device: torch.device) -> tuple[MiniGPT, Tokenizer]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Train a model first with train.py."
        )
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    tokenizer = load_tokenizer(checkpoint["tokenizer"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer


def stream_reply(
    model: MiniGPT,
    tokenizer: Tokenizer,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    stop_markers: tuple[str, ...],
) -> str:
    prompt_ids = tokenizer.encode(prompt_text, ignore_unknown=True)
    if not prompt_ids:
        return ""
    prompt_ids = prompt_ids[-model.config.block_size :]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generated_ids: list[int] = []
    printed_len = 0
    max_stop_len = max((len(m) for m in stop_markers), default=0)

    for next_id in model.generate(
        idx,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
    ):
        generated_ids.append(int(next_id.item()))
        generated = tokenizer.decode(generated_ids)
        if generated.endswith("\ufffd"):
            continue

        # Stop cleanly if the model begins generating the next speaker turn
        stop_at = None
        for marker in stop_markers:
            pos = generated.find(marker)
            if pos != -1 and (stop_at is None or pos < stop_at):
                stop_at = pos
        if stop_at is not None:
            safe_part = generated[:stop_at]
            if len(safe_part) > printed_len:
                print(safe_part[printed_len:], end="", flush=True)
            return safe_part

        # Hold back a small tail so partial stop markers aren't printed prematurely
        safe_end = max(0, len(generated) - max_stop_len)
        if safe_end > printed_len:
            print(generated[printed_len:safe_end], end="", flush=True)
            printed_len = safe_end

    generated = tokenizer.decode(generated_ids)
    if len(generated) > printed_len:
        print(generated[printed_len:], end="", flush=True)
    return generated


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=True)

    if checkpoint.get("type") == "hf":
        model, tokenizer, meta = load_hf_checkpoint(checkpoint, device)
        print(f"Loaded {args.ckpt} ({meta['base_model']}, {meta['params_m']}M params) on {device}")
        print("Commands: /reset to clear chat history, /exit to quit.\n")
        messages: list[dict[str, str]] = []
        while True:
            try:
                user_text = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not user_text:
                continue
            if user_text in {"/exit", "/quit"}:
                print("Goodbye!")
                break
            if user_text == "/reset":
                messages = []
                print("(Cleared conversation history.)\n")
                continue
            messages.append({"role": "user", "content": user_text})
            print("Bot > ", end="", flush=True)
            reply_parts: list[str] = []
            for ev in stream_hf_generate(
                model=model,
                tokenizer=tokenizer,
                device=device,
                mode="complete" if args.raw else "chat",
                prompt_text=user_text,
                messages=messages[-12:],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            ):
                tok = ev.get("token", "")
                if tok:
                    print(tok, end="", flush=True)
                    reply_parts.append(tok)
            print("\n")
            messages.append({"role": "assistant", "content": "".join(reply_parts)})
        return

    model, tokenizer = load_model(args.ckpt, device)

    print(f"Loaded {args.ckpt} on {device} (context window: {model.config.block_size} chars)")
    print("Commands: /reset to clear chat history, /exit to quit.\n")

    history = ""
    stop_markers = () if args.raw else ("\nUser:", "User:", "\nAssistant:", "\n\n")

    while True:
        try:
            user_text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            print("Goodbye!")
            break
        if user_text == "/reset":
            history = ""
            print("(Cleared conversation history.)\n")
            continue

        skipped = tokenizer.unknown_chars(user_text)
        if skipped:
            print(f"(Skipped unknown chars not in vocab: {''.join(skipped)})")

        turn = user_text if args.raw else f"User: {user_text}\nAssistant: "
        history = (history + ("\n" if history and not args.raw else "") + turn)[-model.config.block_size * 4 :]

        print("Bot > ", end="", flush=True)
        reply = stream_reply(
            model=model,
            tokenizer=tokenizer,
            prompt_text=history,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
            stop_markers=stop_markers,
        )
        print("\n")

        if not args.raw and reply:
            history = (history + reply + "\n")[-model.config.block_size * 4 :]


if __name__ == "__main__":
    main()
