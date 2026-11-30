"""Training & fine-tuning script for MiniGPT."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import time

import torch

from hf_backend import DEFAULT_HF_MODEL, finetune_hf_model
from model import GPTConfig, MiniGPT
from tokenizer import BPETokenizer, CharTokenizer, load_tokenizer


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: MiniGPT,
    splits: dict[str, torch.Tensor],
    eval_iters: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: dict[str, float] = {}
    for name, data in splits.items():
        total = 0.0
        for _ in range(eval_iters):
            xb, yb = get_batch(data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            total += float(loss.item())
        losses[name] = total / eval_iters
    model.train()
    return losses


def get_lr(step: int, max_steps: int, max_lr: float) -> float:
    warmup = max(1, min(100, max_steps // 10))
    if step <= warmup:
        return max_lr * (step / warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    min_lr = max_lr * 0.1
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a MiniGPT model from scratch.")
    parser.add_argument("--data", type=Path, default=Path("data/chat.txt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/one.pt"))
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--smart", action="store_true", help="Fine-tune SmolLM2-135M-Instruct (Choice B).")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--tokenizer", choices=["bpe", "char"], default="bpe")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--eval-interval", type=int, default=150)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    device = pick_device(args.device)
    print(f"Using device: {device}")

    if args.smart or args.base_model:
        base_model = args.base_model or DEFAULT_HF_MODEL
        steps = 60 if args.steps == 1500 else args.steps
        lr = 2e-5 if args.lr == 5e-4 else args.lr
        finetune_hf_model(
            base_model=base_model,
            data_path=args.data,
            out_path=args.out,
            device=device,
            steps=steps,
            lr=lr,
        )
        return

    text = args.data.read_text(encoding="utf-8")

    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        config = GPTConfig(**ckpt["config"])
        tokenizer = load_tokenizer(ckpt["tokenizer"])
        model = MiniGPT(config).to(device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Fine-tuning from {args.init_from} ({tokenizer.vocab_size} vocab)")
    else:
        if args.tokenizer == "bpe":
            print(f"Training BPE tokenizer (target vocab: {args.vocab_size})...")
            tokenizer = BPETokenizer.from_text(text, vocab_size=args.vocab_size)
        else:
            tokenizer = CharTokenizer.from_text(text)

        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )
        model = MiniGPT(config).to(device)

    encoded = torch.tensor(tokenizer.encode(text, ignore_unknown=True), dtype=torch.long)
    split_idx = int(0.9 * len(encoded))
    splits = {"train": encoded[:split_idx], "val": encoded[split_idx:]}

    if len(splits["val"]) <= config.block_size + 1:
        raise ValueError(
            f"Validation split ({len(splits['val'])} tokens) is too small for "
            f"block_size={config.block_size}; add more text or lower --block-size."
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Dataset: {len(text):,} chars -> {len(encoded):,} tokens | "
        f"Vocab: {tokenizer.vocab_size} | Model params: {n_params / 1e6:.2f}M"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    start = time.time()

    for step in range(1, args.steps + 1):
        lr = get_lr(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(splits["train"], args.batch_size, config.block_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(
                model, splits, args.eval_iters, args.batch_size, config.block_size, device
            )
            elapsed = time.time() - start
            print(
                f"step {step:4d}/{args.steps} | "
                f"train loss {metrics['train']:.4f} | "
                f"val loss {metrics['val']:.4f} | "
                f"{elapsed:.1f}s"
            )
            should_save = step >= args.eval_interval or step == args.steps
            if should_save and metrics["val"] <= best_val_loss:
                best_val_loss = metrics["val"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": asdict(config),
                        "tokenizer": tokenizer.to_dict(),
                    },
                    args.out,
                )

    print(f"Saved checkpoint to {args.out} (best val loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()
