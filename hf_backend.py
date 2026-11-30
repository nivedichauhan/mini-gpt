"""HuggingFace pretrained/instruct model support for MiniGPT (Choice B)."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import threading
from typing import Any

import torch

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LOCAL_TOKENIZER_DIR = Path(__file__).resolve().parent / "checkpoints" / ".hf_tokenizer"


def _import_transformers():
    try:
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
            TextIteratorStreamer,
        )
    except ImportError as exc:
        raise ImportError(
            "The 'transformers' package is required for Choice B. "
            "Run: pip install transformers"
        ) from exc
    return AutoConfig, AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


def load_hf_tokenizer(base_model: str):
    _, _, AutoTokenizer, _ = _import_transformers()
    marker = LOCAL_TOKENIZER_DIR / ".base_model"
    cached_match = marker.is_file() and marker.read_text(encoding="utf-8").strip() == base_model
    if cached_match and (LOCAL_TOKENIZER_DIR / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_TOKENIZER_DIR))
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def save_hf_checkpoint(out_path: Path, base_model: str, model, tokenizer=None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tokenizer is not None:
        if LOCAL_TOKENIZER_DIR.exists():
            shutil.rmtree(LOCAL_TOKENIZER_DIR)
        LOCAL_TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(LOCAL_TOKENIZER_DIR))
        (LOCAL_TOKENIZER_DIR / ".base_model").write_text(base_model, encoding="utf-8")
    state = {k: v.detach().to(torch.float16).cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "type": "hf",
            "base_model": base_model,
            "hf_config": model.config.to_dict(),
            "hf_model_type": model.config.model_type,
            "model_state": state,
        },
        out_path,
    )


def load_hf_checkpoint(ckpt: dict[str, Any], device: torch.device):
    AutoConfig, AutoModelForCausalLM, _, _ = _import_transformers()
    base_model = ckpt["base_model"]
    tokenizer = load_hf_tokenizer(base_model)

    cfg_dict = {k: v for k, v in ckpt["hf_config"].items() if k != "model_type"}
    cfg = AutoConfig.for_model(ckpt["hf_model_type"], **cfg_dict)
    model = AutoModelForCausalLM.from_config(cfg)
    model.load_state_dict(ckpt["model_state"])

    target_dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
    model = model.to(device=device, dtype=target_dtype)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    block_size = getattr(cfg, "max_position_embeddings", 2048)
    meta = {
        "name": "",
        "backend": "hf",
        "base_model": base_model,
        "device": str(device),
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "vocab_size": int(getattr(cfg, "vocab_size", len(tokenizer))),
        "block_size": int(block_size),
        "n_layer": int(getattr(cfg, "num_hidden_layers", 0)),
        "n_head": int(getattr(cfg, "num_attention_heads", 0)),
        "n_embd": int(getattr(cfg, "hidden_size", 0)),
    }
    return model, tokenizer, meta


def parse_chat_pairs(text: str) -> list[list[dict[str, str]]]:
    """Extracts User / Assistant turn pairs from data/chat.txt."""
    pattern = re.compile(r"User:\s*(.*?)\nAssistant:\s*(.*?)(?=\n\s*\nUser:|\Z)", re.DOTALL)
    conversations: list[list[dict[str, str]]] = []
    for user_msg, asst_msg in pattern.findall(text):
        u = user_msg.strip()
        a = asst_msg.strip()
        if u and a:
            conversations.append(
                [
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ]
            )
    return conversations


DEFAULT_SYSTEM_PROMPT = (
    "You are MiniGPT, a clear, helpful, and honest assistant. "
    "Explain answers clearly step by step in simple language, use bullet points or code blocks "
    "when helpful, and say if you are unsure instead of guessing."
)


def build_hf_prompt_ids(
    tokenizer,
    mode: str,
    prompt_text: str,
    messages: list[dict[str, str]] | None,
    max_input_tokens: int,
) -> torch.Tensor:
    if mode == "chat":
        convo = list(messages) if messages else [{"role": "user", "content": prompt_text}]
        if not convo or convo[0].get("role") != "system":
            convo = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, *convo]
        if getattr(tokenizer, "chat_template", None):
            rendered = tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}" for m in convo
            ) + "\nAssistant: "
    else:
        rendered = prompt_text

    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if not ids:
        raise ValueError("Prompt produced zero tokens.")
    ids = ids[-max_input_tokens:]
    return torch.tensor([ids], dtype=torch.long)


def stream_hf_generate(
    model,
    tokenizer,
    device: torch.device,
    mode: str,
    prompt_text: str,
    messages: list[dict[str, str]] | None,
    max_tokens: int,
    temperature: float,
    top_k: int,
):
    _, _, _, TextIteratorStreamer = _import_transformers()
    max_pos = getattr(model.config, "max_position_embeddings", 2048)
    max_input = max(64, max_pos - max_tokens)

    input_ids = build_hf_prompt_ids(
        tokenizer=tokenizer,
        mode=mode,
        prompt_text=prompt_text,
        messages=messages,
        max_input_tokens=max_input,
    ).to(device)
    attention_mask = torch.ones_like(input_ids)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0.05,
        "temperature": max(temperature, 0.05),
        "top_k": top_k,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "streamer": streamer,
    }

    errors: list[Exception] = []

    def _run():
        try:
            with torch.no_grad():
                model.generate(**gen_kwargs)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    for chunk in streamer:
        if chunk:
            yield {"token": chunk}

    thread.join()
    if errors:
        raise errors[0]
    yield {"done": True}


def finetune_hf_model(
    base_model: str,
    data_path: Path,
    out_path: Path,
    device: torch.device,
    steps: int = 80,
    lr: float = 2e-5,
) -> None:
    _, AutoModelForCausalLM, _, _ = _import_transformers()
    print(f"Loading pretrained base model: {base_model}")
    tokenizer = load_hf_tokenizer(base_model)
    load_dtype = torch.float16 if steps <= 0 else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, local_files_only=True, dtype=load_dtype
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=load_dtype)

    if steps <= 0:
        save_hf_checkpoint(out_path, base_model, model, tokenizer)
        print(f"Saved base model checkpoint to {out_path}")
        return

    model = model.to(device=device, dtype=torch.float32)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {n_params / 1e6:.2f}M params on {device}")

    text = data_path.read_text(encoding="utf-8")
    convos = parse_chat_pairs(text)

    if convos and getattr(tokenizer, "chat_template", None):
        samples = [
            tokenizer.encode(
                tokenizer.apply_chat_template(c, tokenize=False),
                add_special_tokens=False,
            )
            for c in convos
        ]
        samples = [torch.tensor(s[:256], dtype=torch.long) for s in samples if len(s) >= 8]
        print(f"Prepared {len(samples)} chat examples for gentle fine-tuning")
    else:
        ids = tokenizer.encode(text, add_special_tokens=False)
        samples = [
            torch.tensor(ids[i : i + 128], dtype=torch.long)
            for i in range(0, max(1, len(ids) - 128), 64)
        ]

    if not samples:
        raise ValueError(f"No training examples found in {data_path}")

    if steps <= 0:
        save_hf_checkpoint(out_path, base_model, model, tokenizer)
        print(f"Saved base model checkpoint to {out_path}")
        return

    # Freeze base model & huge lm_head; tune only the last 2 layers + norm so 8 GB M1 stays fast
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is not None and len(layers) > 2:
        for param in model.parameters():
            param.requires_grad = False
        for layer in layers[-2:]:
            for param in layer.parameters():
                param.requires_grad = True
        norm_mod = getattr(model.model, "norm", None)
        if norm_mod is not None:
            for param in norm_mod.parameters():
                param.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_m = sum(p.numel() for p in trainable) / 1e6
    print(f"Trainable params for gentle SFT: {trainable_m:.2f}M")

    model.train()
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    for step in range(1, steps + 1):
        idx = (step - 1) % len(samples)
        if idx == 0:
            perm = torch.randperm(len(samples)).tolist()
        seq = samples[perm[idx]].unsqueeze(0).to(device)
        out = model(input_ids=seq, labels=seq)
        loss = out.loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % 20 == 0 or step == steps:
            print(f"step {step:3d}/{steps} | loss {loss.item():.4f}")

    model.eval()
    save_hf_checkpoint(out_path, base_model, model, tokenizer)
    print(f"Saved fine-tuned model to {out_path}")
