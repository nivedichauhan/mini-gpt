"""Local web server & UI for testing and chatting with MiniGPT checkpoints."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any

import torch

from hf_backend import load_hf_checkpoint, stream_hf_generate
from model import GPTConfig, MiniGPT
from tokenizer import Tokenizer, load_tokenizer
from train import pick_device
from web_search import search_web_context, should_search_web

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
WEB_INDEX = BASE_DIR / "web" / "index.html"


class CheckpointManager:
    """Thread-safe loader and cache for trained MiniGPT checkpoints."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._lock = threading.Lock()
        self._current_name: str | None = None
        self._current_mtime: float | None = None
        self._backend: str = "minigpt"
        self._model: Any = None
        self._tokenizer: Any = None
        self._meta: dict[str, Any] | None = None

    def list_checkpoints(self) -> list[str]:
        if not CHECKPOINTS_DIR.exists():
            return []
        return sorted(p.name for p in CHECKPOINTS_DIR.glob("*.pt") if p.is_file())

    def default_name(self) -> str | None:
        names = self.list_checkpoints()
        for preferred in ("one.pt", "chat.pt", "ckpt.pt"):
            if preferred in names:
                return preferred
        return names[0] if names else None

    def load(self, name: str) -> dict[str, Any]:
        safe_name = Path(name).name
        ckpt_path = CHECKPOINTS_DIR / safe_name
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint '{safe_name}' not found in checkpoints/")

        mtime = ckpt_path.stat().st_mtime
        with self._lock:
            if (
                self._current_name == safe_name
                and self._current_mtime == mtime
                and self._meta is not None
            ):
                return self._meta

            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            if checkpoint.get("type") == "hf":
                model, tokenizer, meta = load_hf_checkpoint(checkpoint, self.device)
                meta["name"] = safe_name
                self._backend = "hf"
                self._current_name = safe_name
                self._current_mtime = mtime
                self._model = model
                self._tokenizer = tokenizer
                self._meta = meta
                return self._meta

            config = GPTConfig(**checkpoint["config"])
            tokenizer = load_tokenizer(checkpoint["tokenizer"])
            model = MiniGPT(config).to(self.device)
            model.load_state_dict(checkpoint["model_state"])
            model.eval()

            n_params = sum(p.numel() for p in model.parameters())
            self._backend = "minigpt"
            self._current_name = safe_name
            self._current_mtime = mtime
            self._model = model
            self._tokenizer = tokenizer
            self._meta = {
                "name": safe_name,
                "backend": "minigpt",
                "device": str(self.device),
                "params": n_params,
                "params_m": round(n_params / 1e6, 2),
                "vocab_size": config.vocab_size,
                "block_size": config.block_size,
                "n_layer": config.n_layer,
                "n_head": config.n_head,
                "n_embd": config.n_embd,
            }
            return self._meta

    def ensure_loaded(self, requested: str | None = None) -> dict[str, Any]:
        target = requested or self._current_name or self.default_name()
        if target is None:
            raise FileNotFoundError("No .pt checkpoints found in checkpoints/. Run train.py first.")
        return self.load(target)

    def stream_tokens(
        self,
        checkpoint_name: str | None,
        prompt_text: str,
        max_tokens: int,
        temperature: float,
        top_k: int,
        stop_markers: tuple[str, ...],
        mode: str = "chat",
        messages: list[dict[str, str]] | None = None,
    ):
        self.ensure_loaded(checkpoint_name)
        with self._lock:
            assert self._model is not None and self._tokenizer is not None
            model = self._model
            tokenizer = self._tokenizer

            if self._backend == "hf":
                yield from stream_hf_generate(
                    model=model,
                    tokenizer=tokenizer,
                    device=self.device,
                    mode=mode,
                    prompt_text=prompt_text,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                )
                return

            skipped = tokenizer.unknown_chars(prompt_text)
            prompt_ids = tokenizer.encode(prompt_text, ignore_unknown=True)
            if not prompt_ids:
                raise ValueError(
                    "None of the characters in your prompt exist in this model's vocabulary."
                )

            prompt_ids = prompt_ids[-model.config.block_size :]
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

            if skipped:
                yield {"skipped": "".join(skipped)}

            generated_ids: list[int] = []
            emitted_len = 0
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

                stop_at = None
                for marker in stop_markers:
                    pos = generated.find(marker)
                    if pos != -1 and (stop_at is None or pos < stop_at):
                        stop_at = pos

                if stop_at is not None:
                    if stop_at > emitted_len:
                        yield {"token": generated[emitted_len:stop_at]}
                    yield {"done": True}
                    return

                safe_end = max(0, len(generated) - max_stop_len)
                if safe_end > emitted_len:
                    yield {"token": generated[emitted_len:safe_end]}
                    emitted_len = safe_end

            generated = tokenizer.decode(generated_ids)
            if len(generated) > emitted_len:
                yield {"token": generated[emitted_len:]}
            yield {"done": True}


def make_handler(manager: CheckpointManager):
    class MiniGPTHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = WEB_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/api/checkpoints":
                checkpoints = manager.list_checkpoints()
                active = None
                error = None
                try:
                    active = manager.ensure_loaded()
                except FileNotFoundError as exc:
                    error = str(exc)
                self._send_json(
                    HTTPStatus.OK,
                    {"checkpoints": checkpoints, "active": active, "error": error},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/api/load":
                try:
                    data = self._read_json()
                    meta = manager.load(str(data.get("checkpoint", "")))
                    self._send_json(HTTPStatus.OK, {"active": meta})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/generate":
                try:
                    data = self._read_json()
                    checkpoint = data.get("checkpoint")
                    mode = data.get("mode", "chat")
                    prompt_text = str(data.get("prompt", ""))
                    messages = data.get("messages")
                    web_search = bool(data.get("web_search", False))
                    max_tokens = max(1, min(int(data.get("max_tokens", 200)), 1000))
                    temperature = max(0.05, min(float(data.get("temperature", 0.7)), 2.0))
                    top_k = max(1, min(int(data.get("top_k", 20)), 100))

                    if not prompt_text.strip() and not messages:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Prompt cannot be empty."})
                        return

                    stop_markers = ("\nUser:", "User:", "\nAssistant:", "\n\n") if mode == "chat" else ()

                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    if web_search:
                        query = ""
                        if isinstance(messages, list) and messages:
                            query = str(messages[-1].get("content", ""))
                        else:
                            query = prompt_text
                        if query.strip() and should_search_web(query.strip()):
                            self.wfile.write(
                                f"data: {json.dumps({'status': 'Searching the web...'})}\n\n".encode("utf-8")
                            )
                            self.wfile.flush()
                            search_res = search_web_context(query.strip())
                            if search_res["sources"]:
                                self.wfile.write(
                                    f"data: {json.dumps({'sources': search_res['sources']})}\n\n".encode("utf-8")
                                )
                                self.wfile.flush()
                                web_ctx = search_res["context_text"]
                                if isinstance(messages, list):
                                    messages = [
                                        {
                                            "role": "system",
                                            "content": (
                                                "You are MiniGPT, a clear, helpful, and honest assistant. "
                                                "Answer the user's question accurately and clearly using the facts below when relevant. "
                                                "Use short bullet points or examples when helpful, and do not invent facts.\n\nFacts:\n" + web_ctx
                                            ),
                                        },
                                        *messages,
                                    ]
                                prompt_text = f"Web facts:\n{web_ctx}\n\n{prompt_text}"
                            else:
                                self.wfile.write(
                                    f"data: {json.dumps({'status': ''})}\n\n".encode("utf-8")
                                )
                                self.wfile.flush()

                    for event in manager.stream_tokens(
                        checkpoint_name=checkpoint,
                        prompt_text=prompt_text,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        stop_markers=stop_markers,
                        mode=mode,
                        messages=messages,
                    ):
                        line = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                except BrokenPipeError:
                    return
                except Exception as exc:
                    try:
                        err = f"data: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8")
                        self.wfile.write(err)
                        self.wfile.flush()
                    except OSError:
                        pass
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return MiniGPTHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MiniGPT web playground.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    manager = CheckpointManager(device)

    try:
        meta = manager.ensure_loaded()
        print(f"Loaded {meta['name']} ({meta['params_m']}M params) on {device}")
    except FileNotFoundError as exc:
        print(f"Warning: {exc}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    url = f"http://{args.host}:{args.port}"
    print(f"MiniGPT Web App running at {url}")
    print("Open that URL in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()
