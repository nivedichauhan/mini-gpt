# MiniGPT

A local LLM playground and Transformer implementation in PyTorch—combining a **from-scratch decoder-only GPT + Byte-Level BPE tokenizer** with **gentle fine-tuning of open-weights instruction models (`Qwen2.5-0.5B-Instruct`)**, **live web search**, and a **streaming web UI** designed for Apple Silicon (`mps`), CUDA, or CPU.

## Features

- **From-Scratch GPT Core (`model.py`, `tokenizer.py`):**
  - Decoder-only Transformer (`MiniGPT`) with multi-head causal self-attention, Pre-LayerNorm, GELU MLP, residual connections, weight tying, and temperature/top-$k$ sampling.
  - Pure-Python **Byte-Level BPE (`BPETokenizer`)** and character (`CharTokenizer`) tokenizers trained from scratch.
- **Two-Stage Training & Fine-Tuning (`train.py`, `hf_backend.py`):**
  - Pretrain `MiniGPT` from scratch on custom text or TinyStories (`download_data.py`), and fine-tune with `--init-from`.
  - Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` (`--smart`) on custom `User:` / `Assistant:` pairs in `data/chat.txt`, freezing lower layers + `lm_head` so training fits comfortably in 8 GB unified memory.
- **Live Web Search (`web_search.py`):**
  - Zero-API-key **Wikipedia + DuckDuckGo** lookup that automatically activates for factual questions and skips casual chat (`"hi"`, `"thanks"`, jokes, stories), returning clickable source citations.
- **Local Web Playground (`app.py`, `web/index.html`):**
  - Zero-dependency Python `ThreadingHTTPServer` with Server-Sent Events (SSE) token streaming.
  - Saved conversation history (`localStorage`) with live search across titles and messages.
  - Markdown & fenced code-block rendering, checkpoint auto-reload, `Chat` vs `Complete` modes, and live Temperature / Max tokens / Top-K sliders.

## Project Structure

- `model.py` — From-scratch PyTorch Transformer (`GPTConfig`, `CausalSelfAttention`, `MLP`, `Block`, `MiniGPT`)
- `tokenizer.py` — From-scratch `BPETokenizer` and `CharTokenizer`
- `train.py` — Training CLI supporting from-scratch pretraining, `--init-from` SFT, and `--smart` Hugging Face fine-tuning
- `hf_backend.py` — Pretrained model loading, memory-light SFT, and `TextIteratorStreamer` generation
- `web_search.py` — Parallel Wikipedia + DuckDuckGo snippet retrieval with `should_search_web()` query filtering
- `app.py` — Local HTTP + SSE streaming server with thread-safe checkpoint hot-reloading
- `web/index.html` — Single-file chat UI with search history, source links, Markdown rendering, and settings drawer
- `chat.py` — Interactive Terminal chat REPL (`You > ` / `Bot > `)
- `generate.py` — Single-prompt CLI text generator
- `download_data.py` — Downloads a clean slice of TinyStories into `data/stories.txt`
- `data/chat.txt` & `data/input.txt` — Starter dialogue and story datasets

## Quickstart

```bash
# 1. Create and activate a Python virtual environment (Python 3.13 recommended on macOS)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Option 1: Train & run the smart local assistant (`Qwen2.5-0.5B-Instruct`)

```bash
# Fine-tune on data/chat.txt and save to checkpoints/one.pt
python train.py --smart --steps 20 --lr 1e-5

# Start the web UI
python app.py
```

Open **http://127.0.0.1:8000** in your browser.

### Option 2: Train a MiniGPT model 100% from scratch

```bash
# Optional: download ~3 MB of TinyStories into data/stories.txt
python download_data.py --max-mb 3.0

# Pretrain a 1.99M-parameter BPE MiniGPT from scratch
python train.py --data data/stories.txt --out checkpoints/one.pt --tokenizer bpe --vocab-size 1024 --n-layer 4 --n-head 4 --n-embd 192 --steps 2000

# Optional: fine-tune on data/chat.txt
python train.py --data data/chat.txt --init-from checkpoints/one.pt --out checkpoints/one.pt --lr 5e-5 --batch-size 16 --steps 300

# Launch the web UI (or Terminal chat with `python chat.py`)
python app.py
```

## Teaching Custom Q&A

Add pairs to `data/chat.txt` using capitalized `User:` and `Assistant:` labels separated by a blank line:

```text
User: Who built this?
Assistant: I was built as a local MiniGPT project in PyTorch.
```

Then re-run `python train.py --smart --steps 20 --lr 1e-5` and click **Reload checkpoint** in Settings.
