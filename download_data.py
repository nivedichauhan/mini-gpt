"""Download a clean slice of TinyStories for from-scratch pretraining."""

from __future__ import annotations

import argparse
from pathlib import Path
import ssl
import subprocess
import urllib.error
import urllib.request

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download TinyStories slice.")
    parser.add_argument("--out", type=Path, default=Path("data/stories.txt"))
    parser.add_argument("--max-mb", type=float, default=3.0)
    return parser.parse_args()


def fetch_prefix_bytes(url: str, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            while total < max_bytes:
                chunk = resp.read(min(65536, max_bytes - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
        return b"".join(chunks)
    except urllib.error.URLError as exc:
        if not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise

    # Python.org macOS builds sometimes lack root CA certs; curl uses macOS system trust store.
    proc = subprocess.Popen(
        ["curl", "-fsSL", url],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    while total < max_bytes:
        chunk = proc.stdout.read(min(65536, max_bytes - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    proc.stdout.close()
    proc.terminate()
    proc.wait(timeout=5)
    if not chunks:
        raise RuntimeError("curl failed to download TinyStories.")
    return b"".join(chunks)


def main() -> None:
    args = parse_args()
    max_bytes = int(args.max_mb * 1024 * 1024)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading up to {args.max_mb:.1f} MB of TinyStories...")
    raw_bytes = fetch_prefix_bytes(TINYSTORIES_URL, max_bytes)
    raw_text = raw_bytes.decode("utf-8", errors="ignore")
    # Cut cleanly at the last complete story separator so we don't keep a half sentence
    last_sep = raw_text.rfind("<|endoftext|>")
    if last_sep != -1:
        raw_text = raw_text[:last_sep]

    cleaned = raw_text.replace("<|endoftext|>", "\n\n").strip() + "\n"
    args.out.write_text(cleaned, encoding="utf-8")
    print(f"Saved {len(cleaned):,} characters to {args.out}")


if __name__ == "__main__":
    main()
