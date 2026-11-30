"""Tokenizers implemented from scratch: character-level and byte-level BPE."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Protocol

# Splits text into word/number/punctuation pieces with optional leading space,
# matching the GPT-style pre-tokenization pattern so merges stay word-aligned.
_WORD_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


class Tokenizer(Protocol):
    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str, ignore_unknown: bool = False) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def unknown_chars(self, text: str) -> list[str]: ...

    def to_dict(self) -> dict: ...


class CharTokenizer:
    """Maps individual characters to integer token IDs and back."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(list(text))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def unknown_chars(self, text: str) -> list[str]:
        return sorted({ch for ch in text if ch not in self.stoi})

    def encode(self, text: str, ignore_unknown: bool = False) -> list[int]:
        if ignore_unknown:
            return [self.stoi[ch] for ch in text if ch in self.stoi]
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            raise ValueError(f"Unknown character(s) in input: {set(unknown)!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def to_dict(self) -> dict:
        return {"type": "char", "chars": self.chars}

    @classmethod
    def from_dict(cls, data: dict) -> CharTokenizer:
        return cls(data["chars"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        return cls.from_dict(json.loads(Path(path).read_text()))


class BPETokenizer:
    """Byte-level Byte-Pair Encoding (BPE) tokenizer trained from scratch."""

    def __init__(self, merges: list[tuple[int, int]]) -> None:
        # Tokens 0..255 are raw UTF-8 bytes; merges create IDs 256..256+len(merges)-1
        self.merges = [tuple(pair) for pair in merges]
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: 256 + idx for idx, pair in enumerate(self.merges)
        }
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for idx, (a, b) in enumerate(self.merges):
            self.vocab[256 + idx] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def unknown_chars(self, text: str) -> list[str]:
        # Byte-level BPE can represent every UTF-8 character.
        return []

    @classmethod
    def from_text(
        cls,
        text: str,
        vocab_size: int = 1024,
        sample_chars: int = 400_000,
    ) -> BPETokenizer:
        if vocab_size < 256:
            raise ValueError("BPE vocab_size must be at least 256.")

        sample = text[:sample_chars]
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for piece in _WORD_PATTERN.findall(sample):
            chunk_counts[tuple(piece.encode("utf-8"))] += 1

        merges: list[tuple[int, int]] = []
        num_merges = vocab_size - 256

        for merge_idx in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for chunk, freq in chunk_counts.items():
                if len(chunk) < 2:
                    continue
                for i in range(len(chunk) - 1):
                    pair_counts[(chunk[i], chunk[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break

            new_id = 256 + merge_idx
            merges.append(best_pair)

            # Apply the winning merge across unique word chunks
            a, b = best_pair
            updated_counts: Counter[tuple[int, ...]] = Counter()
            for chunk, freq in chunk_counts.items():
                if len(chunk) < 2 or a not in chunk or b not in chunk:
                    updated_counts[chunk] += freq
                    continue
                merged: list[int] = []
                i = 0
                n = len(chunk)
                while i < n:
                    if i < n - 1 and chunk[i] == a and chunk[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(chunk[i])
                        i += 1
                updated_counts[tuple(merged)] += freq
            chunk_counts = updated_counts

        return cls(merges)

    @lru_cache(maxsize=16384)
    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break

            a, b = best_pair
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(best_rank)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return tuple(ids)

    def encode(self, text: str, ignore_unknown: bool = False) -> list[int]:
        out: list[int] = []
        for piece in _WORD_PATTERN.findall(text):
            out.extend(self._encode_piece(piece))
        return out

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "type": "bpe",
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> BPETokenizer:
        return cls([(a, b) for a, b in data["merges"]])


def load_tokenizer(data: dict) -> Tokenizer:
    if data.get("type") == "bpe":
        return BPETokenizer.from_dict(data)
    return CharTokenizer.from_dict(data)
