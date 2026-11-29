"""Document chunking for ingest — ~512 tokens with 64 tokens of overlap.

**Counted with the embedding model's own tokenizer when it is on disk**, which it
is: the encoders service pulls `Qwen/Qwen3-Embedding-0.6B` into
`ENCODERS_MODEL_DIR` on first boot (default `models/encoders` at the repo root)
and reuses it afterwards, so the `tokenizer.json` is a local file and `tokenizers` (the Rust wheel — no torch, no CUDA, ~3 MB) reads
it in milliseconds. Nothing is downloaded and nothing touches the network. (The
quickstart mounts that volume into the encoders service only, so its memory
engine counts ~4 characters per token instead, and `/health` says so.)

If that file is missing the chunker falls back to a **character approximation of
4 characters per token** and `GET /health` says so in plain words
(`chunker: "chars(~4/token, tokenizer not found)"`). A silent fallback would be
the worse failure: chunks would drift over the encoder's 8192-token input limit
and the service would start returning 400s from 8300 with no hint why.

Chunk boundaries prefer a paragraph break, then a sentence end, then a space,
within the last 20% of the window — a chunk cut mid-sentence embeds badly and is
quoted badly in a citation.
"""
from __future__ import annotations

import glob
import os
import re

CHARS_PER_TOKEN = 4  # the usual English rule of thumb; only used in fallback mode


def _find_tokenizer(model_dir: str, model_id: str) -> str | None:
    """`tokenizer.json` for `model_id` inside a huggingface_hub cache directory."""
    repo = "models--" + model_id.replace("/", "--")
    for pattern in (
        os.path.join(model_dir, repo, "snapshots", "*", "tokenizer.json"),
        os.path.join(model_dir, "tokenizer.json"),
        os.path.join(model_dir, "**", "tokenizer.json"),
    ):
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            return hits[0]
    return None


class Chunker:
    def __init__(self, cfg):
        self.size = cfg.chunk_tokens
        self.overlap = cfg.chunk_overlap
        self.tokenizer = None
        self.mode = f"chars(~{CHARS_PER_TOKEN}/token, tokenizer not found)"
        path = _find_tokenizer(cfg.encoders_model_dir, cfg.embedding_model)
        if path:
            try:
                from tokenizers import Tokenizer

                self.tokenizer = Tokenizer.from_file(path)
                self.mode = f"tokenizer:{cfg.embedding_model}"
                self.path = path
            except Exception as exc:  # a bad file must not take the service down
                self.mode = f"chars(~{CHARS_PER_TOKEN}/token, tokenizer load failed: {exc})"
        self.path = path

    # ------------------------------------------------------------------

    def count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        return max(1, len(text) // CHARS_PER_TOKEN)

    def chunk(self, text: str) -> list[str]:
        text = (text or "").strip()
        if not text:
            return []
        if self.tokenizer is not None:
            return self._chunk_tokens(text)
        return self._chunk_chars(text)

    # ------------------------------------------------------------------

    def _chunk_tokens(self, text: str) -> list[str]:
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = enc.ids, enc.offsets
        if len(ids) <= self.size:
            return [text]
        step = max(1, self.size - self.overlap)
        chunks, start = [], 0
        while start < len(ids):
            end = min(start + self.size, len(ids))
            c0 = offsets[start][0]
            c1 = offsets[end - 1][1]
            piece = text[c0:c1]
            if end < len(ids):
                piece = self._trim_to_boundary(piece)
            piece = piece.strip()
            if piece:
                chunks.append(piece)
            if end == len(ids):
                break
            start += step
        return chunks

    def _chunk_chars(self, text: str) -> list[str]:
        size = self.size * CHARS_PER_TOKEN
        overlap = self.overlap * CHARS_PER_TOKEN
        if len(text) <= size:
            return [text]
        step = max(1, size - overlap)
        chunks, start = [], 0
        while start < len(text):
            piece = text[start : start + size]
            if start + size < len(text):
                piece = self._trim_to_boundary(piece)
            piece = piece.strip()
            if piece:
                chunks.append(piece)
            if start + size >= len(text):
                break
            start += step
        return chunks

    @staticmethod
    def _trim_to_boundary(piece: str) -> str:
        """Pull the tail back to the nearest paragraph / sentence / word break in
        the last fifth of the window. Never shortens by more than that."""
        floor = int(len(piece) * 0.8)
        for pattern in (r"\n\s*\n", r"(?<=[.!?])\s", r"\s"):
            spots = [m.end() for m in re.finditer(pattern, piece) if m.end() >= floor]
            if spots:
                return piece[: spots[-1]]
        return piece
