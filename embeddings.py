"""OpenAI embedding helper with simple batching."""
from __future__ import annotations

import os
from typing import List

from openai import OpenAI

from pdf_chunks import MAX_EMBED_INPUT_CHARS

DEFAULT_MODEL = "text-embedding-3-small"
# Allowed slack after chunking + whitespace normalization (must stay ≤ 8192 tokens).
_EMBED_HARD_MAX_CHARS = MAX_EMBED_INPUT_CHARS + 2000


def get_client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI()


def embed_texts(texts: List[str], *, model: str = DEFAULT_MODEL, batch_size: int = 64) -> List[List[float]]:
    if not texts:
        return []
    for i, t in enumerate(texts):
        if len(t) > _EMBED_HARD_MAX_CHARS:
            raise ValueError(
                f"Embedding input {i} has length {len(t)} chars (max {_EMBED_HARD_MAX_CHARS}). "
                "PDF chunking should cap chunk size; see MAX_EMBED_INPUT_CHARS in pdf_chunks."
            )
    client = get_client()
    all_vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        for d in sorted(resp.data, key=lambda x: x.index):
            all_vectors.append(d.embedding)
    return all_vectors
