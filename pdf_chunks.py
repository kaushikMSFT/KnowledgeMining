"""Extract text from PDFs, chunk for embedding. OCR is optional (see env OCR_ENABLED)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional

from pypdf import PdfReader


def maybe_apply_ocr_placeholder(pages: List[tuple[int, str]]) -> List[tuple[int, str]]:
    """
    Hook for scanned PDFs. If OCR_ENABLED is set but text is sparse, log guidance.
    Full OCR requires pytesseract, pdf2image, and Poppler (not default dependencies).
    """
    if os.environ.get("OCR_ENABLED", "").lower() not in ("1", "true", "yes"):
        return pages
    total_chars = sum(len(t[1]) for t in pages)
    if total_chars > 200:
        return pages
    print(
        "[OCR] Low extracted text; OCR_ENABLED set — bundle pytesseract/pdf2image/Poppler "
        "and implement OCR in pdf_chunks.maybe_apply_ocr_placeholder."
    )
    return pages


@dataclass
class TextChunk:
    text: str
    page_start: int
    page_end: int
    chunk_index: int
    source_path: str
    document_type: str
    drug_name: str


def extract_pages_text(path: str, max_pages: Optional[int] = None) -> List[tuple[int, str]]:
    reader = PdfReader(path)
    out: List[tuple[int, str]] = []
    n = len(reader.pages)
    limit = min(n, max_pages) if max_pages else n
    for i in range(limit):
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            text = ""
        out.append((i + 1, text))
    return out


# OpenAI embedding models cap a single input at 8192 tokens. Use a conservative char budget
# (dense / non-English text can approach ~3 chars per token).
MAX_EMBED_INPUT_CHARS = 6000


def _split_at_boundary(text: str, limit: int) -> tuple[str, str]:
    """Split text into (head, tail) with head length <= limit, preferring paragraph then word breaks."""
    if len(text) <= limit:
        return text, ""
    head = text[:limit]
    cut = head.rfind("\n\n")
    if cut < limit // 2:
        cut = head.rfind("\n", limit // 3)
    if cut < limit // 2:
        cut = head.rfind(" ", limit // 2)
    if cut < limit // 2:
        cut = limit
    return text[:cut].strip(), text[cut:].strip()


def chunk_text(
    pages: List[tuple[int, str]],
    *,
    overlap_chars: int = 400,
    embed_max_chars: int = MAX_EMBED_INPUT_CHARS,
) -> Iterator[tuple[int, int, str]]:
    """Yield (page_start, page_end, chunk_text). Each chunk is at most embed_max_chars (OpenAI 8192-token limit)."""
    buffer = ""
    page_low: Optional[int] = None
    page_high: Optional[int] = None

    def flush_buffer() -> Iterator[tuple[int, int, str]]:
        nonlocal buffer
        while len(buffer) >= embed_max_chars:
            piece, rest = _split_at_boundary(buffer, embed_max_chars)
            if not piece:
                piece = buffer[:embed_max_chars].strip()
                rest = buffer[embed_max_chars:].strip()
            yield page_low or 1, page_high or 1, piece
            if overlap_chars and len(piece) >= overlap_chars:
                buffer = piece[-overlap_chars:] + ("\n\n" + rest if rest else "")
            else:
                buffer = rest

    for page_num, raw in pages:
        raw = raw.strip()
        if not raw:
            continue
        if page_low is None:
            page_low = page_num
        page_high = page_num
        buffer += ("\n\n" if buffer else "") + raw
        yield from flush_buffer()

    buffer = buffer.strip()
    if buffer:
        yield from flush_buffer()
        if buffer:
            yield page_low or 1, page_high or 1, buffer


def pdf_to_chunks(
    path: str,
    drug_name: str,
    document_type: str,
    ocr_gate: Optional[Callable[[List[tuple[int, str]]], List[tuple[int, str]]]] = None,
) -> List[TextChunk]:
    pages = extract_pages_text(path)
    gate = ocr_gate or maybe_apply_ocr_placeholder
    pages = gate(pages)
    out: List[TextChunk] = []
    for idx, (p0, p1, text) in enumerate(chunk_text(pages)):
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 30:
            continue
        out.append(
            TextChunk(
                text=text,
                page_start=p0,
                page_end=p1,
                chunk_index=idx,
                source_path=os.path.abspath(path),
                document_type=document_type,
                drug_name=drug_name,
            )
        )
    return out
