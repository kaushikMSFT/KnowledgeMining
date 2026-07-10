"""Hybrid RAG: vector retrieval over PDF chunks + structured metadata string; OpenAI chat."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from embeddings import get_client
from metadata_query import build_metadata_context, filter_metadata_for_keywords
from output_format import format_query_answer_body
from vector_store import query_pdf_chunks, source_label_for_doc_type

DEFAULT_CHAT_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini")
DEFAULT_TOP_K = 4


def pdf_reference_line(md: Dict[str, Any]) -> str:
    """Debug / internal line with page span (not shown as end-user source list)."""
    doc_type = (md.get("document_type") or "unknown") if isinstance(md, dict) else "unknown"
    src = source_label_for_doc_type(str(doc_type))
    base = os.path.basename(str(md.get("source_path") or ""))
    p0 = md.get("page_start", "?")
    p1 = md.get("page_end", p0)
    pages = str(p0) if p0 == p1 else f"{p0}-{p1}"
    return f"{src} | {base} | p.{pages}"


def build_sources_list(
    pdf_hits: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    End-user source lines: Source label + basename only (no page/chunk metadata).
    Includes retrieved PDFs (deduped) and tabular artifacts from the manifest when present.
    """
    seen: set[tuple[str, str]] = set()
    rows: List[Dict[str, str]] = []
    for h in pdf_hits:
        md = h.get("metadata") or {}
        dt = str(md.get("document_type") or "")
        fn = os.path.basename(str(md.get("source_path") or ""))
        if not fn:
            continue
        src = source_label_for_doc_type(dt)
        key = (src, fn.lower())
        if key in seen:
            continue
        seen.add(key)
        rows.append({"source": src, "filename": fn})

    ob = manifest.get("orange_book") or {}
    for key, src_label in (
        ("products", "Orange Book (FDA CDER)"),
        ("patents", "Orange Book (FDA CDER)"),
        ("exclusivities", "Orange Book (FDA CDER)"),
    ):
        pth = ob.get(key)
        if pth and os.path.isfile(pth):
            fn = os.path.basename(pth)
            k = (src_label, fn.lower())
            if k not in seen:
                seen.add(k)
                rows.append({"source": src_label, "filename": fn})

    csv_path = manifest.get("psg_dissol_slice_csv")
    if csv_path and os.path.isfile(csv_path):
        fn = os.path.basename(csv_path)
        diss_src = "Dissolution methods / PSG guidance (tabular)"
        k = (diss_src, fn.lower())
        if k not in seen:
            seen.add(k)
            rows.append({"source": diss_src, "filename": fn})

    return rows


def answer_query(
    drug_name: str,
    manifest: Dict[str, Any],
    user_query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    chat_model: Optional[str] = None,
) -> Dict[str, Any]:
    client = get_client()
    model = chat_model or DEFAULT_CHAT_MODEL

    meta_full = build_metadata_context(manifest)
    refined = filter_metadata_for_keywords(manifest, user_query.lower())
    meta_block = refined if refined is not None else meta_full

    pdf_hits = query_pdf_chunks(drug_name, user_query, n_results=top_k)
    doc_block = "\n\n".join(
        f"--- Excerpt {i + 1} ---\n{h.get('text', '')}"
        for i, h in enumerate(pdf_hits)
    )

    system = (
        "You are a regulatory information assistant. Use ONLY the provided tabular excerpts "
        "and numbered PDF excerpts.\n"
        "Respond with markdown bullet points (each factual point as '- …'). "
        "Be concise. Do not name or quote PDF filenames, page numbers, excerpt numbers, "
        "or tabular dataset names in your bullets. Do not say 'the table', 'Orange Book', "
        "'PSG CSV', or similar source identifiers in the bullets.\n"
        "Do not include a Sources, References, or citations section; stop after the last bullet.\n"
        "If information is missing from the excerpts, add a bullet that says so."
    )
    user_msg = (
        f"User question: {user_query}\n\n"
        f"--- Tabular regulatory excerpts ---\n{meta_block}\n\n"
        f"--- Retrieved document excerpts (numbered for your use only; do not cite by number) ---\n{doc_block}"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    raw = resp.choices[0].message.content or ""
    text = format_query_answer_body(raw)
    sources = build_sources_list(pdf_hits, manifest)

    return {
        "answer": text,
        "sources": sources,
        "pdf_chunks_used": pdf_hits,
        "metadata_preview_chars": len(meta_block),
        "model": model,
    }
