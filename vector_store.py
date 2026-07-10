"""Chroma persistent vector store keyed by drug and source file."""
from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings

from embeddings import DEFAULT_MODEL, embed_texts
from pdf_chunks import TextChunk, pdf_to_chunks

CHROMA_DIR = os.environ.get("CHROMA_DATA_DIR", "chroma_data")
COLLECTION = "regulatory_pdf_chunks"


def _client():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))


def get_collection():
    return _client().get_or_create_collection(name=COLLECTION, metadata={"embedding_model": DEFAULT_MODEL})


def delete_embeddings_for_drug(drug_name: str) -> None:
    """Remove all chunked PDF embeddings for this drug (e.g. before a full rebuild)."""
    if not drug_name or not str(drug_name).strip():
        return
    col = get_collection()
    col.delete(where={"drug_name": str(drug_name).strip()})


def chunk_id(drug_name: str, path: str, chunk_index: int) -> str:
    h = hashlib.sha256(f"{drug_name}|{path}|{chunk_index}".encode()).hexdigest()[:32]
    return h


def _tabular_sources_for_manifest(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Structured metadata tables used in RAG context (not vectorized as PDF chunks)."""
    rows: List[Dict[str, Any]] = []
    ob = manifest.get("orange_book") or {}
    labels = {
        "products": ("Orange Book — products", "Orange Book (FDA CDER)"),
        "patents": ("Orange Book — patents", "Orange Book (FDA CDER)"),
        "exclusivities": ("Orange Book — exclusivity", "Orange Book (FDA CDER)"),
    }
    for key, (table_label, source_name) in labels.items():
        pth = ob.get(key)
        if pth and os.path.isfile(pth):
            rows.append(
                {
                    "table_name": table_label,
                    "source_data_name": source_name,
                    "path": pth,
                    "vectorized": False,
                }
            )
    csv_path = manifest.get("psg_dissol_slice_csv")
    if csv_path and os.path.isfile(csv_path):
        rows.append(
            {
                "table_name": "PSG dissolution guidance (drug slice)",
                "source_data_name": "Dissolution methods / PSG dissolution CSV (aggregate file, per-drug slice)",
                "path": csv_path,
                "vectorized": False,
            }
        )
    return rows


def index_manifest_pdfs(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Chunk + embed all PDFs in manifest; upsert into Chroma. Returns summary with per-PDF chunk counts and tabular sources."""
    drug_name = manifest.get("drug_name") or ""
    col = get_collection()
    pdfs: List[Dict[str, str]] = manifest.get("pdfs") or []

    pdf_summaries: List[Dict[str, Any]] = []
    all_chunks: List[TextChunk] = []

    for p in pdfs:
        path = p.get("path")
        if not path or not os.path.isfile(path):
            pdf_summaries.append(
                {
                    "filename": p.get("filename") or os.path.basename(path or ""),
                    "document_type": p.get("document_type") or "unknown",
                    "chunks": 0,
                    "source_data_name": source_label_for_doc_type(p.get("document_type") or ""),
                    "skipped": True,
                }
            )
            continue
        doc_type = p.get("document_type") or "unknown"
        file_chunks = pdf_to_chunks(path, drug_name, doc_type)
        pdf_summaries.append(
            {
                "filename": p.get("filename") or os.path.basename(path),
                "document_type": doc_type,
                "chunks": len(file_chunks),
                "source_data_name": source_label_for_doc_type(doc_type),
                "skipped": False,
            }
        )
        all_chunks.extend(file_chunks)

    tabular = _tabular_sources_for_manifest(manifest)

    if not all_chunks:
        return {
            "total_chunks": 0,
            "pdf_summaries": pdf_summaries,
            "tabular_sources": tabular,
        }

    texts = [c.text for c in all_chunks]
    vectors = embed_texts(texts)
    ids = [chunk_id(drug_name, c.source_path, c.chunk_index) for c in all_chunks]

    metadatas: List[Dict[str, Any]] = []
    for c in all_chunks:
        metadatas.append(
            {
                "drug_name": drug_name,
                "document_type": c.document_type,
                "source_path": c.source_path,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "chunk_index": c.chunk_index,
            }
        )

    col.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
    return {
        "total_chunks": len(all_chunks),
        "pdf_summaries": pdf_summaries,
        "tabular_sources": tabular,
    }


def source_label_for_doc_type(document_type: str) -> str:
    mapping = {
        "drugs_fda": "Drugs@FDA",
        "psg": "Product-Specific Guidances (FDA)",
        "dailymed": "DailyMed",
    }
    return mapping.get(document_type, document_type or "PDF")


def query_pdf_chunks(
    drug_name: str,
    query: str,
    *,
    n_results: int = 4,
) -> List[Dict[str, Any]]:
    col = get_collection()
    qvec = embed_texts([query])[0]
    res = col.query(
        query_embeddings=[qvec],
        n_results=n_results,
        where={"drug_name": drug_name},
        include=["documents", "metadatas", "distances"],
    )
    acc: List[Dict[str, Any]] = []
    ids_list = res.get("ids") or [[]]
    docs_list = res.get("documents") or [[]]
    meta_list = res.get("metadatas") or [[]]
    dist_list = res.get("distances") or [[]]
    for i, _id in enumerate(ids_list[0] if ids_list else []):
        acc.append(
            {
                "id": _id,
                "text": docs_list[0][i] if docs_list and docs_list[0] else "",
                "metadata": (meta_list[0][i] if meta_list and meta_list[0] else {}) or {},
                "distance": dist_list[0][i] if dist_list and dist_list[0] else None,
            }
        )
    return acc
