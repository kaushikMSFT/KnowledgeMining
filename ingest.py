"""Unified drug-level ingest: Orange Book, CSV slice, PDF downloads, manifest."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from drug_normalize import drug_slug, slice_psg_dissol_csv
from downloader import get_drug_docs
from orange_book_aggregate import slice_orange_book_for_drug

PSG_DISSOL_CSV = os.path.join("psg_dissol", "psg_dissolution_guidance.csv")


def ingest_drug(
    drug_name: str,
    *,
    brand_name: Optional[str] = None,
    active_ingredient: Optional[str] = None,
    run_downloads: bool = True,
    psg_dissol_csv: str = PSG_DISSOL_CSV,
) -> Dict[str, Any]:
    """
    Scrape/fetch at drug level, persist Orange Book tables and PSG-dissolution slice, write manifest.

    ``drug_name`` is the ``downloads/{drug_name}`` folder key (typically proprietary name if present,
    otherwise active ingredient). Optional ``brand_name`` / ``active_ingredient`` refine Orange Book
    matching (OR across terms) and regulatory API queries.

    Manifest path: downloads/{drug_name}/manifest.json
    Orange Book: orange/{slug}/*.parquet
    PSG-dissolution slice: downloads/{drug_name}/metadata/psg_dissol_slice.csv
    """
    slug = drug_slug(drug_name)
    base_dl = os.path.join("downloads", drug_name)
    meta_dir = os.path.join(base_dl, "metadata")
    os.makedirs(meta_dir, exist_ok=True)
    orange_dir = os.path.join("orange", slug)
    os.makedirs(orange_dir, exist_ok=True)

    brand_s = (brand_name or "").strip()
    ing_s = (active_ingredient or "").strip()
    ob_primary = brand_s or drug_name
    ob_extra: List[str] = []
    if ing_s and ing_s.lower() != ob_primary.lower():
        ob_extra.append(ing_s)

    ob_paths: Dict[str, str] = {}
    rld_rs: List[str] = []
    ob_app_numbers: List[str] = []
    ob_meta: Dict[str, Any] = {}

    ob_slice = slice_orange_book_for_drug(
        ob_primary,
        orange_dir,
        additional_match_terms=ob_extra or None,
    )
    ob_paths = ob_slice.get("paths") or {}
    rld_rs = ob_slice.get("rld_rs") or []
    ob_app_numbers = ob_slice.get("app_numbers") or []
    ob_meta = {
        "orange_book_aggregate_dir": ob_slice.get("aggregate_dir"),
        "orange_book_message": ob_slice.get("message"),
        "orange_book_product_file": ob_slice.get("product_file"),
        "orange_book_source_kind": ob_slice.get("product_source_kind"),
        "dailymed_search_names": ob_slice.get("dailymed_search_names") or [],
        "dailymed_brand_names": ob_slice.get("dailymed_brand_names"),
        "dailymed_ingredient_names": ob_slice.get("dailymed_ingredient_names"),
    }

    slice_path = os.path.join(meta_dir, "psg_dissol_slice.csv")
    diss_query = ing_s or brand_s or drug_name
    if os.path.isfile(psg_dissol_csv):
        diss_slice = slice_psg_dissol_csv(diss_query, psg_dissol_csv)
        diss_slice.to_csv(slice_path, index=False)
    else:
        slice_path = ""
        diss_slice = pd.DataFrame()

    doc_results: Dict[str, Any] = {}
    if run_downloads:
        ob_brands = ob_slice.get("dailymed_brand_names")
        ob_ings = ob_slice.get("dailymed_ingredient_names")
        dm_alt = (
            []
            if ob_brands is not None or ob_ings is not None
            else (ob_slice.get("dailymed_search_names") or [])
        )
        api_hints: List[str] = []
        for x in (brand_s, ing_s):
            if x and x.lower() not in {h.lower() for h in api_hints}:
                api_hints.append(x)
        doc_results = get_drug_docs(
            drug_name,
            supplemental_application_numbers=ob_app_numbers,
            rld_rs_app_numbers=rld_rs,
            dailymed_alternate_names=dm_alt,
            dailymed_brand_names=ob_brands,
            dailymed_ingredient_names=ob_ings,
            psg_search_terms=api_hints or None,
            openfda_query_name=brand_s or drug_name,
        )

    # Always list on-disk PDFs for vector index — must match downloader folder names. Legacy path
    # "DrugsFDA" (no @) is still scanned so older runs embed without re-downloading.
    pdf_entries: List[Dict[str, str]] = []
    subdirs = [
        ("Drugs@FDA", "drugs_fda"),
        ("DrugsFDA", "drugs_fda"),
        ("PSG", "psg"),
        ("DailyMed", "dailymed"),
    ]
    seen_pdf: set[tuple[str, str]] = set()
    for folder, doc_type in subdirs:
        d = os.path.join(base_dl, folder)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".pdf"):
                continue
            key = (doc_type, fn.lower())
            if key in seen_pdf:
                continue
            seen_pdf.add(key)
            pdf_entries.append(
                {
                    "path": os.path.join(d, fn),
                    "document_type": doc_type,
                    "filename": fn,
                }
            )

    manifest: Dict[str, Any] = {
        "drug_name": drug_name,
        "search_brand_name": brand_s or None,
        "search_active_ingredient": ing_s or None,
        "slug": slug,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "orange_book": ob_paths,
        "rld_rs_app_numbers": rld_rs,
        "orange_book_application_numbers": ob_app_numbers,
        "orange_book_aggregate_dir": ob_meta.get("orange_book_aggregate_dir"),
        "orange_book_message": ob_meta.get("orange_book_message"),
        "orange_book_product_file": ob_meta.get("orange_book_product_file"),
        "orange_book_source_kind": ob_meta.get("orange_book_source_kind"),
        "dailymed_search_names": ob_meta.get("dailymed_search_names"),
        "dailymed_brand_names": ob_meta.get("dailymed_brand_names"),
        "dailymed_ingredient_names": ob_meta.get("dailymed_ingredient_names"),
        "psg_dissol_slice_csv": slice_path if slice_path and os.path.isfile(slice_path) else None,
        "psg_dissol_row_count": int(len(diss_slice)),
        "psg_cder_index_json": doc_results.get("PSG_metadata_path"),
        "openfda_ndas": doc_results.get("NDAs_openfda_only") or doc_results.get("NDAs", []),
        "merged_application_numbers": doc_results.get("NDAs", []),
        "dailymed_setids": doc_results.get("SetIDs", []),
        "downloaded_filenames": {
            "Drugs@FDA": doc_results.get("Drugs@FDA", []),
            "PSG": doc_results.get("ProductSpecificGuidances", []),
            "DailyMed": doc_results.get("DailyMed", []),
        },
        "drugsfda_attempts": doc_results.get("DrugsFDA_attempts", []),
        "pdfs": pdf_entries,
    }

    manifest_path = os.path.join(base_dl, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    manifest["manifest_path"] = manifest_path
    return manifest


def load_manifest(drug_name: str) -> Optional[Dict[str, Any]]:
    path = os.path.join("downloads", drug_name, "manifest.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
