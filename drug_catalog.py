"""
Drug ↔ active ingredient lookup built from the Orange Book aggregate.

Search supports brand (e.g. Plavix) and/or ingredient (e.g. Clopidogrel Bisulfate)
without fetching FDA APIs — useful for picking the folder name used under downloads/.
"""
from __future__ import annotations

import os
import re
from typing import Optional

import pandas as pd

from orange_book_aggregate import (
    DEFAULT_AGG_DIR,
    _clean_appl_cell,
    _column_map,
    _find_aggregate_products_source,
    _read_products_table,
    _rename_standard_products,
)

DATA_DIR = os.environ.get("REG_DATA_DIR", "data")
INDEX_BASENAME = "drug_ingredient_index.parquet"


def drug_ingredient_index_path() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, INDEX_BASENAME)


def build_drug_ingredient_index(
    aggregate_dir: Optional[str] = None,
    *,
    output_path: Optional[str] = None,
) -> str:
    """
    Read full Orange Book products (Excel or products.txt), normalize columns,
    write a deduplicated parquet: Trade_Name, Ingredient, Appl No, Applicant (if present).
    """
    base = aggregate_dir or os.environ.get("ORANGE_BOOK_AGGREGATE_DIR", DEFAULT_AGG_DIR)
    out = output_path or drug_ingredient_index_path()
    prod_path, prod_kind = _find_aggregate_products_source(base)
    if not prod_path:
        raise FileNotFoundError(
            f"No Orange Book products file in `{base}`. Add OrangeBook_Final_Merged.xlsx or products.txt."
        )

    raw = _read_products_table(prod_path, prod_kind)
    cmap = _column_map(raw)
    if not cmap.get("appl_no"):
        raise ValueError("Orange Book file has no application number column.")

    std = _rename_standard_products(raw, cmap)
    cols = ["Trade_Name", "Ingredient", "Appl No"]
    for c in cols:
        if c not in std.columns:
            raise ValueError(f"Expected column {c!r} after normalizing Orange Book columns.")
    opt = "Applicant" if "Applicant" in std.columns else None
    use = cols + ([opt] if opt else [])

    d = std[use].copy()
    d["Appl No"] = d["Appl No"].map(_clean_appl_cell)
    d["Trade_Name"] = d["Trade_Name"].astype(str).str.strip()
    d["Ingredient"] = d["Ingredient"].astype(str).str.strip()
    d = d.loc[(d["Trade_Name"] != "") | (d["Ingredient"] != "")]
    d = d.loc[d["Appl No"] != ""]
    d = d.drop_duplicates()
    d = d.sort_values(by=["Trade_Name", "Ingredient", "Appl No"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    d.to_parquet(out, index=False)
    return out


def ensure_drug_ingredient_index(aggregate_dir: Optional[str] = None) -> Optional[str]:
    path = drug_ingredient_index_path()
    if os.path.isfile(path):
        return path
    try:
        return build_drug_ingredient_index(aggregate_dir=aggregate_dir)
    except (OSError, FileNotFoundError, ValueError):
        return None


def _norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def search_drug_ingredient(
    *,
    trade_name: str = "",
    ingredient: str = "",
    index_path: Optional[str] = None,
    limit: int = 500,
) -> pd.DataFrame:
    """
    Filter the relationship table by brand and/or ingredient (substring, case-insensitive).
    Either filter may be empty (not both empty from UI — still returns empty if no index).
    """
    path = index_path
    if not path or not os.path.isfile(path):
        path = ensure_drug_ingredient_index()
    if not path or not os.path.isfile(path):
        return pd.DataFrame(columns=["Trade_Name", "Ingredient", "Appl No", "Applicant"])

    df = pd.read_parquet(path)
    nt = _norm_q(trade_name)
    ni = _norm_q(ingredient)

    m = pd.Series(True, index=df.index)
    if nt:
        m &= df["Trade_Name"].astype(str).str.lower().str.contains(re.escape(nt), na=False)
    if ni:
        m &= df["Ingredient"].astype(str).str.lower().str.contains(re.escape(ni), na=False)

    out = df.loc[m]
    if limit > 0:
        out = out.head(limit)
    return out.reset_index(drop=True)
