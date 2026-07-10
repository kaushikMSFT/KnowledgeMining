"""
Orange Book from FDA aggregate data files (single corpus, filtered per drug).

Place aggregate files in ``orange_book_aggregate/`` (or ``ORANGE_BOOK_AGGREGATE_DIR``):

- **Excel:** ``OrangeBook_Final_Merged.xlsx`` (or any ``*.xlsx`` with "merge" in the name, or a single .xlsx in the folder)
- **FDA text:** ``products.txt``, ``patent.txt``, ``exclusivity.txt`` (tilde-delimited)

FDA text format: https://www.fda.gov/drugs/drug-approvals-and-databases/orange-book-data-files
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from drug_normalize import _norm_name as norm_drug_token
from orange_psg_logic import get_all_application_numbers, get_rld_rs_application_numbers

DEFAULT_AGG_DIR = "orange_book_aggregate"

PRODUCT_FILES = ("products.txt", "product.txt", "products.csv")
PATENT_FILES = ("patent.txt", "patents.txt")
EXCL_FILES = ("exclusivity.txt",)

PREFERRED_XLSX = (
    "OrangeBook_Final_Merged.xlsx",
    "orangebook_final_merged.xlsx",
)


def _norm_col(c) -> str:
    return re.sub(r"\s+", " ", str(c).strip()).lower().replace(".", "")


def _find_file(directory: str, names: Tuple[str, ...]) -> Optional[str]:
    if not os.path.isdir(directory):
        return None
    lower = {n.lower(): n for n in os.listdir(directory)}
    for name in names:
        if name.lower() in lower:
            return os.path.join(directory, lower[name.lower()])
    return None


def _find_aggregate_products_source(directory: str) -> Tuple[Optional[str], str]:
    """Return (path, kind) with kind 'excel', 'txt', or ''."""
    if not os.path.isdir(directory):
        return None, ""
    for name in PREFERRED_XLSX:
        p = os.path.join(directory, name)
        if os.path.isfile(p):
            return p, "excel"
    for fn in os.listdir(directory):
        fl = fn.lower()
        if fl.endswith(".xlsx") and "merge" in fl:
            return os.path.join(directory, fn), "excel"
    xlsx_files = [f for f in os.listdir(directory) if f.lower().endswith(".xlsx")]
    if len(xlsx_files) == 1:
        return os.path.join(directory, xlsx_files[0]), "excel"
    txt = _find_file(directory, PRODUCT_FILES)
    if txt:
        return txt, "txt"
    return None, ""


def _read_fda_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")
    for sep, enc in (("~", "latin-1"), ("\t", "utf-8"), ("|", "latin-1")):
        try:
            kw = dict(sep=sep, dtype=str, keep_default_na=False, encoding=enc, engine="python")
            try:
                df = pd.read_csv(path, on_bad_lines="skip", **kw)
            except TypeError:
                df = pd.read_csv(path, **kw)
            if len(df.columns) > 1:
                return df
        except Exception:
            continue
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")


def _read_excel_table(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0, engine="openpyxl", dtype=object)
    df = df.fillna("")
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].map(
            lambda x: ""
            if x is None
            or (isinstance(x, float) and (pd.isna(x) or str(x) == "nan"))
            else str(x).strip()
        )
    return out


def _read_products_table(path: str, kind: str) -> pd.DataFrame:
    if kind == "excel":
        return _read_excel_table(path)
    return _read_fda_table(path)


def _clean_appl_cell(v) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    if s.lower() in ("nan", "none", ""):
        return ""
    if re.fullmatch(r"\d+\.0", s):
        return s[:-2]
    return s


def _column_map(df: pd.DataFrame) -> Dict[str, str]:
    inv = {_norm_col(c): c for c in df.columns}
    out = {}

    def pick(*aliases: str) -> Optional[str]:
        for a in aliases:
            k = _norm_col(a)
            if k in inv:
                return inv[k]
        for key, orig in inv.items():
            if all(part in key for part in aliases):
                return orig
        return None

    out["appl_no"] = pick("appl_no", "appl no", "applicationnumber")
    out["trade_name"] = pick("trade_name", "tradename")
    out["ingredient"] = pick("ingredient", "active_ingredient", "activeingredient")
    out["rld"] = pick("rld")
    out["rs"] = pick("rs")
    out["applicant"] = pick("applicant", "applicant_full_name", "applicantfullname")

    if not out.get("appl_no"):
        for key, orig in inv.items():
            if "appl" in key and ("no" in key or "num" in key):
                out["appl_no"] = orig
                break
    if not out.get("trade_name"):
        for key, orig in inv.items():
            if "trade" in key and "name" in key:
                out["trade_name"] = orig
                break
        if not out.get("trade_name"):
            for alt in ("tradename", "brand_name", "brandname", "proprietary_name", "proprietaryname"):
                if alt in inv:
                    out["trade_name"] = inv[alt]
                    break
    if not out.get("ingredient"):
        for key, orig in inv.items():
            if "ingredient" in key:
                out["ingredient"] = orig
                break
        if not out.get("ingredient"):
            for key, orig in inv.items():
                if ("generic" in key or "active" in key) and "name" in key:
                    out["ingredient"] = orig
                    break

    return {k: v for k, v in out.items() if v}


def _rename_standard_products(df: pd.DataFrame, cmap: Dict[str, str]) -> pd.DataFrame:
    d = df.copy()
    ren = {}
    if cmap.get("appl_no"):
        ren[cmap["appl_no"]] = "Appl No"
    if cmap.get("trade_name"):
        ren[cmap["trade_name"]] = "Trade_Name"
    if cmap.get("ingredient"):
        ren[cmap["ingredient"]] = "Ingredient"
    if cmap.get("rld"):
        ren[cmap["rld"]] = "RLD"
    if cmap.get("rs"):
        ren[cmap["rs"]] = "RS"
    if cmap.get("applicant"):
        ren[cmap["applicant"]] = "Applicant"
    d = d.rename(columns=ren)
    return d


def _product_matches_drug(df: pd.DataFrame, drug_name: str) -> pd.Series:
    needle = norm_drug_token(drug_name)
    if not needle:
        return pd.Series(False, index=df.index)
    mask = pd.Series(False, index=df.index)
    named_cols: List[str] = []
    for c in df.columns:
        nc = _norm_col(c)
        if "product" in nc and "no" in nc:
            continue
        if "appl" in nc and ("no" in nc or nc == "appl_type" or nc.endswith("appl type")):
            continue
        if any(
            k in nc
            for k in (
                "trade",
                "brand",
                "proprietary",
                "ingredient",
                "generic",
                "drug",
                "substance",
                "molecule",
                "active",
            )
        ):
            named_cols.append(c)
    for col in named_cols:
        s = df[col].astype(str).str.lower().str.replace(r"\s+", " ", regex=True)
        mask = mask | s.str.contains(re.escape(needle), na=False) | s.map(
            lambda x, nd=needle: bool(nd in x or (len(x) > 2 and x in nd))
        )
    return mask


def _slice_patent_rows_from_merged(products_slice: pd.DataFrame) -> pd.DataFrame:
    if products_slice.empty or "Appl No" not in products_slice.columns:
        return pd.DataFrame()
    pat_cols = [c for c in products_slice.columns if "patent" in _norm_col(c)]
    if not pat_cols:
        return pd.DataFrame()
    sub = products_slice[["Appl No"] + pat_cols].copy()
    empty = sub[pat_cols].eq("").all(axis=1)
    sub = sub.loc[~empty]
    return _ensure_patent_number_col(sub) if not sub.empty else sub


def _slice_excl_rows_from_merged(products_slice: pd.DataFrame) -> pd.DataFrame:
    if products_slice.empty or "Appl No" not in products_slice.columns:
        return pd.DataFrame()
    exc_cols = [c for c in products_slice.columns if "exclu" in _norm_col(c)]
    if not exc_cols:
        return pd.DataFrame()
    sub = products_slice[["Appl No"] + exc_cols].copy()
    empty = sub[exc_cols].eq("").all(axis=1)
    sub = sub.loc[~empty]
    return _ensure_exclusivity_code_col(sub) if not sub.empty else sub


def _ensure_patent_number_col(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Patent Number" in df.columns:
        return df
    d = df.copy()
    for col in d.columns:
        nc = _norm_col(col)
        if "patent" in nc and ("no" in nc or "num" in nc):
            return d.rename(columns={col: "Patent Number"})
    return d


def _ensure_exclusivity_code_col(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Exclusivity Code" in df.columns:
        return df
    d = df.copy()
    for col in d.columns:
        nc = _norm_col(col)
        if "exclu" in nc and "code" in nc:
            return d.rename(columns={col: "Exclusivity Code"})
    return d


def _dailymed_name_hints_from_products_slice(products_slice: pd.DataFrame) -> List[str]:
    """Trade / ingredient strings from OB slice to widen DailyMed API lookup."""
    if products_slice is None or products_slice.empty:
        return []
    names: List[str] = []
    for col in ("Trade_Name", "Ingredient"):
        if col not in products_slice.columns:
            continue
        for v in products_slice[col].astype(str):
            s = str(v).strip()
            if not s or s.lower() in ("nan", "none"):
                continue
            names.append(s)
    seen: set[str] = set()
    out: List[str] = []
    for n in names:
        k = n.lower()
        if k not in seen:
            seen.add(k)
            out.append(n)
    return out[:24]


def _dailymed_brand_names_from_slice(products_slice: pd.DataFrame) -> List[str]:
    if products_slice is None or products_slice.empty or "Trade_Name" not in products_slice.columns:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for v in products_slice["Trade_Name"].astype(str):
        s = str(v).strip()
        if not s or s.lower() in ("nan", "none") or s.lower() in seen:
            continue
        seen.add(s.lower())
        out.append(s)
    return out


def _dailymed_ingredient_names_from_slice(products_slice: pd.DataFrame) -> List[str]:
    if products_slice is None or products_slice.empty or "Ingredient" not in products_slice.columns:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for v in products_slice["Ingredient"].astype(str):
        s = str(v).strip()
        if not s or s.lower() in ("nan", "none") or s.lower() in seen:
            continue
        seen.add(s.lower())
        out.append(s)
    return out


def _read_clean_sheet_or_none(path: str, sheet_name: str) -> Optional[pd.DataFrame]:
    """Read one sheet by name, same cell-cleaning as _read_excel_table. None if sheet absent."""
    try:
        df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl", dtype=object)
    except ValueError:
        return None
    df = df.fillna("")
    for c in df.columns:
        df[c] = df[c].map(
            lambda x: ""
            if x is None
            or (isinstance(x, float) and (pd.isna(x) or str(x) == "nan"))
            else str(x).strip()
        )
    return df


def load_full_orange_book_metadata(aggregate_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Load the ENTIRE Orange Book aggregate corpus (all approved drugs) -- no per-drug
    filtering. Mirrors slice_orange_book_for_drug()'s source discovery, but:

      - Merged-Excel form (Products_Clean / Patents_Clean / Exclusivity_Clean
        sheets, e.g. OrangeBook_Final_Merged.xlsx): reads the three small "clean"
        sheets directly and left-joins them in-memory on Appl_No. This reproduces
        the same rows as that workbook's pre-exploded Unified_Merged sheet, but in
        ~15s instead of ~5 minutes, since we avoid re-reading ~428k already-duplicated
        rows through openpyxl.
      - Plain FDA text form (products.txt / patent.txt / exclusivity.txt):
        reads each file in full (no drug filter) and performs the equivalent join.

    Falls back to a single unjoined products table if the expected patent/exclusivity
    sheets or files aren't found alongside the products source.
    """
    base = aggregate_dir or os.environ.get("ORANGE_BOOK_AGGREGATE_DIR", DEFAULT_AGG_DIR)
    prod_path, prod_kind = _find_aggregate_products_source(base)
    if not prod_path:
        return {
            "dataframe": pd.DataFrame(),
            "source_path": None,
            "message": (
                f"No Orange Book file in `{base}`. Add `OrangeBook_Final_Merged.xlsx` "
                "or FDA `products.txt` (+ optional patent.txt, exclusivity.txt)."
            ),
        }

    patents: Optional[pd.DataFrame] = None
    excl: Optional[pd.DataFrame] = None

    if prod_kind == "excel":
        products = _read_clean_sheet_or_none(prod_path, "Products_Clean")
        if products is not None:
            patents = _read_clean_sheet_or_none(prod_path, "Patents_Clean")
            excl = _read_clean_sheet_or_none(prod_path, "Exclusivity_Clean")
        else:
            # Not the expected 3-sheet layout -- fall back to sheet 0, unjoined.
            products = _read_excel_table(prod_path)
    else:
        raw_products = _read_fda_table(prod_path)
        cmap = _column_map(raw_products)
        products = _rename_standard_products(raw_products, cmap)
        pat_path = _find_file(base, PATENT_FILES)
        excl_path = _find_file(base, EXCL_FILES)
        if pat_path:
            raw_pat = _read_fda_table(pat_path)
            patents = _rename_standard_products(raw_pat, _column_map(raw_pat))
        if excl_path:
            raw_excl = _read_fda_table(excl_path)
            excl = _rename_standard_products(raw_excl, _column_map(raw_excl))

    appl_col = "Appl_No" if "Appl_No" in products.columns else ("Appl No" if "Appl No" in products.columns else None)
    if appl_col == "Appl No":
        products = products.rename(columns={"Appl No": "Appl_No"})
        appl_col = "Appl_No"
    if appl_col:
        products["Appl_No"] = products["Appl_No"].map(_clean_appl_cell)

    merged = products
    if appl_col and patents is not None and not patents.empty and "Appl_No" in patents.columns:
        pat_j = patents.rename(
            columns={"Appl_Type": "Appl_Type_Patent", "Product_No": "Product_No_Patent"}
        )
        merged = merged.merge(pat_j, on="Appl_No", how="left")
    if appl_col and excl is not None and not excl.empty and "Appl_No" in excl.columns:
        excl_j = excl.rename(
            columns={"Appl_Type": "Appl_Type_Exclusivity", "Product_No": "Product_No_Exclusivity"}
        )
        merged = merged.merge(excl_j, on="Appl_No", how="left")

    return {
        "dataframe": merged,
        "source_path": os.path.abspath(prod_path),
        "product_row_count": len(products),
        "merged_row_count": len(merged),
        "message": (
            f"Loaded {len(products)} product rows -> {len(merged)} rows after "
            "patent/exclusivity join (all approved drugs, no filter)."
        ),
    }


def slice_orange_book_for_drug(
    drug_name: str,
    output_dir: str,
    *,
    aggregate_dir: Optional[str] = None,
    additional_match_terms: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Load aggregate OB files, filter product rows to ``drug_name``, join patents/exclusivity
    by application number, write parquet under ``output_dir``.

    ``additional_match_terms`` are OR-ed with ``drug_name`` (e.g. active ingredient + brand).
    """
    base = aggregate_dir or os.environ.get("ORANGE_BOOK_AGGREGATE_DIR", DEFAULT_AGG_DIR)
    os.makedirs(output_dir, exist_ok=True)

    prod_path, prod_kind = _find_aggregate_products_source(base)
    pat_path = _find_file(base, PATENT_FILES)
    excl_path = _find_file(base, EXCL_FILES)

    result: Dict[str, Any] = {
        "aggregate_dir": os.path.abspath(base),
        "product_file": prod_path,
        "product_source_kind": prod_kind,
        "patent_file": pat_path,
        "exclusivity_file": excl_path,
        "paths": {},
        "rld_rs": [],
        "app_numbers": [],
        "dailymed_search_names": [],
        "dailymed_brand_names": None,
        "dailymed_ingredient_names": None,
        "message": "",
    }

    if not prod_path:
        result["message"] = (
            f"No Orange Book file in `{base}`. "
            "Add `OrangeBook_Final_Merged.xlsx` or FDA `products.txt` (+ optional patent.txt, exclusivity.txt)."
        )
        return result

    try:
        raw_products = _read_products_table(prod_path, prod_kind)
    except Exception as e:
        result["message"] = f"Failed to read Orange Book source: {e}"
        return result

    cmap = _column_map(raw_products)
    appl_col_orig = cmap.get("appl_no")
    if not appl_col_orig:
        result["message"] = "Could not find an application number column in the Orange Book file (e.g. Appl_No / Appl No)."
        return result

    products_std = _rename_standard_products(raw_products, cmap)
    match_mask = _product_matches_drug(products_std, drug_name)
    primary_norm = str(drug_name or "").strip().lower()
    for raw in additional_match_terms or []:
        t = str(raw).strip()
        if not t or t.lower() == primary_norm:
            continue
        match_mask = match_mask | _product_matches_drug(products_std, t)
    products_slice = products_std.loc[match_mask].copy()
    if products_slice.empty:
        result["message"] = (
            f"No Orange Book rows matched `{drug_name}`. "
            "Try ingredient, brand name, or a shorter substring."
        )

    if not products_slice.empty and "Appl No" in products_slice.columns:
        products_slice["Appl No"] = products_slice["Appl No"].map(_clean_appl_cell)

    if not products_slice.empty and "Appl No" in products_slice.columns:
        apps_series = products_slice["Appl No"]
    elif not products_slice.empty:
        apps_series = products_slice[appl_col_orig].map(_clean_appl_cell)
    else:
        apps_series = pd.Series(dtype=str)
    appl_set = {str(a).strip() for a in apps_series.dropna() if str(a).strip()}
    expanded_appl = set(appl_set)
    for s in appl_set:
        d = "".join(re.findall(r"\d+", s))
        if d:
            expanded_appl.add(d)
            expanded_appl.add(d.zfill(6))
    appl_set = expanded_appl

    patents_slice = pd.DataFrame()
    if pat_path and appl_set:
        try:
            pat_raw = _read_fda_table(pat_path)
            pc = _column_map(pat_raw)
            if pc.get("appl_no"):
                ac = pc["appl_no"]
                pv = pat_raw[ac].astype(str).str.strip()
                p_digits = pv.map(lambda x: "".join(re.findall(r"\d+", x)))
                pat_mask = pv.isin(appl_set) | p_digits.isin(appl_set)
                patents_slice = pat_raw.loc[pat_mask].copy()
                patents_slice = _rename_standard_products(patents_slice, pc)
                patents_slice = _ensure_patent_number_col(patents_slice)
        except Exception as e:
            print(f"[WARN] Orange Book patents load: {e}")

    if patents_slice.empty and prod_kind == "excel" and not products_slice.empty:
        patents_slice = _slice_patent_rows_from_merged(products_slice)

    exclus_slice = pd.DataFrame()
    if excl_path and appl_set:
        try:
            ex_raw = _read_fda_table(excl_path)
            ec = _column_map(ex_raw)
            if ec.get("appl_no"):
                ac = ec["appl_no"]
                ev = ex_raw[ac].astype(str).str.strip()
                e_digits = ev.map(lambda x: "".join(re.findall(r"\d+", x)))
                ex_mask = ev.isin(appl_set) | e_digits.isin(appl_set)
                exclus_slice = ex_raw.loc[ex_mask].copy()
                exclus_slice = _rename_standard_products(exclus_slice, ec)
                exclus_slice = _ensure_exclusivity_code_col(exclus_slice)
        except Exception as e:
            print(f"[WARN] Orange Book exclusivity load: {e}")

    if exclus_slice.empty and prod_kind == "excel" and not products_slice.empty:
        exclus_slice = _slice_excl_rows_from_merged(products_slice)

    def save(df: Optional[pd.DataFrame], fname: str, key: str):
        if df is None or df.empty:
            return
        pth = os.path.join(output_dir, fname)
        df.to_parquet(pth, index=False)
        result["paths"][key] = pth

    save(products_slice, "products.parquet", "products")
    save(patents_slice, "patents.parquet", "patents")
    save(exclus_slice, "exclusivities.parquet", "exclusivities")

    rld_rs: List[str] = []
    apps: List[str] = []
    if not products_slice.empty and "Appl No" in products_slice.columns:
        rld_rs = get_rld_rs_application_numbers(products_slice)
        apps = get_all_application_numbers(products_slice)
    result["rld_rs"] = rld_rs
    result["app_numbers"] = apps
    if not products_slice.empty:
        result["dailymed_brand_names"] = _dailymed_brand_names_from_slice(products_slice)
        result["dailymed_ingredient_names"] = _dailymed_ingredient_names_from_slice(products_slice)
        result["dailymed_search_names"] = _dailymed_name_hints_from_products_slice(products_slice)
    if not result["message"] and not products_slice.empty:
        result["message"] = (
            f"Orange Book slice: {len(products_slice)} product rows, "
            f"{len(patents_slice)} patent rows, {len(exclus_slice)} exclusivity rows."
        )
    return result