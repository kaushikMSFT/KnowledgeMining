"""Drug name normalization for filesystem paths and CSV joins."""
import re
from typing import List

import pandas as pd


def drug_slug(drug_name: str) -> str:
    if not drug_name or not str(drug_name).strip():
        return "unknown"
    s = str(drug_name).strip()
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE)
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "unknown")[:200]


def _norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s.lower().strip())


def slice_psg_dissol_csv(
    drug_name: str,
    csv_path: str,
    drug_column: str = "Drug Name",
) -> pd.DataFrame:
    """Return rows from dissolution/PSG guidance CSV matching drug_name (substring, case-insensitive)."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if drug_column not in df.columns:
        return pd.DataFrame()
    q = _norm_name(drug_name)
    if not q:
        return pd.DataFrame()
    names = df[drug_column].astype(str)

    def matches(cell: str) -> bool:
        c = _norm_name(cell)
        return q in c or c in q or q == c

    mask = names.apply(matches)
    return df.loc[mask].copy()


def merge_candidate_names(manifest_ndas: List[str], rld_rs: List[str], drug_name: str) -> List[str]:
    """Collect human-readable identifiers for disambiguation UI."""
    seen = []
    for x in [drug_name] + list(manifest_ndas or []) + list(rld_rs or []):
        if x and str(x) not in seen:
            seen.append(str(x))
    return seen
