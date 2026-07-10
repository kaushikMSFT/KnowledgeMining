"""Regulatory input catalog: aggregate (full-corpus) vs drug-scoped sources."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class InputSource:
    key: str
    display_name: str
    scope: str  # "aggregate" or "drug"
    primary_url: str
    description: str
    local_path_hint: Optional[str] = None


# Aggregate: one shared dataset; UI shows once — RAG uses per-drug *slice* where applicable (not re-fetched per query).
# Drug: fetched or filtered per drug name.
SOURCE_CATALOG: List[InputSource] = [
    InputSource(
        key="psg_dissolution_csv",
        display_name="Dissolution methods / PSG dissolution (tabular CSV)",
        scope="aggregate",
        primary_url="https://www.accessdata.fda.gov/scripts/cder/dissolution/index.cfm",
        description="Full guidance table shipped locally as psg_dissolution_guidance.csv; ingest filters rows for the selected drug only.",
        local_path_hint="psg_dissol/psg_dissolution_guidance.csv",
    ),
    InputSource(
        key="orange_book",
        display_name="Orange Book (FDA published data files)",
        scope="aggregate",
        primary_url="https://www.fda.gov/drugs/drug-approvals-and-databases/orange-book-data-files",
        description="Place FDA Orange Book zip extract or `OrangeBook_Final_Merged.xlsx` under orange_book_aggregate/; ingest filters rows per drug.",
        local_path_hint="orange_book_aggregate/OrangeBook_Final_Merged.xlsx",
    ),
    InputSource(
        key="drugs_fda",
        display_name="Drugs@FDA (labels, reviews, approval docs)",
        scope="drug",
        primary_url="https://www.accessdata.fda.gov/drugsatfda_docs/",
        description="PDFs from Drugs@FDA (DAF overview) using application numbers (OpenFDA + Orange Book).",
        local_path_hint="downloads/{drug}/Drugs@FDA/*.pdf",
    ),
    InputSource(
        key="psg_pdf",
        display_name="Product-Specific Guidances (FDA listing PDFs)",
        scope="drug",
        primary_url="https://www.fda.gov/drugs/guidances-drugs/product-specific-guidances-generic-drug-development",
        description="HTML listing scraped for PDF links matching the drug name.",
        local_path_hint="downloads/{drug}/PSG/*.pdf",
    ),
    InputSource(
        key="dailymed",
        display_name="DailyMed (SPL / label PDF)",
        scope="drug",
        primary_url="https://dailymed.nlm.nih.gov/dailymed/",
        description="setIds from DailyMed API; PDFs downloaded per drug.",
        local_path_hint="downloads/{drug}/DailyMed/*.pdf",
    ),
]


def aggregate_sources() -> List[InputSource]:
    return [s for s in SOURCE_CATALOG if s.scope == "aggregate"]


def drug_scoped_sources() -> List[InputSource]:
    return [s for s in SOURCE_CATALOG if s.scope == "drug"]
