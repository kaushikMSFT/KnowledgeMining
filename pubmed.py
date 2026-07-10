"""
POC: Retrieve a drug's mechanism-of-action information LIVE from PubMed
(via NCBI E-utilities), then use OpenAI with anti-hallucination controls to
extract a step-by-step flow strictly from those abstracts, then generate an
editable Word document with the information as a native flow diagram
(table-based boxes + text arrows -- not a flattened image).

Requirements:
    pip install openai python-docx requests
    export OPENAI_API_KEY=sk-...
    (optional but recommended) export NCBI_API_KEY=...   # raises rate limit
    (optional but recommended) export NCBI_EMAIL=you@example.com  # NCBI asks for this

Run:
    python metformin_poc.py
"""

import json
import os
import time
import xml.etree.ElementTree as ET

import requests
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# The OpenAI SDK is imported lazily inside retrieve_flow_steps() so this file
# can still be imported/tested (e.g. the doc-generation half) without the
# package installed or an API key set.

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


# ---------------------------------------------------------------------------
# STEP 0: LIVE retrieval from PubMed (replaces the hardcoded context) --
# this is the actual grounding source the OpenAI call will be restricted to.
# ---------------------------------------------------------------------------

def fetch_pubmed_abstracts(query, retmax=5):
    """
    Search PubMed for `query`, then fetch title + abstract for the top
    `retmax` results via NCBI E-utilities (esearch -> efetch).

    Returns a list of dicts: {"pmid": str, "title": str, "abstract": str}

    Notes:
      - No API key is required, but NCBI asks you to identify yourself via
        `email`/`tool`, and an api_key (free, from an NCBI account) raises
        your rate limit from 3 req/sec to 10 req/sec.
      - Without retmax capped and a specific query, PubMed can return
        thousands of hits -- always keep retmax small and the query specific
        (e.g. add AND terms) so you're only grounding on a handful of
        directly relevant, human-checkable abstracts.
    """
    api_key = os.getenv("NCBI_API_KEY")
    email = os.getenv("NCBI_EMAIL", "poc-user@example.com")

    # 1) esearch: query -> list of PMIDs
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "sort": "relevance",
        "retmode": "json",
        "email": email,
        "tool": "sun-pharma-poc",
    }
    if api_key:
        search_params["api_key"] = api_key

    search_resp = requests.get(f"{EUTILS_BASE}/esearch.fcgi", params=search_params, timeout=15)
    search_resp.raise_for_status()
    pmids = search_resp.json().get("esearchresult", {}).get("idlist", [])

    if not pmids:
        return []

    time.sleep(0.34)  # stay under NCBI's ~3 req/sec limit without an api_key

    # 2) efetch: PMIDs -> title + abstract (XML)
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "rettype": "abstract",
        "retmode": "xml",
        "email": email,
        "tool": "sun-pharma-poc",
    }
    if api_key:
        fetch_params["api_key"] = api_key

    fetch_resp = requests.get(f"{EUTILS_BASE}/efetch.fcgi", params=fetch_params, timeout=15)
    fetch_resp.raise_for_status()

    root = ET.fromstring(fetch_resp.text)
    results = []
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        title_el = article.find(".//ArticleTitle")
        abstract_parts = article.findall(".//AbstractText")

        pmid = pmid_el.text if pmid_el is not None else "unknown"
        title = "".join(title_el.itertext()) if title_el is not None else "(no title)"
        abstract = " ".join("".join(p.itertext()) for p in abstract_parts).strip()

        if abstract:  # skip records with no abstract text -- nothing to ground on
            results.append({"pmid": pmid, "title": title, "abstract": abstract})

    return results


def build_context_from_pubmed(articles):
    """
    Format fetched PubMed articles into the labeled context block the OpenAI
    extraction step is restricted to. Each source is tagged with its real
    PMID so every step in the final document can be traced back to an
    actual, checkable PubMed record.
    """
    blocks = []
    for a in articles:
        blocks.append(f"[Source PMID:{a['pmid']} - {a['title']}]\n{a['abstract']}")
    return "\n\n".join(blocks)


# Fallback context used only if PubMed is unreachable (e.g. offline dev/test)
# so the rest of the pipeline stays runnable end-to-end. In production you
# should treat a failed PubMed fetch as a hard stop, not silently fall back.
_FALLBACK_CONTEXT = """
[Source PMID:33562253 - Cellular and Molecular Mechanisms of Metformin Action]
Metformin inhibits mitochondrial complex I, leading to reductions in
hepatocellular energy charge, which triggers downstream events including
AMPK activation, fructose 1,6-bisphosphatase inhibition, and inhibition of
glucagon signaling, collectively suppressing hepatic gluconeogenesis.

[Source PMID:32340335 - The Metformin Mechanism on Gluconeogenesis and AMPK
Activation: The Metabolite Perspective]
Metformin accumulates in mitochondria due to its positive charge at
physiological pH, causing inhibition of the respiratory chain at Complex 1.
This results in compromised adenine nucleotide phosphorylation potential and
a rise in AMP, promoting activation of the energy sensor AMPK.

[Source PMID:30026792 - Molecular Mechanisms of Metformin for Diabetes and
Cancer Treatment]
Metformin inhibits hepatic gluconeogenesis through phosphorylation of CREB
binding protein (CBP) via AMPK, leading to dissociation of the
CREB-CBP-CRTC2 transcription complex and downregulation of gluconeogenic
genes such as G6Pase and PEPCK, reducing hepatic glucose output.

[Source PMID:20577053 - Metformin inhibits hepatic gluconeogenesis in mice
independently of the LKB1/AMPK pathway via a decrease in hepatic energy
state]
In mice lacking AMPK in the liver, the hypoglycemic effect of metformin was
maintained, indicating the glucose-lowering effect can occur through an
AMPK-independent, energy-charge-driven mechanism as well.
"""


# ---------------------------------------------------------------------------
# STEP 1: Grounded retrieval with anti-hallucination controls
# ---------------------------------------------------------------------------

def retrieve_flow_steps(drug_name: str, context: str, model: str = "gpt-4o") -> dict:
    """
    Extract an ordered mechanism-of-action flow STRICTLY from the provided
    context. This is a retrieval-grounded call, not open-ended generation.

    Anti-hallucination measures used here:
      1. temperature=0            -> deterministic, minimizes creative drift
      2. explicit "context only"  -> instructed to ignore outside/world knowledge
      3. forced structured JSON   -> every step must carry a literal source label,
                                      making unsupported steps visible/auditable
      4. "insufficient_context"   -> model must admit gaps instead of filling them
      5. a second verification call (see verify_steps_against_context) that
         re-checks every step against the same context -- this is the
         actor/critic pattern used to catch anything that slipped through
    """
    from openai import OpenAI
    client = OpenAI()

    system_prompt = (
        "You are a scientific documentation assistant. You must extract "
        "information STRICTLY from the provided context. Do not use outside "
        "knowledge, do not fill gaps with plausible-sounding detail. If the "
        "context does not contain enough information for a field, write "
        "\"insufficient_context\" for that field instead of guessing. Every "
        "step must cite the exact source label (e.g. 'Source 1') it came from."
    )

    user_prompt = f"""Context:
{context}

Task: Extract a short, ordered, step-by-step mechanism-of-action flow for
{drug_name}, suitable for a flow diagram (5-7 steps max). Return ONLY valid
JSON in this schema, nothing else:

{{
  "drug": "string",
  "steps": [
    {{"step_number": 1, "title": "<=6 words", "detail": "<=25 words", "source": "Source N"}}
  ]
}}"""

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def verify_steps_against_context(steps_json: dict, context: str, model: str = "gpt-4o") -> dict:
    """
    Second pass: a separate 'critic' call re-checks each extracted step
    against the source context and flags anything not actually supported.
    This mirrors the actor-critic / reviewer-agent pattern -- don't accept
    a drafting model's own self-report as sufficient; verify independently.
    """
    from openai import OpenAI
    client = OpenAI()

    check_prompt = f"""Context:
{context}

Extracted steps (JSON):
{json.dumps(steps_json, indent=2)}

For each step, judge strictly against the context above -- do not use
outside knowledge. Return ONLY valid JSON:
{{"checks": [{{"step_number": 1, "supported": true, "note": "short reason"}}]}}"""

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "user", "content": check_prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# STEP 2: Generate an editable Word document (table-based boxes + text
# arrows -- every element stays a real, editable Word object, nothing is a
# flattened image).
# ---------------------------------------------------------------------------

def _shade_cell(cell, hex_color: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def _add_box(doc: Document, title: str, detail: str, source: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.rows[0].cells[0]
    cell.width = Inches(4.5)
    _shade_cell(cell, "DCE6F1")

    p_title = cell.paragraphs[0]
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run(title)
    r_title.bold = True
    r_title.font.size = Pt(12)

    p_detail = cell.add_paragraph()
    p_detail.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_detail = p_detail.add_run(detail)
    r_detail.font.size = Pt(10)

    p_source = cell.add_paragraph()
    p_source.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_source = p_source.add_run(f"[{source}]")
    r_source.italic = True
    r_source.font.size = Pt(8)
    r_source.font.color.rgb = RGBColor(0x60, 0x60, 0x60)


def _add_arrow(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("\u2193")  # down arrow -- plain text, fully editable
    run.font.size = Pt(20)
    run.bold = True


def generate_flow_diagram_doc(steps_json: dict, context: str, output_path: str) -> str:
    doc = Document()
    doc.add_heading(f"{steps_json['drug']} \u2014 mechanism of action", level=1)
    doc.add_paragraph(
        "The flow below is built from native Word tables and text runs. "
        "Every box and arrow can be clicked into, edited, resized, or "
        "reworded directly in Word -- nothing here is a flattened image."
    )

    steps = steps_json["steps"]
    for i, step in enumerate(steps):
        _add_box(
            doc,
            f"Step {step['step_number']}: {step['title']}",
            step["detail"],
            step["source"],
        )
        if i < len(steps) - 1:
            _add_arrow(doc)

    doc.add_heading("Sources", level=2)
    for line in context.strip().split("\n\n"):
        label_line = line.strip().split("\n")[0]
        if label_line.startswith("["):
            doc.add_paragraph(label_line.strip("[]"))

    doc.save(output_path)
    return output_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_pipeline_context(drug_name: str, pubmed_query: str, retmax: int = 5) -> str:
    """
    Fetch live PubMed abstracts for `pubmed_query`. Falls back to a fixed
    sample context ONLY if the PubMed fetch fails outright (e.g. no network
    access) or returns zero results, so this script stays runnable for
    testing. In a real pipeline, treat a failed fetch as a hard stop --
    generating a document on a silent fallback is exactly the kind of gap
    a reviewer should catch, not paper over.
    """
    try:
        articles = fetch_pubmed_abstracts(pubmed_query, retmax=retmax)
    except requests.RequestException as e:
        print(f"PubMed fetch failed ({e}) -- using fallback sample context.")
        return _FALLBACK_CONTEXT

    if not articles:
        print("PubMed query returned no abstracts -- using fallback sample context.")
        return _FALLBACK_CONTEXT

    print(f"Fetched {len(articles)} PubMed abstracts for '{pubmed_query}':")
    for a in articles:
        print(f"  PMID {a['pmid']}: {a['title']}")

    return build_context_from_pubmed(articles)


if __name__ == "__main__":
    DRUG_NAME = "Metformin"
    PUBMED_QUERY = "metformin AND mechanism of action AND AMPK"

    context = build_pipeline_context(DRUG_NAME, PUBMED_QUERY, retmax=5)

    if os.getenv("OPENAI_API_KEY"):
        result = retrieve_flow_steps(DRUG_NAME, context)
        checks = verify_steps_against_context(result, context)
        print("Verification report:", json.dumps(checks, indent=2))
        unsupported = [c for c in checks["checks"] if not c["supported"]]
        if unsupported:
            print("WARNING: unsupported steps found, review before publishing:", unsupported)
    else:
        # Fallback so this script is runnable end-to-end without an API key,
        # using the same structure the model call would have returned.
        print("OPENAI_API_KEY not set -- using a pre-extracted sample instead of calling OpenAI.")
        result = {
            "drug": "Metformin",
            "steps": [
                {"step_number": 1, "title": "Mitochondrial accumulation", "detail": "Metformin accumulates in mitochondria due to its positive charge at physiological pH.", "source": "Source PMID:32340335"},
                {"step_number": 2, "title": "Complex I inhibition", "detail": "Inhibits the mitochondrial respiratory chain at Complex I.", "source": "Source PMID:32340335"},
                {"step_number": 3, "title": "Energy charge falls", "detail": "Reduces hepatocellular energy charge and adenine nucleotide phosphorylation potential.", "source": "Source PMID:33562253"},
                {"step_number": 4, "title": "AMPK activation", "detail": "Rising AMP activates the energy-sensing kinase AMPK.", "source": "Source PMID:32340335"},
                {"step_number": 5, "title": "CBP phosphorylation", "detail": "AMPK phosphorylates CREB binding protein, dissociating the CREB-CBP-CRTC2 complex.", "source": "Source PMID:30026792"},
                {"step_number": 6, "title": "Gluconeogenic genes downregulated", "detail": "G6Pase and PEPCK expression fall, reducing hepatic glucose output.", "source": "Source PMID:30026792"},
            ],
        }

    output_file = generate_flow_diagram_doc(result, context, "metformin_moa_flow.docx")
    print(f"Document written to {output_file}")