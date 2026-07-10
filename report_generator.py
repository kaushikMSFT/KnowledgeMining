"""Fixed-question regulatory report generation for any already-scraped drug.

Independent of any live chat session or login: runs the master questionnaire
below through the same per-drug RAG pipeline used by interactive Query
Engine chat (rag_pipeline.answer_query), renders the resulting sectioned
Q&A into a PDF via the shared pdf_export module, and caches both the raw
Q&A (JSON) and the rendered PDF to disk per drug so repeat calls are
instant instead of re-querying OpenAI.

Not wired to any UI yet -- call generate_drug_report(drug_name) directly.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ingest import load_manifest
from pdf_export import sectioned_qa_to_pdf_bytes
from rag_pipeline import answer_query

REPORT_DIR_NAME = "reports"
REPORT_JSON_FILENAME = "report.json"
REPORT_PDF_FILENAME = "report.pdf"
STATUS_FILENAME = "status.json"

# If a status file says "running" but hasn't had a heartbeat update in this
# long, treat it as abandoned (e.g. the server process was restarted mid-job)
# rather than blocking new attempts forever.
STALE_AFTER_SECONDS = 15 * 60

# Wait this long between each question's API call, and retry (with backoff)
# specifically on what looks like a rate-limit error, instead of aborting
# the whole report. A 25-question report already takes minutes end-to-end
# in the background, so a couple seconds of pacing per question is cheap
# insurance against tripping OpenAI's RPM/TPM limits.
DEFAULT_PACE_SECONDS = 2.0
MAX_RETRIES_PER_QUESTION = 4
RETRY_BACKOFF_BASE_SECONDS = 8.0  # waits ~8s, 16s, 32s, 64s across retries


def _looks_like_rate_limit_error(e: Exception) -> bool:
    msg = str(e).lower()
    type_name = type(e).__name__.lower()
    return "rate limit" in msg or "429" in msg or "ratelimit" in type_name or "too many requests" in msg


def _answer_query_with_retry(
    drug_name: str,
    manifest: Dict[str, Any],
    question: str,
    *,
    top_k: int,
    chat_model: Optional[str],
    max_retries: int = MAX_RETRIES_PER_QUESTION,
) -> Dict[str, Any]:
    """Same as rag_pipeline.answer_query, but retries with exponential
    backoff specifically on rate-limit-shaped errors instead of letting a
    single transient 429 abort the whole report. Any other kind of error
    (bad request, auth failure, etc.) is raised immediately -- retrying
    those would just waste time on something that isn't going to fix
    itself.
    """
    attempt = 0
    while True:
        try:
            return answer_query(drug_name, manifest, question, top_k=top_k, chat_model=chat_model)
        except Exception as e:
            attempt += 1
            if attempt > max_retries or not _looks_like_rate_limit_error(e):
                raise
            wait_seconds = RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            time.sleep(wait_seconds)

# Master questionnaire (Medical + Regulatory). Edit questions/sections here
# without touching any calling code -- report generation just iterates this.
REPORT_SECTIONS: List[Dict[str, Any]] = [
    {
        "title": "A. Product Identification & Innovator Mapping",
        "source_note": None,
        "questions": [
            "What is the Reference Listed Drug (RLD) as per FDA?",
            "What is the innovator brand name, dosage form, strength, and route?",
            "Who is the NDA holder / innovator company?",
            "What is the approval date and regulatory pathway (NDA / BLA)?",
            "Are there multiple RLDs or therapeutic equivalents?",
        ],
    },
    {
        "title": "B. Patent & Exclusivity Landscape",
        "source_note": "Source: Orange Book",
        "questions": [
            "What are the listed patents (compound, formulation, method of use)?",
            "What are the patent expiry dates (with/without pediatric exclusivity)?",
            "Are there any Paragraph IV / litigation risks?",
            "What is the regulatory exclusivity (NCE, orphan, 180-day, etc.)?",
            "Are there evergreening strategies (new formulations, polymorphs)?",
        ],
    },
    {
        "title": "C. Ingredient & Composition Analysis",
        "source_note": "Sources: DailyMed + USP",
        "questions": [
            "What is the API (Active Pharmaceutical Ingredient)?",
            "What are the excipients and their functional roles?",
            "Are there critical excipients impacting bioavailability?",
            "What are the USP monographs available for API and excipients?",
            "Are there polymorphs, salts, hydrates involved?",
        ],
    },
    {
        "title": "D. Dissolution & Bioequivalence Strategy",
        "source_note": "Source: FDA Dissolution Methods Database",
        "questions": [
            "Is there a product-specific dissolution method recommended?",
            "What are the media, apparatus, RPM conditions?",
            "Are there multiple dissolution profiles (pH conditions)?",
            "What are the bioequivalence (BE) study requirements?",
            "Are there any biowaiver possibilities (BCS classification)?",
        ],
    },
    {
        "title": "E. Regulatory Filing Strategy",
        "source_note": "Source: Drugs@FDA",
        "questions": [
            "What is the ANDA pathway feasibility?",
            "Are there any prior ANDA approvals or competitors?",
            "What are the labeling differences vs innovator?",
            "Are there any REMS (Risk Evaluation Mitigation Strategy) requirements?",
            "What are the post-marketing commitments?",
        ],
    },
]

# progress_callback(question_num_overall, total_questions, section_title, question_text)
ProgressCallback = Callable[[int, int, str, str], None]


def _report_dir(drug_name: str) -> str:
    return os.path.join("downloads", drug_name, REPORT_DIR_NAME)


def _report_json_path(drug_name: str) -> str:
    return os.path.join(_report_dir(drug_name), REPORT_JSON_FILENAME)


def report_pdf_path(drug_name: str) -> str:
    """Where the cached PDF for this drug's report lives (or would be written)."""
    return os.path.join(_report_dir(drug_name), REPORT_PDF_FILENAME)


def _status_path(drug_name: str) -> str:
    return os.path.join(_report_dir(drug_name), STATUS_FILENAME)


def load_cached_report(drug_name: str) -> Optional[Dict[str, Any]]:
    """Return the cached report dict (sections + metadata) if present on disk, else None."""
    path = _report_json_path(drug_name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def generate_drug_report(
    drug_name: str,
    *,
    sections: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 4,
    chat_model: Optional[str] = None,
    force_refresh: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
    pace_seconds: float = DEFAULT_PACE_SECONDS,
) -> Dict[str, Any]:
    """Generate (or reuse a cached) sectioned regulatory report for one drug.

    Requires only that the drug has already been scraped (manifest.json
    present under downloads/<drug_name>/) -- no login, no live chat session.

    The default questionnaire is REPORT_SECTIONS (5 sections x 5 questions =
    25 sequential answer_query calls on a cold run -- expect roughly 25x a
    single query's latency/cost the first time; cached runs are instant).

    Args:
        drug_name: the downloads/<drug_name> folder key (same as elsewhere
            in this project).
        sections: override REPORT_SECTIONS -- same shape:
            [{"title": str, "source_note": Optional[str], "questions": [str, ...]}, ...]
        top_k: PDF chunks retrieved per question, passed through to
            rag_pipeline.answer_query.
        chat_model: override OPENAI_CHAT_MODEL for this report.
        force_refresh: if True, ignore any cached report.json/report.pdf on
            disk and regenerate (re-queries OpenAI for every question).
        progress_callback: optional callable(question_num, total_questions,
            section_title, question_text) invoked before each question is
            answered -- for UI wiring (e.g. "Q7 of 25 - Section B...") once
            this is bound to a button. No-op if not provided; not called at
            all on a cache hit.

    Returns a dict:
        {
          "drug_name": str,
          "generated_at": str (ISO8601) | None,
          "sections_used": [...],           # the section defs (titles/notes/questions) used
          "sections": [                     # results, same order as sections_used
              {"title": str, "source_note": str | None,
               "turns": [{"question": str, "answer": str, "sources": [...],
                          "timestamp": str}, ...]},
              ...
          ],
          "cached": bool,                   # True if loaded from disk, not regenerated
          "report_json_path": str | None,
          "report_pdf_path": str | None,     # set only if PDF build succeeded
          "pdf_error": str | None,           # set if PDF build failed (Q&A still valid)
          "error": str | None,               # set (sections=[]) if the drug has no manifest
        }
    """
    manifest = load_manifest(drug_name)
    if not manifest:
        return {
            "drug_name": drug_name,
            "generated_at": None,
            "sections_used": [],
            "sections": [],
            "cached": False,
            "report_json_path": None,
            "report_pdf_path": None,
            "pdf_error": None,
            "error": f"No manifest found for '{drug_name}'. Scrape this drug first.",
        }

    if not force_refresh:
        cached = load_cached_report(drug_name)
        if cached:
            cached["cached"] = True
            cached.setdefault("error", None)
            pdf_path = report_pdf_path(drug_name)
            cached["report_pdf_path"] = pdf_path if os.path.isfile(pdf_path) else None
            return cached

    secs = sections or REPORT_SECTIONS
    total_questions = sum(len(s["questions"]) for s in secs)
    result_sections: List[Dict[str, Any]] = []
    q_done = 0

    for sec in secs:
        sec_title = sec.get("title", "")
        turns: List[Dict[str, Any]] = []
        for q in sec["questions"]:
            q_done += 1
            if progress_callback:
                progress_callback(q_done, total_questions, sec_title, q)
            result = _answer_query_with_retry(
                drug_name, manifest, q, top_k=top_k, chat_model=chat_model
            )
            turns.append(
                {
                    "question": q,
                    "answer": result.get("answer", ""),
                    "sources": result.get("sources", []),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )
            if pace_seconds > 0 and q_done < total_questions:
                # Skip the wait after the very last question -- nothing left
                # to pace against.
                time.sleep(pace_seconds)
        result_sections.append(
            {"title": sec_title, "source_note": sec.get("source_note"), "turns": turns}
        )

    report: Dict[str, Any] = {
        "drug_name": drug_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sections_used": secs,
        "sections": result_sections,
        "cached": False,
        "report_json_path": None,
        "report_pdf_path": None,
        "pdf_error": None,
        "error": None,
    }

    report_dir = _report_dir(drug_name)
    os.makedirs(report_dir, exist_ok=True)

    json_path = _report_json_path(drug_name)
    tmp_json_path = json_path + ".tmp"
    with open(tmp_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(tmp_json_path, json_path)
    report["report_json_path"] = json_path

    pdf_bytes, pdf_err = sectioned_qa_to_pdf_bytes(
        title=f"Regulatory Report - {drug_name}",
        username="system",
        drug_name=drug_name,
        sections=result_sections,
    )
    if pdf_bytes is not None:
        pdf_path = report_pdf_path(drug_name)
        tmp_pdf_path = pdf_path + ".tmp"
        with open(tmp_pdf_path, "wb") as f:
            f.write(pdf_bytes)
        os.replace(tmp_pdf_path, pdf_path)
        report["report_pdf_path"] = pdf_path
    else:
        report["pdf_error"] = pdf_err

    return report


def _write_status(drug_name: str, status: Dict[str, Any]) -> None:
    report_dir = _report_dir(drug_name)
    os.makedirs(report_dir, exist_ok=True)
    path = _status_path(drug_name)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def get_report_status(drug_name: str) -> Optional[Dict[str, Any]]:
    """Current status of a drug's report job, read from disk -- works across
    browser sessions/tabs/reloads, unlike st.session_state.

    Returns None if a job has never been started. Otherwise a dict with at
    least a "status" key: "running", "done", "error", or "stale" (was
    "running" but no heartbeat for STALE_AFTER_SECONDS -- likely the server
    process restarted mid-job; safe to start a new attempt).
    """
    path = _status_path(drug_name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            status = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if status.get("status") == "running":
        heartbeat = status.get("heartbeat_at")
        if heartbeat:
            try:
                age = (
                    datetime.now(timezone.utc) - datetime.fromisoformat(heartbeat)
                ).total_seconds()
                if age > STALE_AFTER_SECONDS:
                    status = dict(status)
                    status["status"] = "stale"
            except ValueError:
                pass
    return status


def _run_report_job(
    drug_name: str,
    sections: Optional[List[Dict[str, Any]]],
    top_k: int,
    chat_model: Optional[str],
    force_refresh: bool,
    pace_seconds: float,
) -> None:
    """Runs in a background thread -- must never call any streamlit (st.*)
    function; all progress/results are communicated via the status/report
    files on disk instead of session_state, which a background thread can't
    safely touch and which wouldn't be visible across browser sessions
    anyway.

    The initial "running" status is written synchronously by
    start_report_job() before this thread is even started (see there for
    why) -- this function only writes progress updates and the final
    done/error state.
    """

    def progress_cb(q_num: int, total: int, sec_title: str, q_text: str) -> None:
        _write_status(
            drug_name,
            {
                "status": "running",
                "question_num": q_num,
                "total_questions": total,
                "section_title": sec_title,
                "question_text": q_text,
                "heartbeat_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    try:
        report = generate_drug_report(
            drug_name,
            sections=sections,
            top_k=top_k,
            chat_model=chat_model,
            force_refresh=force_refresh,
            progress_callback=progress_cb,
            pace_seconds=pace_seconds,
        )
        if report.get("error"):
            _write_status(
                drug_name,
                {
                    "status": "error",
                    "message": report["error"],
                    "heartbeat_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        else:
            _write_status(
                drug_name,
                {
                    "status": "done",
                    "heartbeat_at": datetime.now(timezone.utc).isoformat(),
                    "report_pdf_path": report.get("report_pdf_path"),
                    "pdf_error": report.get("pdf_error"),
                },
            )
    except Exception as e:
        # A background thread's exception never reaches Streamlit's own error
        # UI -- without this, a real failure would look identical to "stuck
        # running forever" to anyone polling get_report_status().
        _write_status(
            drug_name,
            {
                "status": "error",
                "message": str(e),
                "heartbeat_at": datetime.now(timezone.utc).isoformat(),
            },
        )


# Guards the check-then-start sequence in start_report_job() below. A single
# global lock (not per-drug) is fine here: the critical section is just a
# couple of file reads/writes, never the actual report generation.
_start_lock = threading.Lock()


def start_report_job(
    drug_name: str,
    *,
    sections: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 4,
    chat_model: Optional[str] = None,
    force_refresh: bool = False,
    pace_seconds: float = DEFAULT_PACE_SECONDS,
) -> Dict[str, Any]:
    """Kick off report generation in a background thread and return immediately.

    Safe to call repeatedly / from a button that might get double-clicked or
    hit from two browser tabs: won't start a duplicate job if one is already
    "running" (per get_report_status), or if a report is already cached
    (unless force_refresh=True). The check-and-start sequence is guarded by
    a lock and writes the initial "running" status synchronously before
    returning, so two near-simultaneous calls can't both slip past the
    "is one already running?" check before either has marked it as running.

    The thread keeps running even if the browser tab that triggered it is
    closed -- it's a plain Python thread in the Streamlit server process,
    not tied to that tab's connection. Poll get_report_status(drug_name)
    to track progress from any page load (including a fresh session), and
    once status is "done", report_pdf_path(drug_name) / load_cached_report(
    drug_name) have the result.

    Returns {"started": bool, "reason": str}, where reason is one of:
    "started", "already_running", "already_cached".
    """
    with _start_lock:
        if not force_refresh:
            existing = load_cached_report(drug_name)
            if existing:
                return {"started": False, "reason": "already_cached"}

        current = get_report_status(drug_name)
        if current and current.get("status") == "running":
            return {"started": False, "reason": "already_running"}

        _write_status(
            drug_name,
            {
                "status": "running",
                "question_num": 0,
                "total_questions": None,
                "section_title": None,
                "question_text": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "heartbeat_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        thread = threading.Thread(
            target=_run_report_job,
            args=(drug_name, sections, top_k, chat_model, force_refresh, pace_seconds),
            daemon=True,
        )
        thread.start()

    return {"started": True, "reason": "started"}