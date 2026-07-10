"""Plain PDF builder for Q&A content.

No Streamlit dependency -- reusable by both the interactive Query Engine
session export (app.py) and the fixed-question report generator
(report_generator.py), which runs headless with no live chat session.
"""
from __future__ import annotations

import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def _pdf_ascii_safe(text: str) -> str:
    return "".join(c if ord(c) < 128 else "?" for c in (text or ""))


def _pdf_write_wrapped(pdf, text: str, *, line_height: float, chars_per_line: int = 95) -> None:
    """Write text as short, pre-wrapped lines via simple cell() calls.

    Deliberately avoids fpdf2's multi_cell() built-in word-wrapping -- on
    some installed fpdf2 versions that wraps at an unexpectedly narrow
    width and silently drops everything past the first wrapped line
    (visible as text cut off mid-word, e.g. "Produ", "Ther"). Wrapping
    in plain Python first means fpdf2 only ever has to place a single
    short line at a time, which has no such failure mode.
    """
    safe_text = _pdf_ascii_safe(text)
    paragraphs = safe_text.split("\n") if safe_text else [""]
    for para in paragraphs:
        wrapped = textwrap.wrap(
            para, width=chars_per_line, break_long_words=True, break_on_hyphens=False
        ) or [""]
        for line in wrapped:
            try:
                pdf.cell(0, line_height, text=line, new_x="LMARGIN", new_y="NEXT")
            except TypeError:
                # Older fpdf2: no text=/new_x=/new_y= kwargs -- fall back to txt=/ln=.
                pdf.cell(0, line_height, txt=line, ln=1)


def sectioned_qa_to_pdf_bytes(
    *,
    title: str,
    username: str,
    drug_name: str,
    sections: List[Dict[str, Any]],
) -> Tuple[Optional[bytes], Optional[str]]:
    """Build a PDF from a list of sections, each with a title, an optional
    source note, and a list of {"question": ..., "answer": ...} turns.

    sections: [{"title": str, "source_note": Optional[str], "turns": [...]}]

    Same return contract as qa_turns_to_pdf_bytes: (pdf_bytes, error_message).
    """
    total_turns = sum(len(s.get("turns") or []) for s in sections)
    if total_turns == 0:
        return None, "No Q&A turns to export."

    try:
        from fpdf import FPDF
    except ImportError:
        return None, "fpdf2 is not installed."

    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=14)
        pdf.add_page()
        pdf.set_font("helvetica", "B", 14)
        _pdf_write_wrapped(pdf, title, line_height=8, chars_per_line=80)
        pdf.ln(1)
        pdf.set_font("helvetica", size=10)
        _pdf_write_wrapped(pdf, f"User: {username}", line_height=6)
        _pdf_write_wrapped(pdf, f"Product: {drug_name}", line_height=6)
        _pdf_write_wrapped(
            pdf, f"Exported: {datetime.now(timezone.utc).isoformat()}", line_height=6
        )
        pdf.ln(3)

        q_counter = 0
        for section in sections:
            turns = section.get("turns") or []
            if not turns:
                continue
            pdf.set_font("helvetica", "B", 13)
            _pdf_write_wrapped(pdf, section.get("title", ""), line_height=7, chars_per_line=85)
            source_note = section.get("source_note")
            if source_note:
                pdf.set_font("helvetica", "I", 9)
                _pdf_write_wrapped(pdf, source_note, line_height=5, chars_per_line=95)
            pdf.ln(2)
            for turn in turns:
                q_counter += 1
                pdf.set_font("helvetica", "B", 11)
                _pdf_write_wrapped(pdf, f"Q{q_counter}: {turn.get('question', '')}", line_height=7)
                pdf.set_font("helvetica", size=10)
                _pdf_write_wrapped(pdf, turn.get("answer", ""), line_height=6)
                pdf.ln(3)
            pdf.ln(2)

        out = pdf.output()
    except Exception as e:
        return None, str(e)

    if isinstance(out, str):
        return out.encode("latin-1", errors="replace"), None
    if isinstance(out, (bytearray, bytes)):
        result = bytes(out)
        return (result, None) if result else (None, "PDF build produced no bytes.")
    return None, "Unexpected output type from fpdf2."


def qa_turns_to_pdf_bytes(
    *,
    title: str,
    username: str,
    drug_name: str,
    turns: List[Dict[str, Any]],
) -> Tuple[Optional[bytes], Optional[str]]:
    """Build a PDF from a list of {"question": ..., "answer": ...} turns.

    Returns (pdf_bytes, error_message):
      - (bytes, None) on success
      - (None, "No Q&A turns to export.") if turns is empty
      - (None, "fpdf2 is not installed.") if the fpdf2 package is missing
      - (None, "<exception text>") if PDF generation itself failed
    Callers decide how to surface each case (e.g. Streamlit caption vs.
    a backend report-generation error field).
    """
    if not turns:
        return None, "No Q&A turns to export."

    try:
        from fpdf import FPDF
    except ImportError:
        return None, "fpdf2 is not installed."

    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=14)
        pdf.add_page()
        pdf.set_font("helvetica", "B", 14)
        _pdf_write_wrapped(pdf, title, line_height=8, chars_per_line=80)
        pdf.ln(2)
        pdf.set_font("helvetica", size=10)
        _pdf_write_wrapped(pdf, f"User: {username}", line_height=6)
        _pdf_write_wrapped(pdf, f"Product: {drug_name}", line_height=6)
        _pdf_write_wrapped(
            pdf, f"Exported: {datetime.now(timezone.utc).isoformat()}", line_height=6
        )
        pdf.ln(4)
        for i, turn in enumerate(turns, start=1):
            pdf.set_font("helvetica", "B", 11)
            _pdf_write_wrapped(pdf, f"Q{i}: {turn.get('question', '')}", line_height=7)
            pdf.set_font("helvetica", size=10)
            _pdf_write_wrapped(pdf, turn.get("answer", ""), line_height=6)
            pdf.ln(3)

        # `dest=` has been a no-op in fpdf2 since 2.3.0 and is slated for
        # removal -- call output() with no args, the current API for
        # "return the built PDF in memory" across all recent versions.
        out = pdf.output()
    except Exception as e:
        return None, str(e)

    if isinstance(out, str):
        return out.encode("latin-1", errors="replace"), None
    if isinstance(out, (bytearray, bytes)):
        result = bytes(out)
        return (result, None) if result else (None, "PDF build produced no bytes.")
    return None, "Unexpected output type from fpdf2."