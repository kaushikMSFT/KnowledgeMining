import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from metadata_api.bulk_ingest import refresh_all as metadata_refresh_all
from metadata_api.query import get_columns_info, get_last_refresh, query_drugs
from report_generator import start_report_job, get_report_status, report_pdf_path

from data_sources import SOURCE_CATALOG, aggregate_sources
from ingest import PSG_DISSOL_CSV, ingest_drug, load_manifest
from rag_pipeline import answer_query
from vector_store import delete_embeddings_for_drug, index_manifest_pdfs, source_label_for_doc_type

st.set_page_config(page_title="Regulatory Knowledge Mining", layout="wide")

TABLE_H = 320

SESSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "query_sessions")

THEME_CSS = """
<style>
:root {
  --primary: #47D7AC;
  --secondary: #00143C;
  --background: #FFFFFF;
  --text-dark: #141414;
  --border-light: #DCDCDC;
}
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
section.main > div.block-container {
  background-color: var(--background) !important;
  color: var(--text-dark) !important;
}
section.main > div.block-container {
  padding-top: 1.25rem;
}
h1, h2, h3, h4 {
  color: var(--secondary) !important;
}
[data-testid="stSidebarContent"],
[data-testid="collapsedControl"] {
  background-color: var(--background) !important;
}
[data-testid="baseButton-primary"] {
  background-color: var(--primary) !important;
  color: var(--secondary) !important;
  border: 1px solid var(--secondary) !important;
}
[data-testid="baseButton-primary"]:hover {
  filter: brightness(0.95);
}
[data-testid="baseButton-secondary"] {
  background-color: var(--background) !important;
  color: var(--secondary) !important;
  border: 1px solid var(--secondary) !important;
}
hr {
  border-color: var(--border-light) !important;
}
[data-testid="stRadio"] label {
  color: var(--text-dark) !important;
}
.stTabs [data-baseweb="tab-highlight"],
[data-testid="stHorizontalBlock"] div[data-testid="column"]:first-child [data-baseweb="tab-border"] {
  background-color: var(--primary);
}
textarea, input, [data-baseweb="select"] > div {
  border-color: var(--border-light) !important;
}
</style>
"""


def _inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def _sessions_dir() -> str:
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    return SESSIONS_DIR


def _session_path(session_id: str) -> str:
    return os.path.join(_sessions_dir(), f"{session_id}.json")


def _session_payload(
    *,
    session_id: str,
    username: str,
    drug_name: str,
    turns: List[Dict[str, str]],
) -> Dict[str, Any]:
    return {
        "session_id": session_id,
        "username": username,
        "drug_name": drug_name,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "turns": turns,
    }


def _save_session_file(payload: Dict[str, Any]) -> None:
    path = _session_path(str(payload.get("session_id") or ""))
    if not payload.get("session_id"):
        return
    prev_created = ""
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                prev = json.load(f)
                prev_created = prev.get("created_at") or ""
        except (OSError, json.JSONDecodeError):
            pass
    payload.setdefault("created_at", prev_created or datetime.now(timezone.utc).isoformat())
    _sessions_dir()
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    except OSError:
        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def _delete_session_file(session_id: str) -> None:
    p = _session_path(session_id)
    try:
        if os.path.isfile(p):
            os.remove(p)
    except OSError:
        pass
    try:
        tp = p + ".tmp"
        if os.path.isfile(tp):
            os.remove(tp)
    except OSError:
        pass


def _load_session_file(session_id: str) -> Optional[Dict[str, Any]]:
    sid = str(session_id or "").strip()
    if not sid:
        return None
    p = _session_path(sid)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _hydrate_query_turns_from_disk_if_logged_in() -> None:
    """Reload Q&A turns from ``query_sessions/<id>.json`` so history survives reruns."""
    if not st.session_state.get("query_logged_in"):
        return
    sid = str(st.session_state.get("query_session_id") or "").strip()
    if not sid:
        return
    data = _load_session_file(sid)
    if not isinstance(data, dict):
        return
    raw = data.get("turns")
    if raw is None:
        st.session_state.query_turns = []
        return
    if not isinstance(raw, list):
        return
    clean: List[Dict[str, str]] = []
    for t in raw:
        if not isinstance(t, dict):
            continue
        clean.append(
            {
                "question": str(t.get("question", "")),
                "answer": str(t.get("answer", "")),
                "timestamp": str(t.get("timestamp", "")),
            }
        )
    st.session_state.query_turns = clean


from pdf_export import qa_turns_to_pdf_bytes


def _session_to_pdf_bytes(
    *,
    username: str,
    drug_name: str,
    turns: List[Dict[str, str]],
) -> Optional[bytes]:
    """Build a PDF export of the live chat session. Thin wrapper around the
    shared pdf_export module -- stores any real build error in session_state
    so the UI can distinguish it from "fpdf2 not installed" / "no turns yet"."""
    pdf_bytes, err = qa_turns_to_pdf_bytes(
        title="Knowledge Search Engine - Session export",
        username=username,
        drug_name=drug_name,
        turns=turns,
    )
    if pdf_bytes is None and err not in (None, "No Q&A turns to export.", "fpdf2 is not installed."):
        st.session_state["_pdf_export_error"] = err
    else:
        st.session_state.pop("_pdf_export_error", None)
    return pdf_bytes


def _ensure_query_session_defaults() -> None:
    if "query_logged_in" not in st.session_state:
        st.session_state.query_logged_in = False
    if "query_username" not in st.session_state:
        st.session_state.query_username = ""
    if "query_session_id" not in st.session_state:
        st.session_state.query_session_id = ""
    if "query_turns" not in st.session_state:
        st.session_state.query_turns = []
    if "query_selected_drug" not in st.session_state:
        st.session_state.query_selected_drug = ""


def _list_scraped_products() -> List[str]:
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloads")
    if not os.path.isdir(root):
        return []
    names: List[str] = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, "manifest.json")
        if os.path.isfile(p):
            names.append(name)
    return names


def _show_dataframe(df: pd.DataFrame, *, height: int = TABLE_H) -> None:
    if df.empty:
        st.caption("No rows.")
        return
    cfg = {}
    if "Relevant link" in df.columns:
        cfg["Relevant link"] = st.column_config.LinkColumn("Relevant link", display_text="Open")
    _h = min(height, 45 + 28 * (len(df) + 1))
    df_kw: Dict[str, Any] = {"column_config": cfg, "hide_index": True, "height": _h}
    try:
        st.dataframe(df, **df_kw, width="stretch")
    except TypeError:
        st.dataframe(df, **df_kw, use_container_width=True)


def _aggregate_table_df() -> pd.DataFrame:
    rows = []
    for s in aggregate_sources():
        local = s.local_path_hint or ""
        if s.local_path_hint and os.path.isfile(s.local_path_hint):
            local = f"{s.local_path_hint} ({_format_size(s.local_path_hint)})"
        elif s.local_path_hint and s.key == "orange_book":
            d = os.path.dirname(s.local_path_hint) or "orange_book_aggregate"
            if os.path.isdir(d):
                local = f"{d}/ (folder present)"
        rows.append(
            {
                "Input data name": s.display_name,
                "Scope": "Aggregate",
                "Relevant link": s.primary_url,
                "Local / note": local or (s.description[:100] + "…") if len(s.description) > 100 else s.description,
            }
        )
    return pd.DataFrame(rows)


def _format_size(path: str) -> str:
    try:
        n = os.path.getsize(path)
        if n > 1_000_000:
            return f"{n / 1_000_000:.1f} MB"
        return f"{n / 1_000:.1f} KB"
    except OSError:
        return "?"


def _folder_name_from_search(brand: str, ingredient: str) -> str:
    b = (brand or "").strip()
    i = (ingredient or "").strip()
    raw = b or i
    if not raw:
        return ""
    return re.sub(r"[®™]+", "", raw).strip()


def _drug_scrape_table(m: Optional[Dict[str, Any]]) -> pd.DataFrame:
    by_key = {s.key: s for s in SOURCE_CATALOG}
    rows: List[Dict[str, str]] = []

    ob = (m or {}).get("orange_book") or {}
    ob_files = [os.path.basename(ob[k]) for k in ("products", "patents", "exclusivities") if ob.get(k)]
    msg = (m or {}).get("orange_book_message") or ""
    ob_note = ", ".join(ob_files) if ob_files else "—"
    if msg and not ob_files:
        ob_note = f"— ({msg})"
    elif msg and ob_files:
        ob_note += f" — {msg}"
    rows.append(
        {
            "Input data name": by_key["orange_book"].display_name,
            "Relevant link": by_key["orange_book"].primary_url,
            "Scraped PDFs / artifacts": ob_note,
        }
    )

    dl = (m or {}).get("downloaded_filenames") or {}
    for manifest_key, label_key in [
        ("Drugs@FDA", "drugs_fda"),
        ("PSG", "psg_pdf"),
        ("DailyMed", "dailymed"),
    ]:
        names = dl.get(manifest_key) or []
        pdf_part = ", ".join(names) if isinstance(names, list) and names else "—"
        src = by_key.get(label_key)
        rows.append(
            {
                "Input data name": src.display_name if src else manifest_key,
                "Relevant link": src.primary_url if src else "",
                "Scraped PDFs / artifacts": pdf_part,
            }
        )

    slice_path = (m or {}).get("psg_dissol_slice_csv")
    n_rows = (m or {}).get("psg_dissol_row_count")
    agg = by_key["psg_dissolution_csv"]
    slice_note = (
        f"Slice `{os.path.basename(slice_path)}` — {n_rows} rows"
        if slice_path and os.path.isfile(slice_path)
        else "—"
    )
    rows.append(
        {
            "Input data name": f"{agg.display_name} — per-drug slice",
            "Relevant link": agg.primary_url,
            "Scraped PDFs / artifacts": slice_note + f"; corpus: `{PSG_DISSOL_CSV}`",
        }
    )

    return pd.DataFrame(rows)


def _indexed_pdfs_df(manifest: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    seen: set[str] = set()
    for p in manifest.get("pdfs") or []:
        fn = (p.get("filename") or "").strip()
        if not fn:
            continue
        key = fn.lower()
        if key in seen:
            continue
        seen.add(key)
        dt = p.get("document_type") or ""
        rows.append(
            {
                "Source": source_label_for_doc_type(str(dt)),
                "PDF file": fn,
            }
        )
    return pd.DataFrame(rows)


def _tabular_support_lines(manifest: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    ob = manifest.get("orange_book") or {}
    for key, label in (
        ("products", "Product / approval attributes"),
        ("patents", "Patent-related slice"),
        ("exclusivities", "Exclusivity slice"),
    ):
        pth = ob.get(key)
        if pth and os.path.isfile(pth):
            lines.append(f"{label}: `{os.path.basename(pth)}`")
    csv_path = manifest.get("psg_dissol_slice_csv")
    if csv_path and os.path.isfile(csv_path):
        lines.append(f"Dissolution guidance slice: `{os.path.basename(csv_path)}`")
    return lines


def _show_post_scrape_files(drug: str) -> None:
    st.markdown("##### Files indexed for this drug")
    m = load_manifest(drug)
    if not m:
        st.info("Run **Scrape Data** (or **Rebuild Data**) to create a manifest.")
        return
    pdf_df = _indexed_pdfs_df(m)
    if pdf_df.empty:
        st.caption("No PDFs listed on disk for this drug yet.")
    else:
        _show_dataframe(pdf_df, height=min(320, 60 + 28 * (len(pdf_df) + 1)))
    tabs = _tabular_support_lines(m)
    if tabs:
        with st.expander("Supporting tabular slices", expanded=False):
            for line in tabs:
                st.markdown(f"- {line}")

def _show_validation_summary(manifest, index_summary=None):
    st.markdown("##### Validation Summary")

    c1, c2 = st.columns(2)

    with c1:
        st.success("✓ Orange Book matched")
        st.write(
            f"Application Numbers: {', '.join(manifest.get('orange_book_application_numbers') or ['-'])}"
        )

        st.success("✓ Manifest created")

        if manifest.get("psg_dissol_row_count", 0):
            st.success(
                f"✓ PSG Dissolution slice ({manifest['psg_dissol_row_count']} rows)"
            )

    with c2:
        dl = manifest.get("downloaded_filenames") or {}

        st.success(
            f"✓ Drugs@FDA PDFs : {len(dl.get('Drugs@FDA', []))}"
        )

        st.success(
            f"✓ PSG PDFs : {len(dl.get('PSG', []))}"
        )

        st.success(
            f"✓ DailyMed PDFs : {len(dl.get('DailyMed', []))}"
        )

        if index_summary:
            st.success(
                f"✓ Indexed {index_summary.get('total_chunks',0)} chunks into Chroma"
            )


def _run_scrape_pipeline(
    *,
    drug_name: str,
    brand_val: str,
    ingredient_val: str,
    delete_vectors_first: bool,
) -> None:
    if delete_vectors_first:
        delete_embeddings_for_drug(drug_name)
    with st.status("Scrape & embed pipeline", expanded=True) as status:
        st.write("**Step 1/2:** ingest, Orange Book slice, PDF downloads…")
        manifest = ingest_drug(
            drug_name,
            brand_name=brand_val or None,
            active_ingredient=ingredient_val or None,
            run_downloads=True,
        )
        st.session_state["last_manifest"] = manifest
        st.session_state["last_ingest_drug"] = drug_name

        st.write("**Step 2/2:** chunk PDFs and embed into Chroma…")
        result = index_manifest_pdfs(manifest)
        st.session_state["last_index_summary"] = result
        st.session_state["last_index_drug"] = drug_name

        st.write(f"Finished (**{result['total_chunks']}** chunks).")
        status.update(label="Complete", state="complete", expanded=False)

    om = manifest.get("orange_book_message")
    if om:
        if manifest.get("orange_book"):
            st.info(om)
        else:
            st.warning(om)


def _render_metadata_dashboard() -> None:
    st.markdown("## Metadata Dashboard")
    st.caption(
        "All approved-drug metadata from the Orange Book aggregate "
        "(products + patents + exclusivities), not filtered to a single drug."
    )

    top_l, top_r = st.columns([0.72, 0.28])
    with top_r:
        if st.button(
            "Refresh from source", type="primary", use_container_width=True, key="meta_refresh_btn"
        ):
            with st.spinner("Reloading full Orange Book aggregate…"):
                try:
                    result = metadata_refresh_all()
                except Exception as e:
                    st.error(f"Refresh failed: {e}")
                    result = None
            if result is not None:
                if not result.get("row_count"):
                    st.warning(result.get("message") or "No rows loaded — check the aggregate source.")
                else:
                    st.success(f"Loaded {result['row_count']:,} rows in {result['duration_seconds']}s.")
                    st.session_state.pop("meta_columns_cache", None)
                    st.session_state["meta_page"] = 1

    last_refresh = get_last_refresh()
    if last_refresh:
        st.caption(
            f"Last refreshed: {last_refresh['refreshed_at']} — {last_refresh['row_count']:,} rows "
            f"({last_refresh['duration_seconds']}s)"
        )

    if "meta_columns_cache" not in st.session_state:
        st.session_state["meta_columns_cache"] = get_columns_info()

    columns = st.session_state.get("meta_columns_cache")
    if not columns:
        st.info("No metadata loaded yet. Click **Refresh from source** to load all approved-drug records.")
        return

    visible_cols = [c["name"] for c in columns if not c.get("hidden")]

    with st.expander("Filters", expanded=True):
        filter_values: Dict[str, str] = {}
        fcols = st.columns(3)
        for i, name in enumerate(visible_cols):
            with fcols[i % 3]:
                v = st.text_input(name.replace("_", " ").title(), key=f"meta_filter_{name}")
                if v.strip():
                    filter_values[name] = v.strip()
        clear_clicked = st.button("Clear filters", key="meta_clear_filters")
        if clear_clicked:
            for name in visible_cols:
                st.session_state.pop(f"meta_filter_{name}", None)
            st.session_state["meta_page"] = 1
            st.rerun()

    sc1, sc2, sc3 = st.columns([0.45, 0.25, 0.3])
    with sc1:
        sort_by = st.selectbox("Sort by", options=["(none)"] + visible_cols, key="meta_sort_by")
    with sc2:
        sort_dir = st.selectbox("Direction", options=["asc", "desc"], key="meta_sort_dir")
    with sc3:
        page_size = st.selectbox("Rows per page", options=[25, 50, 100, 200], index=1, key="meta_page_size")

    if "meta_page" not in st.session_state:
        st.session_state["meta_page"] = 1

    # Any filter/sort/page-size change resets to page 1 so results stay coherent.
    current_query_key = (tuple(sorted(filter_values.items())), sort_by, sort_dir, page_size)
    if st.session_state.get("meta_last_query_key") != current_query_key:
        st.session_state["meta_last_query_key"] = current_query_key
        st.session_state["meta_page"] = 1

    try:
        data = query_drugs(
            filter_values,
            sort_by=None if sort_by == "(none)" else sort_by,
            sort_dir=sort_dir,
            page=st.session_state["meta_page"],
            page_size=page_size,
        )
    except RuntimeError as e:
        st.info(str(e))
        return
    except Exception as e:
        st.error(f"Query failed: {e}")
        return

    total = data.get("total", 0)
    total_pages = data.get("total_pages", 1)
    st.caption(f"{total:,} matching rows — page {data.get('page')} of {total_pages}")

    df = pd.DataFrame(data.get("items") or [])
    _show_dataframe(df, height=460)

    pc1, pc2, pc3 = st.columns([0.2, 0.6, 0.2])
    with pc1:
        if st.button("◀ Prev", disabled=st.session_state["meta_page"] <= 1, key="meta_prev"):
            st.session_state["meta_page"] -= 1
            st.rerun()
    with pc3:
        if st.button("Next ▶", disabled=st.session_state["meta_page"] >= total_pages, key="meta_next"):
            st.session_state["meta_page"] += 1
            st.rerun()


_inject_theme()
_ensure_query_session_defaults()
_hydrate_query_turns_from_disk_if_logged_in()

st.title("Regulatory knowledge mining")

nav, main = st.columns([0.22, 0.78], gap="medium")

with nav:
    st.markdown("##### Workspace")
    workspace = st.radio(
        "Workspace section",
        ["Data Scrapping & Embedding", "Query Engine", "Metadata Dashboard"],
        label_visibility="collapsed",
        key="workspace_section",
    )

    products_nav = _list_scraped_products()
    show_query_tools = workspace == "Query Engine" and st.session_state.query_logged_in

    if show_query_tools:
        st.divider()
        st.markdown("##### Session")
        sel_nav = st.selectbox(
            "Scraped product",
            options=products_nav if products_nav else ["(no scraped products yet)"],
            key="query_product_select",
            disabled=not products_nav,
        )
        if products_nav:
            st.session_state.query_selected_drug = sel_nav

        drug_q_nav = str(st.session_state.get("query_selected_drug") or "").strip() if products_nav else ""
        sid_nav = str(st.session_state.get("query_session_id") or "").strip()

        if st.button("Clear Session", key="nav_btn_clear_session", use_container_width=True):
            st.session_state.query_turns = []
            if sid_nav:
                _save_session_file(
                    _session_payload(
                        session_id=sid_nav,
                        username=str(st.session_state.get("query_username") or ""),
                        drug_name=drug_q_nav,
                        turns=[],
                    )
                )
            st.rerun()

        if st.button("Delete session", key="nav_btn_delete_session", use_container_width=True):
            if sid_nav:
                _delete_session_file(sid_nav)
            new_sid = str(uuid.uuid4())
            st.session_state.query_session_id = new_sid
            st.session_state.query_turns = []
            _save_session_file(
                _session_payload(
                    session_id=new_sid,
                    username=str(st.session_state.get("query_username") or ""),
                    drug_name=drug_q_nav,
                    turns=[],
                )
            )
            st.rerun()

        pdf_nav = _session_to_pdf_bytes(
            username=str(st.session_state.get("query_username") or ""),
            drug_name=drug_q_nav or "—",
            turns=list(st.session_state.get("query_turns") or []),
        )
        if pdf_nav:
            try:
                st.download_button(
                    label="Download PDF",
                    data=pdf_nav,
                    file_name=f"knowledge_session_{sid_nav[:8] if sid_nav else 'export'}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="nav_download_pdf",
                    icon="📄",
                )
            except TypeError:
                st.download_button(
                    label="📄 Download PDF",
                    data=pdf_nav,
                    file_name=f"knowledge_session_{sid_nav[:8] if sid_nav else 'export'}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="nav_download_pdf_fb",
                )
        else:
            pdf_err = st.session_state.get("_pdf_export_error")
            if pdf_err:
                st.caption(f"PDF export failed: {pdf_err}")
            elif not list(st.session_state.get("query_turns") or []):
                st.caption("Ask a question first — nothing to export yet.")
            else:
                st.caption("Install **fpdf2** for PDF export.")

        if st.button("Log out", key="nav_btn_logout", use_container_width=True):
            st.session_state.query_logged_in = False
            st.session_state.query_username = ""
            st.session_state.query_session_id = ""
            st.session_state.query_turns = []
            st.session_state.query_selected_drug = ""
            st.rerun()

    # Independent of login/session -- fixed-questionnaire report generation,
    # runs in a background thread (see report_generator.py). Visible any time
    # the Query Engine tab is open, whether or not the user is logged in.
    if workspace == "Query Engine":
        st.divider()
        st.markdown("##### Regulatory Report")
        st.caption(
            "Runs a fixed 25-question questionnaire in the background — "
            "independent of login/session."
        )

        if not products_nav:
            st.caption("Scrape a product first (Data Scrapping & Embedding tab).")
        else:
            report_drug = st.selectbox(
                "Product for report",
                options=products_nav,
                key="report_product_select",
            )

            status = get_report_status(report_drug)
            current_status = (status or {}).get("status")

            if current_status == "running":
                q_num = status.get("question_num")
                q_total = status.get("total_questions")
                sec_title = status.get("section_title")
                if q_num and q_total:
                    label = f"Generating… Q{q_num} of {q_total}"
                    if sec_title:
                        label += f" — {sec_title}"
                    st.caption(label)
                else:
                    st.caption("Generating… starting up")
                if st.button("Refresh status", key="report_refresh_btn", use_container_width=True):
                    st.rerun()

            elif current_status == "done":
                pdf_path = status.get("report_pdf_path") or report_pdf_path(report_drug)
                if pdf_path and os.path.isfile(pdf_path):
                    with open(pdf_path, "rb") as f:
                        report_pdf_bytes = f.read()
                    try:
                        st.download_button(
                            label="Download Report PDF",
                            data=report_pdf_bytes,
                            file_name=f"regulatory_report_{report_drug}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key="report_download_btn",
                            icon="📄",
                        )
                    except TypeError:
                        st.download_button(
                            label="📄 Download Report PDF",
                            data=report_pdf_bytes,
                            file_name=f"regulatory_report_{report_drug}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key="report_download_btn_fb",
                        )
                else:
                    st.caption("Report marked done, but the PDF file is missing.")
                    pdf_err = status.get("pdf_error")
                    if pdf_err:
                        st.caption(f"PDF build error: {pdf_err}")
                if st.button("Regenerate report", key="report_regenerate_btn", use_container_width=True):
                    start_report_job(report_drug, force_refresh=True)
                    st.rerun()

            elif current_status in ("error", "stale"):
                if current_status == "stale":
                    st.warning("Report generation looks abandoned (no update in 15+ min).")
                else:
                    st.error(status.get("message") or "Report generation failed.")
                if st.button("Retry", key="report_retry_btn", use_container_width=True):
                    start_report_job(report_drug, force_refresh=True)
                    st.rerun()

            else:  # never started for this drug
                if st.button("Generate Report", key="report_generate_btn", use_container_width=True):
                    start_report_job(report_drug)
                    st.rerun()

with main:
    if workspace == "Data Scrapping & Embedding":
        st.markdown("## Data Scrapping  & Embedding")
        st.text_input(
            "Proprietary / Brand Name (RLD)",
            key="search_brand",
            placeholder="e.g. Plavix",
            label_visibility="visible",
        )
        st.text_input(
            "Active Ingredient",
            key="search_ingredient",
            placeholder="e.g. Clopidogrel Bisulfate",
            label_visibility="visible",
        )
        brand_val = str(st.session_state.get("search_brand") or "").strip()
        ingredient_val = str(st.session_state.get("search_ingredient") or "").strip()
        drug_name = _folder_name_from_search(brand_val, ingredient_val)

        manifest_path = os.path.join("downloads", drug_name, "manifest.json") if drug_name else ""
        has_manifest = bool(manifest_path and os.path.isfile(manifest_path))

        bc1, bc2 = st.columns(2, gap="small")
        with bc1:
            scrape_clicked = st.button("Scrape Data", type="primary", use_container_width=True)
        with bc2:
            rebuild_clicked = st.button("Rebuild Data", type="secondary", use_container_width=True)

        if scrape_clicked:
            if not drug_name:
                st.error("Enter a **Proprietary / Brand Name** and/or **Active Ingredient**.")
            elif has_manifest:
                st.warning("This product folder already has data. Use **Rebuild Data** to refresh downloads and embeddings.")
            else:
                try:
                    _run_scrape_pipeline(
                        drug_name=drug_name,
                        brand_val=brand_val,
                        ingredient_val=ingredient_val,
                        delete_vectors_first=False,
                    )
                except Exception as e:
                    st.error(str(e))

        if rebuild_clicked:
            if not drug_name:
                st.error("Enter a **Proprietary / Brand Name** and/or **Active Ingredient**.")
            else:
                try:
                    if has_manifest:
                        delete_embeddings_for_drug(drug_name)
                    _run_scrape_pipeline(
                        drug_name=drug_name,
                        brand_val=brand_val,
                        ingredient_val=ingredient_val,
                        delete_vectors_first=False,
                    )
                except Exception as e:
                    st.error(str(e))

        m = load_manifest(drug_name) if drug_name else None
        if m:
            st.markdown(f"##### Scraped data for **{drug_name}**")
            _show_dataframe(_drug_scrape_table(m))
            _show_post_scrape_files(drug_name)
            _show_validation_summary(m,st.session_state.get("last_index_summary"))
        elif drug_name:
            st.warning(f"No manifest for **{drug_name}** yet.")
        else:
            st.info("Enter brand and/or active ingredient to define the ingest folder.")

        st.markdown("##### Aggregate Data")
        _show_dataframe(_aggregate_table_df(), height=260)

    elif workspace == "Metadata Dashboard":
        _render_metadata_dashboard()

    else:
        if not st.session_state.query_logged_in:
            st.markdown("## Query Engine")
            st.markdown("##### Sign in")
            lu = st.text_input("Username", key="dummy_login_user")
            lp = st.text_input("Password", type="password", key="dummy_login_pass")
            if st.button("Log in", type="primary"):
                if lu.strip() and lp.strip():
                    st.session_state.query_logged_in = True
                    st.session_state.query_username = lu.strip()
                    st.session_state.query_session_id = str(uuid.uuid4())
                    st.session_state.query_turns = []
                    prods = _list_scraped_products()
                    st.session_state.query_selected_drug = prods[0] if prods else ""
                    _save_session_file(
                        _session_payload(
                            session_id=st.session_state.query_session_id,
                            username=st.session_state.query_username,
                            drug_name=st.session_state.query_selected_drug,
                            turns=[],
                        )
                    )
                    st.rerun()
                else:
                    st.error("Enter username and password.")
        else:
            products_main = _list_scraped_products()
            drug_q = str(st.session_state.get("query_selected_drug") or "").strip() if products_main else ""
            sid = str(st.session_state.get("query_session_id") or "").strip()

            st.markdown("## Query Engine")
            st.markdown("---")
            st.markdown("## Knowledge Search Engine")

            _DEFAULT_Q = (
                "Summarize exclusivity and patent information for this drug, dissolution media if present."
            )
            if "query_question_text" not in st.session_state:
                st.session_state.query_question_text = _DEFAULT_Q

            q = st.text_area(
                "Question",
                height=100,
                disabled=not products_main or not drug_q,
                key="query_question_text",
            )

            if st.button("Run Query", type="primary", disabled=not products_main or not drug_q, key="run_query_btn"):
                m = load_manifest(drug_q)
                if not m:
                    st.warning("No manifest for this product. Complete scraping first.")
                elif not sid:
                    st.error("Session lost. Use **Log out**, then sign in again.")
                else:
                    with st.spinner("Retrieving + generating…"):
                        try:
                            out = answer_query(drug_q, m, q)
                            st.markdown(out["answer"])
                            ts = datetime.now(timezone.utc).isoformat()
                            st.session_state.query_turns.append(
                                {
                                    "question": q,
                                    "answer": out.get("answer") or "",
                                    "timestamp": ts,
                                }
                            )
                            _save_session_file(
                                _session_payload(
                                    session_id=sid,
                                    username=str(st.session_state.get("query_username") or ""),
                                    drug_name=drug_q,
                                    turns=list(st.session_state.get("query_turns") or []),
                                )
                            )
                            with st.expander("Sources", expanded=False):
                                for src in out.get("sources") or []:
                                    st.markdown(
                                        f"- **{src.get('source', '')}** — `{src.get('filename', '')}`"
                                    )
                                st.caption("Source labels match scraped downloads and slices.")
                            with st.expander("PDF passage text (collapsible)", expanded=False):
                                for ch in out.get("pdf_chunks_used") or []:
                                    md = ch.get("metadata") or {}
                                    fn = os.path.basename(str(md.get("source_path") or "")) or "Excerpt"
                                    label = source_label_for_doc_type(str(md.get("document_type") or ""))
                                    with st.expander(f"{fn} ({label})", expanded=False):
                                        st.text((ch.get("text") or "").strip()[:8000])
                        except Exception as e:
                            st.error(str(e))

            turns_hist = list(st.session_state.get("query_turns") or [])
            if turns_hist:
                st.markdown("##### Session history")
                for turn in reversed(turns_hist):
                    st.markdown(f"**Q:** {turn.get('question', '')}")
                    st.markdown(turn.get("answer", ""))
                    if turn.get("timestamp"):
                        st.caption(turn.get("timestamp"))
                    st.divider()