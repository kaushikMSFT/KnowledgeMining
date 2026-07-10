#!/usr/bin/env python3
"""
fda_general_downloader.py

Goal:
- Given a drug name (or explicit NDA/app number), find & download PDFs from:
  - Drugs@FDA (TOC variants, pre96, nda/{year}/, label/, appletter/)
  - DailyMed (SPL setId -> PDF)
  - PSG (Product-Specific Guidances)
  - Orange Book (link)

Features:
- robust URL pattern exploration
- retries and fallback (save even if content-type missing)
- CSV logging of attempts and results
- works for any drug using OpenFDA (or with explicit NDA)
- optional Streamlit UI (if streamlit is installed; run via `streamlit run fda_general_downloader.py`)
"""

from __future__ import annotations
import os
import re
import csv
import time
import json
import argparse
from typing import List, Optional, Tuple
from urllib.parse import urljoin, quote_plus, unquote
import requests
from bs4 import BeautifulSoup

# ----------------------------
# Config
# ----------------------------
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; fda-downloader/2.0)"}
DOWNLOAD_ROOT = "downloads"
LOG_FILENAME = "download_log.csv"

# Time settings
REQUEST_TIMEOUT = 15
SLEEP_BETWEEN_REQUESTS = 0.2
DOWNLOAD_RETRY = 3
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# FDA roots
FDA_NDA_ROOT = "https://www.accessdata.fda.gov/drugsatfda_docs/nda/"
FDA_PRE96_ROOT = "https://www.accessdata.fda.gov/drugsatfda_docs/nda/pre96/"
FDA_LABEL_ROOT = "https://www.accessdata.fda.gov/drugsatfda_docs/label/"
FDA_APPLETTER_ROOT = "https://www.accessdata.fda.gov/drugsatfda_docs/appletter/"
PSG_PAGE = "https://www.fda.gov/drugs/guidances-drugs/product-specific-guidances-generic-drug-development"
DAILYMED_SPLS = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
OPENFDA_DRUGSFD = "https://api.fda.gov/drug/drugsfda.json"

# ----------------------------
# Utilities
# ----------------------------
def safe_mkdir(path: str):
    os.makedirs(path, exist_ok=True)

def write_log_row(log_path: str, row: List[str]):
    header = ["timestamp", "source", "tried_url", "http_status", "result", "local_path", "note"]
    new_file = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerow(row)

def http_get(url: str, allow_redirects=True) -> Tuple[Optional[requests.Response], Optional[str]]:
    """GET with session, return (response, error_message)"""
    try:
        r = SESSION.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=allow_redirects)
        return r, None
    except Exception as e:
        return None, str(e)

def safe_filename(s: str) -> str:
    # create filesystem safe filename
    return re.sub(r'[<>:"/\\|?*\n\r\t]', '_', s)

def save_content_to_file(resp: requests.Response, local_path: str) -> Tuple[bool, str]:
    try:
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                if chunk:
                    f.write(chunk)
        return True, "downloaded"
    except Exception as e:
        return False, f"error_saving:{e}"

def download_with_fallback(url: str, local_path: str) -> Tuple[bool, str, Optional[int]]:
    """
    Try to download the resource, using retries.
    If content-type not PDF but URL ends with .pdf, still save.
    Returns (ok, note, http_status_or_none)
    """
    for attempt in range(1, DOWNLOAD_RETRY + 1):
        r, err = http_get(url)
        status = r.status_code if r is not None else None
        if r is None:
            note = f"request_error:{err}"
            time.sleep(1)
            continue
        # Accept 200 and variants, attempt to save even if content-type not set
        if r.status_code == 200:
            ctype = r.headers.get("content-type", "").lower()
            # If content-type indicates pdf or url endswith .pdf, save
            if "pdf" in ctype or url.lower().split("?")[0].endswith(".pdf"):
                ok, note_save = save_content_to_file(r, local_path)
                return ok, note_save, status
            else:
                # Fallback: save anyway but mark note
                ok, note_save = save_content_to_file(r, local_path)
                note_full = f"{note_save};ctype={ctype}"
                return ok, note_full, status
        else:
            note = f"status_{r.status_code}"
            # retry if 5xx
            if 500 <= r.status_code < 600 and attempt < DOWNLOAD_RETRY:
                time.sleep(1)
                continue
            return False, note, r.status_code
    return False, "failed_after_retries", None

# ----------------------------
# OpenFDA NDA lookup
# ----------------------------
def get_nda_numbers(drug_name: str, limit: int = 20) -> List[str]:
    """
    Return list of application_number strings from openFDA for the given drug name.
    e.g. ['NDA019815', 'NDA020000']
    """
    query = f'search=products.brand_name:"{drug_name}"+OR+products.generic_name:"{drug_name}"&limit={limit}'
    url = OPENFDA_DRUGSFD + "?" + query
    r, err = http_get(url)
    if r is None:
        return []
    if r.status_code != 200:
        return []
    try:
        data = r.json().get("results", [])
        appls = []
        for rec in data:
            appl = rec.get("application_number")
            if appl:
                appls.append(appl)
        # unique preserve order
        seen = set()
        uniq = []
        for a in appls:
            if a not in seen:
                seen.add(a); uniq.append(a)
        return uniq
    except Exception:
        return []

# ----------------------------
# NDA normalization helper
# ----------------------------
def normalize_appl_to_digits(appl: str) -> Optional[str]:
    if not appl:
        return None
    digits = "".join(re.findall(r"\d+", apll := appl))
    return digits.zfill(6) if digits else None

# ----------------------------
# HTML PDF extraction
# ----------------------------
def extract_pdf_links_from_html(url: str, html_text: Optional[str] = None) -> List[str]:
    """Return absolute PDF links found on a page."""
    try:
        if html_text is None:
            r, err = http_get(url)
            if r is None or r.status_code != 200:
                return []
            html_text = r.text
        soup = BeautifulSoup(html_text, "html.parser")
        out = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.lower().endswith(".pdf"):
                full = urljoin(url, href)
                out.append(full)
        # dedupe
        return list(dict.fromkeys(out))
    except Exception:
        return []

# ----------------------------
# FDA TOC & direct pdf candidates
# ----------------------------
def generate_fda_toc_and_pdf_candidates(appl_digits: str) -> List[str]:
    """
    Return a prioritized list of candidate URLs to check for PDF content for the NDA.
    This covers many variants used across the site.
    """
    a = appl_digits
    a_nozero = a.lstrip('0')
    candidates = []

    # direct known common pre96 / Orig1s000 patterns
    candidates += [
        f"{FDA_PRE96_ROOT}{a}Orig1s000_SumTOC.cfm",
        f"{FDA_PRE96_ROOT}{a}Orig1s000_TOC.cfm",
        f"{FDA_PRE96_ROOT}{a}Orig1s000TOC.cfm",
        f"{FDA_PRE96_ROOT}{a}Orig1s000rev.pdf",
        f"{FDA_PRE96_ROOT}{a}Orig1s000.pdf",
        f"{FDA_PRE96_ROOT}{a}/",
    ]

    # NDA folder attempts
    candidates += [
        f"{FDA_NDA_ROOT}{a}Orig1s000_TOC.cfm",
        f"{FDA_NDA_ROOT}{a}Orig1s000TOC.cfm",
        f"{FDA_NDA_ROOT}{a}/",
    ]

    # some variants with dash
    if len(a_nozero) <= 5:
        # assume 2-3 split e.g., 19-815
        dash = f"{a_nozero[:2]}-{a_nozero[2:]}"
        candidates += [
            f"{FDA_NDA_ROOT}{dash}Orig1s000_TOC.cfm",
            f"{FDA_NDA_ROOT}{dash}/",
        ]

    # direct rev PDF sometimes lives under pre96 with Orig1s000rev.pdf
    candidates += [
        f"{FDA_PRE96_ROOT}{a}Orig1s000rev.pdf",
        f"{FDA_PRE96_ROOT}{a}Orig1s000_rev.pdf",
    ]

    # TOC-like under pre96 with different case or encoding
    candidates += [
        f"{FDA_PRE96_ROOT}{a}Orig1s000_SumTOC.CFM",
        f"{FDA_PRE96_ROOT}{a}Orig1s000_TOC.CFM",
    ]

    # return unique preserve order
    seen = set()
    out = []
    for u in candidates:
        if u not in seen:
            seen.add(u); out.append(u)
    return out

# ----------------------------
# Scan /nda/{year}/, /label/, /appletter/, pre96
# ----------------------------
def scan_fda_year_and_misc_dirs_for_appl(appl_digits: str, year_start:int=1996, year_end:int=2025) -> List[str]:
    """
    Crawl the /nda/ root to find year directories, then search each year dir for pdf filenames containing appl_digits.
    Also scan label and appletter folders and pre96 listing for PDFs.
    Returns list of PDF URLs.
    """
    found = []
    # 1. fetch /drugsatfda_docs/nda/ root page to enumerate year dirs
    try:
        r, err = http_get(FDA_NDA_ROOT)
        if r and r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            year_dirs = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if re.fullmatch(r"\d{4}/", href):
                    year_dirs.append(urljoin(FDA_NDA_ROOT, href))
        else:
            year_dirs = [f"{FDA_NDA_ROOT}{y}/" for y in range(year_start, year_end+1)]
    except Exception:
        year_dirs = [f"{FDA_NDA_ROOT}{y}/" for y in range(year_start, year_end+1)]

    # 2. scan each year dir
    for base in year_dirs:
        try:
            r, err = http_get(base)
            if not r or r.status_code != 200:
                time.sleep(SLEEP_BETWEEN_REQUESTS)
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.lower().endswith(".pdf") and appl_digits in href:
                    found.append(urljoin(base, href))
        except Exception:
            pass
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    # 3. scan label & appletter
    for base in [FDA_LABEL_ROOT, FDA_APPLETTER_ROOT]:
        try:
            r, err = http_get(base)
            if not r or r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.lower().endswith(".pdf") and appl_digits in href:
                    found.append(urljoin(base, href))
        except Exception:
            pass
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    # 4. scan pre96 index for direct pdf entries mentioning appl digits
    try:
        r, err = http_get(FDA_PRE96_ROOT)
        if r and r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.lower().endswith(".pdf") and appl_digits in href:
                    found.append(urljoin(FDA_PRE96_ROOT, href))
    except Exception:
        pass

    # dedupe
    return list(dict.fromkeys(found))

# ----------------------------
# PSG finder
# ---------------------------
import pandas as pd
from datetime import datetime, timedelta
import io

PSG_CACHE_DIR = os.path.join("data")
PSG_CACHE_FILE = os.path.join(PSG_CACHE_DIR, "Product_Specific_Guidances_data")
PSG_CACHE_MAX_AGE_DAYS = 7

# Multiple possible dataset URLs (updated every few years)
PSG_URL_CANDIDATES = [
    "https://www.fda.gov/media/153206/download",  # most current
    "https://www.fda.gov/media/120367/download",
    "https://www.fda.gov/media/128963/download",
    "https://www.fda.gov/media/136882/download",
]


def resolve_generic_name(drug_name: str) -> Optional[str]:
    """Use openFDA to resolve generic name for a brand."""
    try:
        query = f'search=products.brand_name:"{drug_name}"&limit=1'
        url = f"{OPENFDA_DRUGSFD}?{query}"
        r, err = http_get(url)
        if r and r.status_code == 200:
            data = r.json().get("results", [])
            if data and "products" in data[0]:
                generic = data[0]["products"][0].get("generic_name")
                if generic:
                    print(f"[INFO] Generic name resolved for {drug_name}: {generic}")
                    return generic
    except Exception as e:
        print(f"[WARN] Generic lookup failed: {e}")
    return None


def download_psg_dataset(force_refresh: bool = False) -> Optional[bytes]:
    """Download PSG data (any format) and cache locally."""
    safe_mkdir(PSG_CACHE_DIR)
    cache_path = PSG_CACHE_FILE

    # Use cache if recent
    if os.path.exists(cache_path) and not force_refresh:
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_path))
        if age < timedelta(days=PSG_CACHE_MAX_AGE_DAYS):
            print(f"[INFO] Using cached PSG dataset ({cache_path})")
            with open(cache_path, "rb") as f:
                return f.read()
        else:
            print("[INFO] Cached PSG data expired; refreshing...")

    # Try all known URLs
    for url in PSG_URL_CANDIDATES:
        try:
            print(f"[INFO] Trying PSG dataset from {url}")
            r = SESSION.get(url, allow_redirects=True, timeout=30, headers=HEADERS)
            if r and r.status_code == 200 and len(r.content) > 5000:
                with open(cache_path, "wb") as f:
                    f.write(r.content)
                print(f"[INFO] Cached PSG dataset ({len(r.content)} bytes)")
                return r.content
            else:
                print(f"[WARN] {url} invalid ({r.status_code if r else 'no response'})")
        except Exception as e:
            print(f"[WARN] Download failed for {url}: {e}")
    print("[ERROR] All PSG download attempts failed.")
    return None


def parse_psg_dataset(content: bytes) -> pd.DataFrame:
    """Auto-detect dataset format (XLSX, CSV, or HTML) and return a DataFrame."""
    # Try Excel
    try:
        df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        print("[INFO] Parsed PSG dataset as Excel.")
        return df
    except Exception:
        pass

    # Try CSV
    try:
        df = pd.read_csv(io.BytesIO(content), encoding="utf-8")
        print("[INFO] Parsed PSG dataset as CSV.")
        return df
    except Exception:
        pass

    # Try HTML
    try:
        tables = pd.read_html(io.BytesIO(content))
        if tables:
            print("[INFO] Parsed PSG dataset as HTML table.")
            return tables[0]
    except Exception:
        pass

    raise ValueError("Unsupported PSG dataset format.")


def find_psg_pdfs_for_drug(drug_name: str) -> List[str]:
    """Find PSG PDFs by matching brand + generic names."""
    content = download_psg_dataset()
    if not content:
        print("[WARN] No PSG dataset available.")
        return []

    try:
        df = parse_psg_dataset(content)
    except Exception as e:
        print(f"[ERROR] Failed to parse PSG dataset: {e}")
        return []

    # Normalize columns
    df.columns = [c.lower().strip() for c in df.columns]
    match_col = next((c for c in df.columns if "ingredient" in c or "drug" in c), None)
    url_col = next((c for c in df.columns if "web location" in c or "link" in c or "url" in c), None)
    if not match_col or not url_col:
        print(f"[WARN] Could not find expected columns. Columns: {df.columns.tolist()}")
        return []

    # Get brand + generic
    generic = resolve_generic_name(drug_name)
    search_terms = [drug_name]
    if generic and generic.lower() != drug_name.lower():
        search_terms.append(generic)

    print(f"[INFO] Searching PSG for: {', '.join(search_terms)}")

    found_urls = []
    for term in search_terms:
        matches = df[df[match_col].astype(str).str.contains(term, case=False, na=False)]
        for _, row in matches.iterrows():
            url = str(row[url_col]).strip()
            if url.lower().endswith(".pdf") and "fda.gov" in url:
                found_urls.append(url)

    found_urls = list(dict.fromkeys(found_urls))  # dedupe
    if found_urls:
        print(f"[INFO] Found {len(found_urls)} PSG PDF(s) for {', '.join(search_terms)}")
    else:
        print(f"[INFO] No PSG PDFs found for {', '.join(search_terms)}")
    return found_urls

# ----------------------------
# DailyMed setId lookup
# ----------------------------
def get_dailymed_setids(drug_name: str) -> List[str]:
    try:
        r = SESSION.get(DAILYMED_SPLS, params={"drug_name": drug_name, "name_type": "both"}, timeout=REQUEST_TIMEOUT)
        if r.status_code != 200:
            return []
        data = r.json().get("data", [])
        setids = [d.get("setid") for d in data if d.get("setid")]
        return list(dict.fromkeys(setids))
    except Exception:
        return []

# ----------------------------
# High-level orchestrator
# ----------------------------
def fetch_all_for_drug(drug_name: str, explicit_ndas: Optional[List[str]] = None) -> dict:
    """
    Main function. Returns a dict with lists of downloaded filenames per source.
    explicit_ndas: optional list like ['019815'] or ['NDA019815'] to avoid openFDA lookup.
    """
    drug_clean = drug_name.strip().replace("/", "_")
    base_folder = os.path.join(DOWNLOAD_ROOT, safe_filename(drug_clean))
    safe_mkdir(base_folder)
    log_path = os.path.join(base_folder, LOG_FILENAME)

    # 1. NDA list
    nadas = []
    if explicit_ndas:
        # normalize to NDA strings if provided
        for a in explicit_ndas:
            if isinstance(a, str):
                nadas.append(a)
    else:
        nadas = get_nda_numbers(drug_name)

    write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "openFDA", "query", "ok", ";".join(nadas), "openFDA lookup"])
    print(f"[INFO] NDA candidates: {nadas}")

    results = {"NDA_numbers": nadas, "Drugs@FDA": [], "DailyMed": [], "PSG": [], "OrangeBook": ""}

    # For each NDA, attempt multiple discovery methods
    for raw_appl in nadas:
        # 1) derive digits (e.g., NDA019815 -> 019815)
        digits_raw = "".join(re.findall(r"\d+", raw_appl))
        if not digits_raw:
            continue
        digits6 = digits_raw.zfill(6)  # 019815
        digits_short = digits_raw.lstrip('0')  # 19815 or 19815 -> '19815'
        candidates_checked = []

        # A. Try explicit TOC and direct known candidate URLs (many variants)
        toc_candidates = generate_fda_toc_and_pdf_candidates(digits6)
        for cand in toc_candidates:
            candidates_checked.append(cand)
            r, err = http_get(cand)
            status = r.status_code if r else None
            note = "no_response" if r is None else f"status_{status}"
            write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "Drugs@FDA", cand, str(status), "", "toc_candidate"])
            if r and r.status_code == 200:
                # If direct PDF: download
                if cand.lower().endswith(".pdf"):
                    dest = os.path.join(base_folder, "DrugsFDA")
                    safe_mkdir(dest)
                    local = os.path.join(dest, safe_filename(os.path.basename(cand)))
                    ok, note_save, http_status = download_with_fallback(cand, local)
                    write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "Drugs@FDA", cand, str(http_status), note_save, local])
                    if ok:
                        results["Drugs@FDA"].append(local)
                    # continue to next candidate (but still try other methods)
                else:
                    # parse page for PDF links
                    pdfs = extract_pdf_links_from_html(cand, html_text=r.text)
                    if pdfs:
                        dest = os.path.join(base_folder, "DrugsFDA")
                        safe_mkdir(dest)
                        for pdf in pdfs:
                            local = os.path.join(dest, safe_filename(os.path.basename(unquote(pdf.split('?')[0]))))
                            ok, note_save, http_status = download_with_fallback(pdf, local)
                            write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "Drugs@FDA", pdf, str(http_status), note_save, local])
                            if ok:
                                results["Drugs@FDA"].append(local)
            time.sleep(SLEEP_BETWEEN_REQUESTS)

        # B. Scan year directories, label, appletter, pre96 for PDF filenames containing digits
        pdfs_found = scan_fda_year_and_misc_dirs_for_appl(digits6)
        # Also try short digits
        if not pdfs_found and digits_short != digits6:
            pdfs_found = scan_fda_year_and_misc_dirs_for_appl(digits_short)
        if pdfs_found:
            dest = os.path.join(base_folder, "DrugsFDA")
            safe_mkdir(dest)
            for pdf in pdfs_found:
                # avoid redownloading same file
                local = os.path.join(dest, safe_filename(os.path.basename(unquote(pdf.split('?')[0]))))
                ok, note_save, http_status = download_with_fallback(pdf, local)
                write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "Drugs@FDA", pdf, str(http_status), note_save, local])
                if ok and local not in results["Drugs@FDA"]:
                    results["Drugs@FDA"].append(local)
                time.sleep(SLEEP_BETWEEN_REQUESTS)
        else:
            write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "Drugs@FDA", f"scan_years_for_{digits6}", "none", "", "no pdfs found in year/label/appletter/pre96"])
            print(f"[INFO] No year-dir PDFs found for NDA {digits6}")

    # 2) DailyMed - setId -> pdf(s)
    setids = get_dailymed_setids(drug_name)
    write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "DailyMed", "query", "ok", ";".join(setids), "dailyMed lookup"])
    if setids:
        dest = os.path.join(base_folder, "DailyMed")
        safe_mkdir(dest)
        for sid in setids:
            pdf_url = f"https://dailymed.nlm.nih.gov/dailymed/downloadpdffile.cfm?setId={sid}"
            local = os.path.join(dest, safe_filename(f"{drug_clean}_{sid}.pdf"))
            ok, note_save, http_status = download_with_fallback(pdf_url, local)
            write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "DailyMed", pdf_url, str(http_status), note_save, local])
            if ok:
                results["DailyMed"].append(local)

    # 3) PSG
    # Try generic name if brand not found
    
    psgs = find_psg_pdfs_for_drug(drug_name)
    write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "PSG", "query", "ok", ";".join(psgs), "psg lookup"])
    if psgs:
        dest = os.path.join(base_folder, "PSG")
        safe_mkdir(dest)
        for p in psgs:
            local = os.path.join(dest, safe_filename(os.path.basename(unquote(p.split('?')[0]))))
            ok, note_save, http_status = download_with_fallback(p, local)
            write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "PSG", p, str(http_status), note_save, local])
            if ok:
                results["PSG"].append(local)

    # 4) Orange Book link
    results["OrangeBook"] = f"https://www.accessdata.fda.gov/scripts/cder/ob/index.cfm?event=search.search&ApplNo=&ProductNo=&ApplicantName=&ApplicantCity=&ActiveIngredient={quote_plus(drug_name)}"
    write_log_row(log_path, [time.strftime("%Y-%m-%d %H:%M:%S"), "OrangeBook", results["OrangeBook"], "link", "", "orange book link"])

    print(f"[DONE] Downloads & log saved under: {base_folder}")
    return results

# ----------------------------
# CLI & optional Streamlit UI
# ----------------------------
def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drug", "-d", help="Drug name (brand or generic)", required=False)
    parser.add_argument("--nda", "-n", nargs="*", help="Explicit NDA(s) if you have them (e.g. NDA019815 or 019815)", required=False)
    args = parser.parse_args()
    drug = args.drug or input("Enter drug name (e.g. ProAmatine): ").strip()
    explicit = args.nda if args.nda else None
    res = fetch_all_for_drug(drug, explicit_ndas=explicit)
    print(json.dumps(res, indent=2))
    print("Log CSV is in downloads/<drug>/download_log.csv")

# Optional Streamlit app (run with: streamlit run fda_general_downloader.py)
def run_streamlit_app():
    try:
        import streamlit as st
    except Exception:
        print("Streamlit not installed. Run `pip install streamlit` to use UI.")
        return

    st.set_page_config(page_title="FDA PDF Downloader", layout="wide")
    st.title("FDA PDF Downloader (Generalized)")

    drug = st.text_input("Drug name (brand/generic)", "ProAmatine")
    nda_input = st.text_input("Optional NDA(s) comma-separated (e.g. NDA019815 or 019815)", "")

    if st.button("Fetch PDFs"):
        ndas = [x.strip() for x in nda_input.split(",")] if nda_input.strip() else None
        with st.spinner("Fetching... this can take a minute or two depending on site responses"):
            results = fetch_all_for_drug(drug, explicit_ndas=ndas)
        st.success("Done")
        st.subheader("Results")
        st.write("NDA candidates:", results["NDA_numbers"])
        st.write("Drugs@FDA downloaded files:")
        for f in results["Drugs@FDA"]:
            st.write(f"- {f}")
        st.write("DailyMed PDFs:")
        for f in results["DailyMed"]:
            st.write(f"- {f}")
        st.write("PSG PDFs:")
        for f in results["PSG"]:
            st.write(f"- {f}")
        st.write("Orange Book search link:", results["OrangeBook"])
        log_path = os.path.join(DOWNLOAD_ROOT, safe_filename(drug.strip().replace("/", "_")), LOG_FILENAME)
        if os.path.exists(log_path):
            st.download_button("Download CSV log", data=open(log_path, "rb"), file_name=os.path.basename(log_path))

if __name__ == "__main__":
    # detect if running under streamlit by env var
    import sys
    run_streamlit_app()
    # if "streamlit" in sys.argv[0] or ("streamlit" in " ".join(sys.argv)):
    #     run_streamlit_app()
    # else:
    #     main_cli()
