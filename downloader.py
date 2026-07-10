import json
import os
import re
import time
from datetime import datetime, timezone
import requests
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; fda-pdf-downloader/1.0)"}

def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)


def _is_pdf_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def _existing_download_usable(save_path: str) -> bool:
    if not os.path.isfile(save_path):
        return False
    if save_path.lower().endswith(".pdf"):
        return _is_pdf_file(save_path) and os.path.getsize(save_path) > 64
    return os.path.getsize(save_path) > 0


def download_file(url, save_path, retry=3):
    """Write URL to disk. For .pdf, re-download if file is missing or not a valid PDF (fixes flaky DailyMed)."""
    if _existing_download_usable(save_path):
        return True
    if os.path.isfile(save_path):
        try:
            os.remove(save_path)
        except OSError:
            pass
    for i in range(retry):
        try:
            r = requests.get(url, stream=True, timeout=45, headers=HEADERS)
            if r.status_code == 200:
                with open(save_path, "wb") as f:
                    for chunk in r.iter_content(8192):
                        if chunk:
                            f.write(chunk)
                if save_path.lower().endswith(".pdf"):
                    if not _is_pdf_file(save_path) or os.path.getsize(save_path) < 64:
                        print(f"[WARN] Response was not a PDF (or too small): {url}")
                        try:
                            os.remove(save_path)
                        except OSError:
                            pass
                        continue
                return True
            print(f"[WARN] HTTP {r.status_code} for {url}")
        except Exception as e:
            print(f"[WARN] attempt {i + 1} failed for {url}: {e}")
        time.sleep(1.2 * (i + 1))
    return False


def _href_is_pdf(href: str) -> bool:
    if not href:
        return False
    h = href.strip().split("#")[0]
    return bool(re.search(r"\.pdf($|\?)", h, re.I))


# ---------------------- OPENFDA / NDA ----------------------
def get_nda_from_openfda(drug_name):
    """Fetch NDA/ANDA/BLA number(s) via OpenFDA API (returns raw application strings)."""
    if not drug_name or not str(drug_name).strip():
        return []
    term = str(drug_name).strip()
    safe = term.replace('"', "")
    queries = [
        f'products.brand_name:"{safe}"+OR+products.generic_name:"{safe}"',
        f'openfda.brand_name:"{safe}"+OR+openfda.generic_name:"{safe}"',
    ]
    appls = []
    for search in queries:
        try:
            r = requests.get(
                "https://api.fda.gov/drug/drugsfda.json",
                params={"search": search, "limit": "50"},
                timeout=20,
                headers=HEADERS,
            )
            if r.status_code != 200:
                print(f"[WARN] openFDA returned {r.status_code} for query slice")
                continue
            data = r.json().get("results", [])
            appls = [d.get("application_number") for d in data if d.get("application_number")]
            appls = list(dict.fromkeys(appls))
            if appls:
                break
        except Exception as e:
            print(f"[WARN] NDA lookup failed: {e}")
    return appls


def _normalize_appl_key(appl: str) -> str:
    """Digits-only key for de-duplicating NDA019815 vs 019815."""
    return "".join(re.findall(r"\d+", str(appl)))


def merge_application_numbers(primary, supplemental):
    """Preserve order: OpenFDA first, then Orange Book / other IDs not already seen."""
    out = []
    seen_keys = set()
    for lst in (primary or [], supplemental or []):
        for a in lst:
            if not a:
                continue
            key = _normalize_appl_key(a)
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            out.append(str(a).strip())
    return out

def _normalize_appl_no(appl_no):
    """
    Normalize application_number values (like 'NDA019815', '019815', '19-815')
    into useful digit forms and variants used in FDA URLs.
    Returns list of candidate numeric strings e.g. ['019815', '19815'].
    """
    if not appl_no:
        return []
    # extract groups of digits and join
    digits = "".join(re.findall(r"\d+", str(appl_no)))
    if not digits:
        return []
    candidates = set()
    # raw digits
    candidates.add(digits)
    # zero-padded 6 digits (common for older NDAs like 019815)
    candidates.add(digits.zfill(6))
    # without leading zero
    candidates.add(digits.lstrip("0") or digits)
    # with dash (19-815)
    if len(digits) >= 5:
        # attempt split into first 2 and rest (common form)
        if len(digits) == 6:
            candidates.add(f"{digits[:2]}-{digits[2:]}")
        elif len(digits) == 5:
            candidates.add(f"{digits[:2]}-{digits[2:]}")
    return [c for c in candidates]

DAF_INDEX = "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm"


def _daf_max_pdfs() -> int:
    '''try:
        return max(0, int(os.environ.get("DRUGSFDA_MAX_PDFS", "1")))
    except ValueError:
        return 1'''
    return 100


def _dailymed_max_spls() -> int:
    try:
        return max(1, int(os.environ.get("DAILYMED_MAX_SPLS", "1")))
    except ValueError:
        return 1


def _fda_label_revision_key(basename: str) -> tuple:
    """
    Prefer higher supplement numbers in names like 019815s010lbl.pdf, 19815s5ltr.pdf.
    Returns sort key (higher is newer for labels).
    """
    low = basename.lower()
    m = re.search(r"(\d+)\s*s\s*(\d+)\s*lbl", low)
    if m:
        return (2, int(m.group(1)), int(m.group(2)))
    m2 = re.search(r"s\s*(\d+)\s*lbl", low)
    if m2:
        return (1, int(m2.group(1)), 0)
    return (0, 0, 0)


def _prioritize_daf_pdf_urls(urls: List[str]) -> List[str]:
    """Keep prescribing-label PDFs when possible; then newest-looking lbl by supplement number."""
    if not urls:
        return []
    max_n = _daf_max_pdfs()
    if max_n <= 0:
        return []
    bases = [os.path.basename(u.split("?")[0]) for u in urls]
    lbl_idx = [i for i, b in enumerate(bases) if "lbl" in b.lower()]
    pool = [urls[i] for i in lbl_idx] if lbl_idx else list(urls)
    if not pool:
        pool = list(urls)
    pool = list(dict.fromkeys(pool))
    pool.sort(key=lambda u: _fda_label_revision_key(os.path.basename(u.split("?")[0])), reverse=True)
    return pool[:max_n]


def _daf_appl_query_param(appl_no) -> str:
    """ApplNo query value for Drugs@FDA (DAF) overview — typically 6-digit for NDAs."""
    digits = "".join(re.findall(r"\d+", str(appl_no)))
    if not digits:
        return ""
    if len(digits) <= 6:
        return digits.zfill(6)
    return digits


def fetch_pdfs_from_daf_overview(appl_no, save_dir):
    """
    Scrape FDA Drugs@FDA HTML overview (same UI as the product table screenshot).
    Collects direct PDF links from Approval History / Labels / Letters sections.
    """
    appl = _daf_appl_query_param(appl_no)
    if not appl:
        return [], None
    overview_url = f"{DAF_INDEX}?event=overview.process&ApplNo={appl}"
    try:
        r = requests.get(overview_url, timeout=20, headers=HEADERS)
        if r.status_code != 200:
            print(f"[WARN] DAF overview HTTP {r.status_code} for ApplNo={appl}")
            return [], None
        if "Products on NDA" not in r.text and "Products on ANDA" not in r.text and "ApplNo" not in r.text:
            if "could not be found" in r.text.lower() or "error" in r.text[:500].lower():
                print(f"[WARN] DAF overview may not list application {appl}")
                return [], None
        soup = BeautifulSoup(r.text, "html.parser")
        pdf_urls = []
        seen = set()

        for a in soup.find_all("a", href=True):
            href = (a.get("href") or "").strip()

            print("HREF:", href)

            if _href_is_pdf(href):
                print("   --> PDF DETECTED")

            if not _href_is_pdf(href):
                continue

            full = urljoin(overview_url, href)
            print("FULL PDF URL:", full)

            if full not in seen:
                seen.add(full)
                pdf_urls.append(full)
        print("Collected PDF URLs:", pdf_urls)
        
        pdf_urls = _prioritize_daf_pdf_urls(pdf_urls)
        if not pdf_urls:
            print(f"[INFO] DAF overview loaded for {appl} but no PDF anchors found")
            return [], overview_url
        found_names = []
        for full in pdf_urls:
            fname = os.path.basename(full.split("?")[0])
            if not fname or not fname.lower().endswith(".pdf"):
                continue
            path = os.path.join(save_dir, fname)
            print(f"[INFO] DAF PDF: {full}")
            if download_file(full, path):
                found_names.append(fname)
            time.sleep(0.25)
        return list(dict.fromkeys(found_names)), overview_url
    except Exception as e:
        print(f"[WARN] DAF overview scrape failed for {appl_no}: {e}")
        return [], None


def find_fda_toc_page(appl_no):
    """
    Try Drugs@FDA TOC URLs for NDA, ANDA, and BLA layouts (pre96 and flat numbered paths).
    """
    appl_num = re.sub(r"\D", "", str(appl_no))
    if not appl_num:
        return None
    appl_variants = list(dict.fromkeys([appl_num, appl_num.zfill(6)]))
    tried = []
    toc_candidates = []

    for kind in ("nda", "anda", "bla"):
        for a in appl_variants:
            base_pre = f"https://www.accessdata.fda.gov/drugsatfda_docs/{kind}/pre96/{a}"
            for suffix in (
                "Orig1s000_TOC.cfm",
                "Orig1s000TOC.cfm",
                "Orig1s000_SumTOC.cfm",
                "Orig1s000_SumTOC.CFM",
                "Orig1s000.cfm",
            ):
                toc_candidates.append(f"{base_pre}{suffix}")
            a6 = a.zfill(6)
            for suffix in ("Orig1s000TOC.cfm", "Orig1s000_TOC.cfm", "Orig1s000_SumTOC.cfm"):
                toc_candidates.append(
                    f"https://www.accessdata.fda.gov/drugsatfda_docs/{kind}/{a6}{suffix}"
                )

    def looks_like_toc_html(text: str) -> bool:
        t = text.upper()
        return "PDF" in t or "HREF" in t or ".pdf" in text.lower()

    for url in toc_candidates:
        tried.append(url)
        try:
            r = requests.get(url, timeout=12, headers=HEADERS)
            if r.status_code == 200:
                if url.lower().endswith(".pdf"):
                    return url
                if looks_like_toc_html(r.text):
                    print(f"[INFO] Found FDA TOC page: {url}")
                    return url
        except Exception:
            pass

    for kind in ("nda", "anda", "bla"):
        parent_url = f"https://www.accessdata.fda.gov/drugsatfda_docs/{kind}/pre96/"
        try:
            idx = requests.get(parent_url, timeout=12, headers=HEADERS)
            if idx.status_code == 200:
                soup = BeautifulSoup(idx.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    if appl_num in href and "TOC" in href.upper() and href.lower().endswith(".cfm"):
                        full = urljoin(parent_url, href)
                        print(f"[INFO] Found TOC via {kind} index: {full}")
                        return full
        except Exception as e:
            print(f"[WARN] {kind} directory listing failed: {e}")

    print("[DEBUG] Tried FDA TOC URLs (showing first 16):")
    for u in tried[:16]:
        print("   ", u)
    return None


def fetch_drugsfda_pdfs_with_meta(drug_name, appl_no, save_dir):
    """
    Prefer FDA Drugs@FDA (DAF) overview HTML — same page as the public product table;
    PDFs are under Approval Date(s) and History / Labels. Fallback: legacy TOC pages.
    Returns (filenames, listing_url_or_none, source_tag).
    """
    safe_mkdir(save_dir)
    daf_files, daf_url = fetch_pdfs_from_daf_overview(appl_no, save_dir)
    if daf_files:
        print(f"[INFO] Drugs@FDA: {len(daf_files)} PDF(s) via DAF overview ({appl_no})")
        return daf_files, daf_url, "daf_overview"

    toc_url = find_fda_toc_page(appl_no)
    if not toc_url:
        print(f"[WARN] No DAF PDFs and no legacy TOC for {appl_no}")
        return [], None, None

    found = []
    try:
        if toc_url.lower().endswith(".pdf"):
            fname = os.path.basename(toc_url)
            path = os.path.join(save_dir, fname)
            if download_file(toc_url, path):
                found.append(fname)
            return found, toc_url, "legacy_toc"

        r = requests.get(toc_url, timeout=10, headers=HEADERS)
        if r.status_code != 200:
            print(f"[WARN] Could not retrieve TOC page (status {r.status_code})")
            return found, toc_url, "legacy_toc"
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href and _href_is_pdf(href):
                full = urljoin(toc_url, href)
                fname = os.path.basename(full.split("?")[0])
                path = os.path.join(save_dir, fname)
                print(f"[INFO] Downloading PDF: {full}")
                if download_file(full, path):
                    found.append(fname)
        return list(dict.fromkeys(found)), toc_url, "legacy_toc"
    except Exception as e:
        print(f"[ERROR] Error scraping TOC {toc_url}: {e}")
        return found, toc_url, "legacy_toc"


def fetch_drugsfda_pdfs(drug_name, appl_no, save_dir):
    """Download Drugs@FDA PDFs via DAF overview or legacy TOC."""
    found, _, _ = fetch_drugsfda_pdfs_with_meta(drug_name, appl_no, save_dir)
    return found


# ---------------------- PSG SECTION (CDER AccessData) ----------------------
PSG_CDER_INDEX = "https://www.accessdata.fda.gov/scripts/cder/psg/index.cfm"


def _parse_psg_cder_rows(html: str) -> List[Dict[str, Any]]:
    """
    Parse the CDER PSG HTML table (rows with class ``drugData``).

    Columns: active ingredient (linked), PDF URL text, draft/final, route,
    dosage form, application number, revision date.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict[str, Any]] = []
    for tr in soup.find_all("tr", class_="drugData"):
        tds = tr.find_all("td")
        if len(tds) < 7:
            continue
        ing_cell = tds[0]
        ing_a = ing_cell.find("a", href=True)
        ingredient = (ing_a.get_text(strip=True) if ing_a else ing_cell.get_text(strip=True)) or ""
        pdf_href = ""
        if ing_a and _href_is_pdf(ing_a.get("href") or ""):
            pdf_href = (ing_a.get("href") or "").strip()
        if not pdf_href:
            for a in tr.find_all("a", href=True):
                if _href_is_pdf(a.get("href") or ""):
                    pdf_href = (a.get("href") or "").strip()
                    break
        appl_cell = tds[5]
        appl_text = appl_cell.get_text(strip=True) or ""
        appl_digits = "".join(re.findall(r"\d+", appl_text))
        rows.append(
            {
                "active_ingredient": ingredient.strip(),
                "pdf_url": pdf_href,
                "draft_or_final": (tds[2].get_text(strip=True) if len(tds) > 2 else "") or "",
                "route": (tds[3].get_text(strip=True) if len(tds) > 3 else "") or "",
                "dosage_form": (tds[4].get_text(strip=True) if len(tds) > 4 else "") or "",
                "rld_application_number_display": appl_text.strip(),
                "rld_application_digits": appl_digits,
                "psg_revision_date": (tds[6].get_text(strip=True) if len(tds) > 6 else "") or "",
            }
        )
    return rows


def _appl_keys_for_psg_match(application_numbers: Optional[List[str]]) -> set[str]:
    """Normalized digit keys (6-digit zfill and stripped) for matching PSG RLD column."""
    keys: set[str] = set()
    for raw in application_numbers or []:
        d = "".join(re.findall(r"\d+", str(raw)))
        if not d:
            continue
        keys.add(d)
        keys.add(d.zfill(6))
        lz = d.lstrip("0") or d
        if lz:
            keys.add(lz)
            keys.add(lz.zfill(6))
    return keys


def _psg_row_matches(
    row: Dict[str, Any],
    needles: List[str],
    appl_keys: set[str],
) -> bool:
    ing_l = _normalize_psg_term(str(row.get("active_ingredient") or ""))
    if ing_l and any(nd and nd in ing_l for nd in needles):
        return True
    rd = str(row.get("rld_application_digits") or "")
    if rd and appl_keys:
        variants = {rd, rd.zfill(6), rd.lstrip("0") or rd}
        if variants & appl_keys:
            return True
    blob = " ".join(
        [
            ing_l,
            _normalize_psg_term(str(row.get("dosage_form") or "")),
            _normalize_psg_term(str(row.get("route") or "")),
        ]
    )
    if any(nd and nd in blob for nd in needles):
        return True
    return False


def _write_psg_metadata_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(path)
    if parent:
        safe_mkdir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _normalize_psg_term(s: str) -> str:
    t = re.sub(r"\s+", " ", (s or "").strip().lower())
    return t


def _psg_search_needles(terms: List[str]) -> List[str]:
    """Expand brand + ingredient phrases for loose HTML matching (e.g. Plavix vs clopidogrel)."""
    needles: List[str] = []
    seen: set[str] = set()
    for raw in terms:
        s = str(raw).strip()
        if not s:
            continue
        n = _normalize_psg_term(s)
        if n and n not in seen:
            seen.add(n)
            needles.append(n)
        # Strip common salt suffixes so "clopidogrel bisulfate" matches "clopidogrel"
        base = re.split(
            r"\b(bisulfate|hydrochloride|sulfate|mesylate|maleate|acetate|tartrate)\b",
            n,
            maxsplit=1,
        )[0].strip()
        if len(base) >= 4 and base not in seen:
            seen.add(base)
            needles.append(base)
        # First token for long ingredient names
        head = n.split(",")[0].strip().split()[0] if n else ""
        if len(head) >= 5 and head not in seen:
            seen.add(head)
            needles.append(head)
    return needles


def _psg_link_context_tag(a) -> str:
    """Collect text from nearby table row / list item / section (legacy FDA.gov listing)."""
    parts: List[str] = []
    cur = a.parent
    for _ in range(10):
        if cur is None:
            break
        name = getattr(cur, "name", "") or ""
        if name in ("tr", "tbody", "table", "article", "section", "div", "li", "p"):
            txt = cur.get_text(" ", strip=True)
            if txt:
                parts.append(txt)
                if name == "tr":
                    break
        cur = getattr(cur, "parent", None)
    blob = " ".join(parts).lower()
    title = ((a.get("title") or "") + " " + (a.get_text(" ", strip=True) or "")).strip()
    return f"{blob} {title.lower()}"


def _fetch_psg_pdfs_legacy_fda_gov(
    base_url: str, save_dir: str, needles: List[str]
) -> List[str]:
    """Fallback: static FDA.gov PSG page HTML (structure differs from CDER index)."""
    found: List[str] = []
    r = requests.get(base_url, timeout=25, headers=HEADERS)
    if r.status_code != 200:
        print(f"[WARN] PSG listing (legacy) HTTP {r.status_code}")
        return found
    soup = BeautifulSoup(r.text, "html.parser")
    pdf_anchors: List = []
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not _href_is_pdf(href):
            continue
        pdf_anchors.append(a)

    matched: List = []
    fallback_tr: List = []
    for tr in soup.find_all("tr"):
        row_low = tr.get_text(" ").lower()
        hit = any(nd in row_low for nd in needles)
        if hit:
            fallback_tr.append(tr)
        for a in tr.find_all("a", href=True):
            if not _href_is_pdf(a.get("href") or ""):
                continue
            ctx = _psg_link_context_tag(a)
            if any(nd in ctx for nd in needles):
                matched.append(a)

    if not matched and fallback_tr:
        for tr in fallback_tr:
            for a in tr.find_all("a", href=True):
                if _href_is_pdf(a.get("href") or ""):
                    matched.append(a)

    if not matched:
        for a in pdf_anchors:
            href = (a.get("href") or "").lower()
            label = (a.get_text(" ", strip=True) or "").lower()
            blob = f"{href} {label}"
            if any(nd in blob for nd in needles):
                matched.append(a)

    seen_fname: set[str] = set()
    for a in matched:
        href = (a.get("href") or "").strip()
        full = urljoin(base_url, href)
        fname = os.path.basename(full.split("?")[0]) or "download.pdf"
        if fname.lower() in seen_fname:
            continue
        seen_fname.add(fname.lower())
        path = os.path.join(save_dir, fname)
        print(f"[INFO] PSG PDF (legacy listing): {full}")
        if download_file(full, path):
            found.append(fname)
        time.sleep(0.2)
    return list(dict.fromkeys(found))


def fetch_psg_pdfs(
    drug_name: str,
    save_dir: str,
    search_terms: Optional[List[str]] = None,
    *,
    listing_url: Optional[str] = None,
    application_numbers_for_psg: Optional[List[str]] = None,
    psg_metadata_json_path: Optional[str] = None,
) -> Tuple[List[str], Optional[str]]:
    """
    Download PSG PDFs from the FDA CDER AccessData PSG database (``index.cfm``).

    Rows are matched by active ingredient / dosage form text (from ``drug_name`` +
    ``search_terms``) and/or Orange Book-style application numbers (RLD column on
    the PSG site). Structured metadata is written next to the ingest manifest
    (``metadata/psg_cder_index.json`` by default).

    Falls back to the static FDA.gov PSG page only if the CDER index cannot be
    parsed.
    """
    safe_mkdir(save_dir)
    found: List[str] = []
    meta_out: Optional[str] = None
    terms_raw: List[str] = []
    if drug_name:
        terms_raw.append(str(drug_name).strip())
    for x in search_terms or []:
        s = str(x).strip()
        if s and s.lower() not in {t.lower() for t in terms_raw}:
            terms_raw.append(s)
    needles = _psg_search_needles(terms_raw)
    if not needles:
        return found, meta_out

    appl_keys = _appl_keys_for_psg_match(application_numbers_for_psg)
    default_meta = os.path.join(os.path.dirname(save_dir), "metadata", "psg_cder_index.json")
    meta_path = psg_metadata_json_path or default_meta

    cder_listing = listing_url or PSG_CDER_INDEX
    use_cder = "accessdata.fda.gov" in cder_listing and "psg" in cder_listing.lower()

    cder_parsed_ok = False
    try:
        if use_cder:
            r = requests.get(
                cder_listing,
                params={"event": "Home.Search"},
                timeout=90,
                headers=HEADERS,
            )
            if r.status_code != 200:
                print(f"[WARN] CDER PSG index HTTP {r.status_code}")
            else:
                index_rows = _parse_psg_cder_rows(r.text)
                if not index_rows:
                    print("[WARN] CDER PSG page contained no drugData rows (layout may have changed)")
                else:
                    cder_parsed_ok = True
                    matched_rows = [
                        row for row in index_rows if _psg_row_matches(row, needles, appl_keys)
                    ]
                    listing_effective = r.url
                    payload = {
                        "source": "cder_accessdata_psg",
                        "listing_url": listing_effective,
                        "fetched_at": datetime.now(timezone.utc).isoformat(),
                        "search_needles": needles,
                        "application_match_keys": sorted(appl_keys),
                        "index_row_count": len(index_rows),
                        "matched_row_count": len(matched_rows),
                        "matched_rows": matched_rows,
                        "guidance_topics_note": (
                            "PSG PDFs typically cover dissolution methods, bioequivalence study design, "
                            "and PK/endpoints; extract details from the downloaded PDF text."
                        ),
                    }
                    _write_psg_metadata_json(meta_path, payload)
                    meta_out = meta_path

                    seen_pdf: set[str] = set()
                    for row in matched_rows:
                        href = (row.get("pdf_url") or "").strip()
                        if not _href_is_pdf(href):
                            continue
                        full = href
                        fname = os.path.basename(full.split("?")[0]) or "download.pdf"
                        key = fname.lower()
                        if key in seen_pdf:
                            continue
                        seen_pdf.add(key)
                        path = os.path.join(save_dir, fname)
                        print(f"[INFO] PSG PDF: {full}")
                        if download_file(full, path):
                            found.append(fname)
                        time.sleep(0.2)

                    if not matched_rows:
                        print(
                            "[WARN] CDER PSG index parsed but no rows matched needles / application numbers"
                        )

        if not found and not cder_parsed_ok:
            legacy_url = "https://www.fda.gov/drugs/guidances-drugs/product-specific-guidances-generic-drug-development"
            found = _fetch_psg_pdfs_legacy_fda_gov(legacy_url, save_dir, needles)
    except Exception as e:
        print(f"[WARN] PSG fetch failed: {e}")
        if not found and not cder_parsed_ok:
            legacy_url = "https://www.fda.gov/drugs/guidances-drugs/product-specific-guidances-generic-drug-development"
            found = _fetch_psg_pdfs_legacy_fda_gov(legacy_url, save_dir, needles)

    return list(dict.fromkeys(found)), meta_out

# ---------------------- DAILYMED SECTION ----------------------
def _dailymed_fetch_rows(
    drug_name: str,
    name_type: str,
    *,
    pagesize: int = 50,
    max_pages: int = 1,
) -> List[dict]:
    base = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
    rows: List[dict] = []
    for page in range(1, max_pages + 1):
        for attempt in range(3):
            try:
                r = requests.get(
                    base,
                    params={
                        "drug_name": drug_name,
                        "name_type": name_type,
                        "pagesize": pagesize,
                        "page": page,
                    },
                    timeout=30,
                    headers=HEADERS,
                )
                if r.status_code != 200:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                payload = r.json()
                chunk = payload.get("data") or []
                rows.extend(chunk)
                break
            except Exception as e:
                print(f"[WARN] DailyMed lookup attempt {attempt + 1} ({drug_name!r}, {name_type}, p{page}): {e}")
                time.sleep(1.0 * (attempt + 1))
    return rows


def _dailymed_published_sort_key(row: dict) -> int:
    raw = row.get("published_date") or row.get("published") or row.get("last_updated") or ""
    s = str(raw).strip()
    if not s:
        return 0
    if re.fullmatch(r"\d{8}", s):
        try:
            return int(s)
        except ValueError:
            return 0
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y-%m-%dT%H:%M:%S"):
        try:
            return int(datetime.strptime(s[:19], fmt).timestamp())
        except ValueError:
            continue
    return 0


def _dailymed_title(row: dict) -> str:
    return str(row.get("title") or row.get("spltitle") or row.get("name") or "").strip()


def _score_dailymed_row(row: dict, brand_hints: List[str], ingredient_hints: List[str]) -> float:
    title_l = _dailymed_title(row).lower()
    score = 0.0
    for b in brand_hints:
        b = str(b).strip().lower()
        if len(b) >= 3 and b in title_l:
            score += 12.0
    for ing in ingredient_hints:
        ing = str(ing).strip().lower()
        if len(ing) >= 4 and ing in title_l:
            score += 6.0
        head = ing.split(",")[0].strip().split()[0] if ing else ""
        if len(head) >= 5 and head in title_l:
            score += 4.0
    return score


def _dedupe_rows_by_setid(rows: List[dict]) -> List[dict]:
    seen: set[str] = set()
    out: List[dict] = []
    for r in rows:
        sid = str(r.get("setid") or "").strip()
        if not sid:
            continue
        sl = sid.lower()
        if sl in seen:
            continue
        seen.add(sl)
        out.append(r)
    return out


def get_dailymed_setids(
    drug_name: str,
    alternate_names: Optional[List[str]] = None,
    *,
    brand_names: Optional[List[str]] = None,
    ingredient_names: Optional[List[str]] = None,
) -> List[str]:
    """
    Resolve a small set of SPL setIds (default 1) for DailyMed PDF download.

    When ``brand_names`` / ``ingredient_names`` are provided (e.g. from Orange Book),
    queries brand API (``b``) then ingredient (``g``), ranks by SPL title vs those
    hints, and returns at most ``DAILYMED_MAX_SPLS`` (default 1).

    When both are omitted, uses a capped legacy search (brand ``b`` then ``both``).
    """
    max_spls = _dailymed_max_spls()
    primary = str(drug_name).strip() if drug_name else ""
    alternate_names = list(alternate_names or [])
    structured = brand_names is not None or ingredient_names is not None

    brand_scoring: List[str] = []
    ing_scoring: List[str] = []
    collected: List[dict] = []

    if structured:
        brand_api = [str(x).strip() for x in (brand_names or []) if str(x).strip()]
        ing_api = [str(x).strip() for x in (ingredient_names or []) if str(x).strip()]
        if primary and primary.lower() not in {b.lower() for b in brand_api}:
            brand_api.insert(0, primary)
        brand_scoring = list(dict.fromkeys(brand_api))
        ing_scoring = list(dict.fromkeys(ing_api))

        for b in brand_api[:6]:
            collected.extend(_dailymed_fetch_rows(b, "b", pagesize=40, max_pages=1))
        if not collected:
            for ing in ing_api[:4]:
                collected.extend(_dailymed_fetch_rows(ing, "g", pagesize=25, max_pages=1))
        if not collected and primary:
            collected.extend(_dailymed_fetch_rows(primary, "both", pagesize=20, max_pages=1))
    else:
        candidates: List[str] = []
        if primary:
            candidates.append(primary)
        for x in alternate_names:
            s = str(x).strip()
            if s and s.lower() not in {c.lower() for c in candidates}:
                candidates.append(s)
        brand_scoring = list(dict.fromkeys(candidates[:12]))
        ing_scoring = brand_scoring[1:8]

        for name in candidates[:6]:
            collected.extend(_dailymed_fetch_rows(name, "b", pagesize=30, max_pages=1))
        if not collected:
            for name in candidates[:3]:
                collected.extend(_dailymed_fetch_rows(name, "both", pagesize=20, max_pages=1))
        if not collected and primary:
            collected.extend(_dailymed_fetch_rows(primary, "both", pagesize=20, max_pages=1))

    collected = _dedupe_rows_by_setid(collected)
    if not collected:
        return []

    def sort_key(r: dict) -> tuple:
        sc = _score_dailymed_row(r, brand_scoring, ing_scoring)
        pub = _dailymed_published_sort_key(r)
        return (sc, pub)

    collected.sort(key=sort_key, reverse=True)
    out_ids: List[str] = []
    seen: set[str] = set()
    for r in collected:
        sid = str(r.get("setid") or "").strip()
        if not sid:
            continue
        if sid.lower() in seen:
            continue
        seen.add(sid.lower())
        out_ids.append(sid)
        if len(out_ids) >= max_spls:
            break
    return out_ids


def fetch_dailymed_pdfs(drug_name: str, setids: List[str], save_dir: str):
    safe_mkdir(save_dir)
    found: List[str] = []
    safe_stem = re.sub(r"[^\w\-]+", "_", drug_name.strip())[:80] or "drug"
    for sid in setids:
        sid = sid.strip()
        if not sid:
            continue
        pdf_url = f"https://dailymed.nlm.nih.gov/dailymed/downloadpdffile.cfm?setId={sid}"
        fname = f"{safe_stem}_{sid}.pdf"
        path = os.path.join(save_dir, fname)
        if download_file(pdf_url, path):
            found.append(fname)
        time.sleep(0.35)
    return list(dict.fromkeys(found))

# ---------------------- MASTER ----------------------
def get_drug_docs(
    drug_name,
    supplemental_application_numbers=None,
    rld_rs_app_numbers=None,
    dailymed_alternate_names=None,
    dailymed_brand_names=None,
    dailymed_ingredient_names=None,
    psg_search_terms=None,
    openfda_query_name=None,
):
    base_dir = os.path.join("downloads", drug_name)
    os.makedirs(base_dir, exist_ok=True)

    api_name = (openfda_query_name or "").strip() or drug_name

    nda_openfda = get_nda_from_openfda(api_name)
    nda_numbers = merge_application_numbers(nda_openfda, supplemental_application_numbers or [])
    print(f"[INFO] Application numbers (OpenFDA + Orange Book fallback): {nda_numbers}")

    fda_docs = []
    drugsfda_attempts = []
    for nda in nda_numbers:
        docs, listing_url, src = fetch_drugsfda_pdfs_with_meta(
            api_name, nda, os.path.join(base_dir, "Drugs@FDA")
        )
        fda_docs.extend(docs)
        drugsfda_attempts.append(
            {
                "application_number": nda,
                "listing_url": listing_url,
                "fetch_source": src,
                "pdf_files_downloaded": len(docs),
            }
        )

    merged_psg_terms: List[str] = []
    for lst in (psg_search_terms or [], dailymed_brand_names or [], dailymed_ingredient_names or []):
        for x in lst:
            s = str(x).strip()
            if s and s.lower() not in {t.lower() for t in merged_psg_terms}:
                merged_psg_terms.append(s)
    psg_applications = merge_application_numbers(rld_rs_app_numbers or [], nda_numbers)
    psg_docs, psg_meta_path = fetch_psg_pdfs(
        api_name,
        os.path.join(base_dir, "PSG"),
        search_terms=merged_psg_terms,
        application_numbers_for_psg=psg_applications,
    )

    setids = get_dailymed_setids(
        api_name,
        alternate_names=dailymed_alternate_names,
        brand_names=dailymed_brand_names,
        ingredient_names=dailymed_ingredient_names,
    )
    print(f"[INFO] DailyMed setIds: {setids}")
    dailymed_docs = fetch_dailymed_pdfs(api_name, setids, os.path.join(base_dir, "DailyMed"))

    return {
        "NDAs": nda_numbers,
        "NDAs_openfda_only": nda_openfda,
        "SetIDs": setids,
        "Drugs@FDA": fda_docs,
        "DrugsFDA_attempts": drugsfda_attempts,
        "ProductSpecificGuidances": psg_docs,
        "PSG_metadata_path": psg_meta_path,
        "DailyMed": dailymed_docs,
    }
