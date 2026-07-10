import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import pandas as pd
import time

BASE_URL = "https://www.accessdata.fda.gov/scripts/cder/dissolution/dsp_getallData.cfm"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.accessdata.fda.gov/scripts/cder/dissolution/index.cfm",
    "Connection": "keep-alive",
}


def safe_get(url, retries=5, delay=3):
    """Handles FDA anti-bot 404 redirects automatically."""
    for i in range(retries):
        resp = requests.get(url, headers=HEADERS, timeout=40)
        
        # If FDA blocks it, html contains "abuse-detection"
        if "abuse-detection" in resp.text or resp.status_code == 404:
            print(f"[WARNING] Blocked attempt {i+1}/{retries}. Retrying...")
            time.sleep(delay)
            continue
        
        resp.raise_for_status()
        return resp
    
    raise Exception("FDA server blocked scraping after multiple retries.")


def fetch_psg_table():
    """Scrape full PSG table with anti-blocking logic."""
    print("[INFO] Fetching PSG page...")
    response = safe_get(BASE_URL)

    soup = BeautifulSoup(response.text, "lxml")
    table = soup.find("table")

    if not table:
        raise ValueError("Table not found — FDA may be blocking access again.")

    rows = table.find_all("tr")

    # Extract headers
    header_cells = rows[0].find_all(["th", "td"])
    headers = [h.get_text(strip=True) for h in header_cells]

    data = []

    for row in rows[1:]:
        cells = row.find_all("td")
        if not cells:
            continue

        row_data = []
        for col in cells:
            a = col.find("a")
            if a and a.get("href"):
                pdf_url = urljoin(BASE_URL, a.get("href"))
                row_data.append(pdf_url)
            else:
                row_data.append(col.get_text(strip=True))

        data.append(row_data)

    df = pd.DataFrame(data, columns=headers)
    return df


if __name__ == "__main__":
    df = fetch_psg_table()
    print(df.head())
    df.to_csv("psg_dissolution_guidance.csv", index=False)
    print("✔ Saved: psg_dissolution_guidance.csv")
