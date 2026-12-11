"""Download and clean the Steamworks documentation pages listed in docs_corpus/sources.json.

For every page the script
  1. downloads the HTML (politely: one request per second, generic user agent),
  2. keeps only the article body (div.documentation_bbcode) and the page title,
  3. removes images, scripts and navigation, converts the body to Markdown,
  4. writes docs_corpus/steamworks/<path>.md with a YAML-style header (title, url, category, retrieved date).

Usage (from the project root):
    python backend/scripts/fetch_steamworks_docs.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "docs_corpus" / "sources.json"
OUT_DIR = ROOT / "docs_corpus" / "steamworks"
HEADERS = {"User-Agent": "steam-launch-advisor (university coursework; documentation RAG corpus)"}
DELAY_SECONDS = 1.0


def clean_markdown(md: str) -> str:
    md = md.replace("\xa0", " ")
    md = re.sub(r"[ \t]+\n", "\n", md)           # trailing spaces
    md = re.sub(r"\n{3,}", "\n\n", md)           # collapse blank lines
    md = re.sub(r"^#+\s*$", "", md, flags=re.M)   # empty headings
    return md.strip()


def html_to_markdown(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.select_one(".docPageTitle")
    body = soup.select_one(".documentation_bbcode")
    if title_el is None or body is None:
        raise ValueError("page layout not recognised (no title or article body)")
    for tag in body.select("img, script, style, iframe, video"):
        tag.decompose()
    for anchor in body.select("a[name]"):          # in-page anchors inside headings
        if not anchor.get_text(strip=True):
            anchor.decompose()
    # Links: keep the visible text only, so embeddings are not polluted by long URLs
    markdown = markdownify(str(body), heading_style="ATX", bullets="-", strip=["a"],
                           escape_underscores=False, escape_asterisks=False)
    return title_el.get_text(strip=True), clean_markdown(markdown)


def main() -> int:
    config = json.loads(SOURCES.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    session = requests.Session()
    failures = []
    for i, page in enumerate(config["pages"], start=1):
        url = config["base_url"] + page["path"]
        try:
            response = session.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()
            title, body = html_to_markdown(response.text)
        except Exception as exc:  # report and continue with the next page
            failures.append((url, str(exc)))
            print(f"[{i:02d}] FAILED {url}: {exc}")
            continue
        header = "\n".join([
            "---",
            f"title: {title}",
            f"url: {url}",
            f"category: {page['category']}",
            "source: Steamworks Documentation (Valve Corporation)",
            f"retrieved: {today}",
            "---",
        ])
        out_file = OUT_DIR / (page["path"].replace("/", "__") + ".md")
        out_file.write_text(f"{header}\n\n# {title}\n\n{body}\n", encoding="utf-8")
        print(f"[{i:02d}] {len(body.split()):>6,} words  {page['path']}")
        time.sleep(DELAY_SECONDS)
    print(f"\nSaved {len(config['pages']) - len(failures)} pages to {OUT_DIR}; {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
