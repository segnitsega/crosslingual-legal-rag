"""Polite legal-document downloader with robots.txt checks and sources.csv manifest.
ertrtyyu
Follows Step 1 of the implementation guide: prefer direct PDF download, discover
PDF links on index pages with BeautifulSoup, and log every file to data/sources.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
import urllib.robotparser as rp
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests

UA = {
    "User-Agent": (
        "NLP-course-legal-rag/1.0 "
        "(student project; contact: segnitsega6@gmail.com)"
    )
}
MANIFEST = Path("data/sources.csv")
RAW_DIR = Path("data/raw")
FIELDS = [
    "doc_id",
    "title",
    "lang",
    "url",
    "method",
    "date_accessed",
    "sha256",
    "licence_note",
    "local_path",
]
DEFAULT_DELAY_SEC = 1.5


def allowed(url: str, user_agent: str | None = None) -> bool:
    """Return True if robots.txt allows fetching *url* (or is unreachable).

    Uses requests with our User-Agent: urllib's RobotFileParser.read() often gets
    HTTP 403 from sites that block bare urllib, and a 403 on robots.txt is treated
    as "disallow everything".
    """
    ua = user_agent or UA["User-Agent"]
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = rp.RobotFileParser()
    parser.set_url(robots_url)
    try:
        resp = requests.get(robots_url, headers={"User-Agent": ua}, timeout=30)
        if resp.status_code in (401, 403):
            return False
        if resp.status_code >= 400:
            return True
        parser.parse(resp.text.splitlines())
        return parser.can_fetch(ua, url)
    except Exception:
        # Unreachable robots.txt → proceed carefully; note in the report.
        return True


def _extension_from_url(url: str, content_type: str | None = None) -> str:
    path_ext = os.path.splitext(urlparse(url).path)[1]
    if path_ext:
        return path_ext
    if content_type and "pdf" in content_type.lower():
        return ".pdf"
    if content_type and "html" in content_type.lower():
        return ".html"
    return ".bin"


def _append_manifest(row: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    new_file = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _existing_doc_ids() -> set[str]:
    if not MANIFEST.exists():
        return set()
    with MANIFEST.open(encoding="utf-8") as f:
        return {row["doc_id"] for row in csv.DictReader(f)}

/*download definition function*/
def download(
    doc_id: str,
    title: str,
    lang: str,
    url: str,
    licence_note: str = "official publication / check site terms",
    method: str = "direct download",
    delay_sec: float = DEFAULT_DELAY_SEC,
    force: bool = False,
) -> dict | None:
    """Download *url* into data/raw and append a sources.csv row.

    Returns the manifest row on success, or None if skipped / disallowed.
    """
    if not force and doc_id in _existing_doc_ids():
        print(f"skip (already in manifest): {doc_id}")
        return None

    if not allowed(url):
        print("robots.txt disallows:", url)
        return None

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"GET {url}")
    response = requests.get(url, headers=UA, timeout=120)
    response.raise_for_status()

    content_type = (response.headers.get("Content-Type") or "").lower()
    body = response.content
    looks_like_pdf = body[:4] == b"%PDF" or urlparse(url).path.lower().endswith(".pdf")
    if looks_like_pdf and body[:4] != b"%PDF":
        # Common failure: bot-challenge / login HTML served under a .pdf URL.
        snippet = body[:80].decode("utf-8", errors="replace").replace("\n", " ")
        print(f"  !! not a PDF (Content-Type={content_type!r}, start={snippet!r}); skipping")
        return None

    ext = _extension_from_url(url, content_type)
    path = RAW_DIR / f"{doc_id}{ext}"
    path.write_bytes(body)
    time.sleep(delay_sec)

    row = {
        "doc_id": doc_id,
        "title": title,
        "lang": lang,
        "url": url,
        "method": method,
        "date_accessed": time.strftime("%Y-%m-%d"),
        "sha256": hashlib.sha256(body).hexdigest(),
        "licence_note": licence_note,
        "local_path": str(path).replace("\\", "/"),
    }
    _append_manifest(row)
    print(f"  -> {path} ({len(body):,} bytes)")
    return row


def find_pdf_links(index_url: str, delay_sec: float = DEFAULT_DELAY_SEC) -> list[str]:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError("beautifulsoup4 is required for HTML link discovery") from exc

    """Discover absolute PDF hrefs on an index / listing page."""
    if not allowed(index_url):
        print("robots.txt disallows index:", index_url)
        return []
    response = requests.get(index_url, headers=UA, timeout=60)
    response.raise_for_status()
    time.sleep(delay_sec)
    soup = BeautifulSoup(response.text, "lxml")
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if href.lower().endswith(".pdf"):
            links.append(urljoin(index_url, href))
    return links


def download_many(entries: Iterable[dict], force: bool = False) -> list[dict]:
    """Download a sequence of dicts with keys matching download() kwargs."""
    results: list[dict] = []
    for entry in entries:
        row = download(force=force, **entry)
        if row:
            results.append(row)
    return results


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Download a legal document into data/raw and log it to sources.csv"
    )
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--lang", required=True, choices=["am", "om", "en", "mixed"])
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--licence-note",
        default="official publication / check site terms",
    )
    parser.add_argument("--method", default="direct download")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--find-pdfs",
        metavar="INDEX_URL",
        help="Only list PDF links found on INDEX_URL (no download)",
    )
    args = parser.parse_args()

    if args.find_pdfs:
        for link in find_pdf_links(args.find_pdfs):
            print(link)
        return

    download(
        doc_id=args.doc_id,
        title=args.title,
        lang=args.lang,
        url=args.url,
        licence_note=args.licence_note,
        method=args.method,
        force=args.force,
    )


if __name__ == "__main__":
    _cli()
