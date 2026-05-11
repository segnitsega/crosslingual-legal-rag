"""Fetch and parse HTML pages, including multilingual legal text and PDF links."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Tag

from .base_scraper import BaseScraper, normalize_text

logger = logging.getLogger(__name__)

_SKIP_HREF_PREFIXES = ("mailto:", "javascript:", "tel:", "data:", "ftp:")
_NON_HTML_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".css",
    ".js",
    ".ico",
    ".zip",
    ".mp3",
    ".mp4",
    ".woff",
    ".woff2",
    ".pdf",
}


class HTMLScraper:
    """Parse static HTML returned by :class:`BaseScraper`.

    Website-specific CSS selectors and URL patterns are optional. Direct
    ``.pdf`` links are collected either way, and the original characters of
    the page are preserved.
    """

    def __init__(
        self,
        base_scraper: BaseScraper | None = None,
        *,
        pdf_selectors: list[str] | None = None,
        pdf_url_pattern: str | None = None,
    ) -> None:
        self.base_scraper = base_scraper or BaseScraper()
        self.pdf_selectors = list(pdf_selectors or [])
        self.pdf_url_pattern = pdf_url_pattern

    def fetch(
        self,
        url: str,
        *,
        pdf_selectors: list[str] | None = None,
        pdf_url_pattern: str | None = None,
        html_output_dir: Path | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Download one HTML page and return its parsed structure."""

        response = self.base_scraper.get(url, timeout=timeout)
        try:
            content = response.content
            final_url = str(response.url)
            status_code = response.status_code
        finally:
            response.close()

        parsed = self.parse(
            content,
            final_url,
            requested_url=url,
            status_code=status_code,
            pdf_selectors=pdf_selectors,
            pdf_url_pattern=pdf_url_pattern,
        )
        if html_output_dir is not None:
            parsed["html_path"] = str(self.save_html(html_output_dir, final_url, content))
        else:
            parsed["html_path"] = None
        return parsed

    def parse(
        self,
        html: bytes | str,
        base_url: str,
        *,
        requested_url: str | None = None,
        status_code: int | None = None,
        pdf_selectors: list[str] | None = None,
        pdf_url_pattern: str | None = None,
    ) -> dict[str, Any]:
        """Parse HTML bytes or text into title, readable text, links, and PDFs.

        ``base_url`` is the page URL used to resolve relative links. It should
        be the final URL after redirects.
        """

        if isinstance(html, str):
            soup = BeautifulSoup(html, "html.parser")
        else:
            soup = BeautifulSoup(html, "html.parser")

        selectors = self.pdf_selectors if pdf_selectors is None else pdf_selectors
        pattern_text = self.pdf_url_pattern if pdf_url_pattern is None else pdf_url_pattern
        pattern = re.compile(pattern_text) if pattern_text else None

        title = ""
        if soup.title and soup.title.string:
            title = normalize_text(soup.title.get_text(" ", strip=True))
        elif soup.title:
            title = normalize_text(soup.title.get_text(" ", strip=True))

        links, pdf_links = self._extract_links(soup, base_url, selectors, pattern)
        text = self._readable_text(soup)
        return {
            "url": requested_url or base_url,
            "final_url": base_url,
            "status_code": status_code,
            "title": title,
            "text": text,
            "links": links,
            "pdf_links": pdf_links,
            "html_path": None,
        }

    def save_html(self, directory: Path, url: str, content: bytes | str) -> Path:
        """Save the fetched document as UTF-8 HTML without altering characters."""

        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        path = directory / f"{digest}.html"
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)
        logger.info("Saved HTML from %s to %s", url, path)
        return path

    def _extract_links(
        self,
        soup: BeautifulSoup,
        base_url: str,
        pdf_selectors: list[str],
        pdf_url_pattern: re.Pattern[str] | None,
    ) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, str]]]:
        internal: list[dict[str, str]] = []
        external: list[dict[str, str]] = []
        pdf_links: list[dict[str, str]] = []
        seen_pages: set[str] = set()
        seen_pdfs: set[str] = set()
        base_host = _host_key(base_url)
        refs, selector_pdf_ids = self._candidate_refs(soup, pdf_selectors)

        for tag, href in refs:
            absolute = self._absolute_url(base_url, href)
            if absolute is None:
                continue
            text = normalize_text(tag.get_text(" ", strip=True)) if isinstance(tag, Tag) else ""
            record = {"url": absolute, "text": text}
            is_pdf = self._is_pdf_candidate(
                tag,
                absolute,
                selector_pdf_ids,
                pdf_url_pattern,
            )
            if is_pdf and absolute not in seen_pdfs:
                seen_pdfs.add(absolute)
                filename = _filename_from_url(absolute)
                pdf_links.append({**record, "filename": filename})

            if absolute in seen_pages:
                continue
            seen_pages.add(absolute)
            if _host_key(absolute) == base_host:
                internal.append(record)
            else:
                external.append(record)

        return {"internal": internal, "external": external}, pdf_links

    def _candidate_refs(
        self,
        soup: BeautifulSoup,
        pdf_selectors: list[str],
    ) -> tuple[list[tuple[Tag, str]], set[int]]:
        found: list[tuple[Tag, str]] = []
        seen: set[tuple[int, str]] = set()
        selector_pdf_ids: set[int] = set()

        def add(tag: Tag, href: str | None, *, from_selector: bool = False) -> None:
            if not isinstance(href, str) or not href.strip():
                return
            marker = (id(tag), href)
            if marker not in seen:
                seen.add(marker)
                found.append((tag, href))
            if from_selector:
                selector_pdf_ids.add(id(tag))

        for tag in soup.find_all(["a", "area", "iframe", "embed", "object"]):
            if not isinstance(tag, Tag):
                continue
            add(tag, tag.get("href") or tag.get("src") or tag.get("data"))

        for selector in pdf_selectors:
            try:
                matches = soup.select(selector)
            except Exception as exc:
                logger.warning("Ignoring invalid PDF selector %r: %s", selector, exc)
                continue
            for tag in matches:
                if not isinstance(tag, Tag):
                    continue
                add(
                    tag,
                    tag.get("href")
                    or tag.get("src")
                    or tag.get("data")
                    or tag.get("data-href")
                    or tag.get("data-url"),
                    from_selector=True,
                )
        return found, selector_pdf_ids

    def _absolute_url(self, base_url: str, href: str) -> str | None:
        raw = href.strip()
        if not raw or raw.startswith("#") or raw.lower().startswith(_SKIP_HREF_PREFIXES):
            return None
        absolute = urljoin(base_url, raw)
        absolute, _fragment = urldefrag(absolute)
        parsed = urlsplit(absolute)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        return urlunsplit(parsed)

    def _is_pdf_candidate(
        self,
        tag: Tag,
        absolute_url: str,
        selector_pdf_ids: set[int],
        pdf_url_pattern: re.Pattern[str] | None,
    ) -> bool:
        path = urlsplit(absolute_url).path.lower()
        if path.endswith(".pdf"):
            return True
        if pdf_url_pattern and pdf_url_pattern.search(absolute_url):
            return True
        link_type = (tag.get("type") or "").lower()
        if isinstance(link_type, str) and "application/pdf" in link_type:
            return True
        return id(tag) in selector_pdf_ids

    def _readable_text(self, soup: BeautifulSoup) -> str:
        for tag in soup.find_all(["script", "style", "noscript", "template"]):
            tag.decompose()
        raw = soup.get_text("\n")
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        lines = [normalize_text(line).strip() for line in raw.split("\n")]
        return "\n".join(line for line in lines if line)


def _host_key(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    if host.startswith("www."):
        return host[4:]
    return host


def _filename_from_url(url: str) -> str:
    from urllib.parse import unquote

    name = Path(unquote(urlsplit(url).path)).name
    return normalize_text(name)


def is_probably_html_page(url: str) -> bool:
    """Return whether a URL is worth opening as another HTML page."""

    path = urlsplit(url).path.lower()
    return not any(path.endswith(suffix) for suffix in _NON_HTML_SUFFIXES)
