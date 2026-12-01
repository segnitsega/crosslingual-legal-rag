"""Register legal websites and add discovered PDF links to the source inventory."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .base_scraper import BaseScraper
from .browser_scraper import BrowserScraper
from .html_scraper import HTMLScraper, is_probably_html_page

logger = logging.getLogger(__name__)

_SCRAPER_TYPES = {"html", "browser"}
_INVENTORY_FIELDS = [
    "doc_id",
    "title",
    "lang",
    "url",
    "licence_note",
    "method",
    "priority",
    "notes",
]


@dataclass
class LegalSource:
    """One configured legal website."""

    name: str
    url: str
    scraper_type: str = "html"
    config: dict[str, Any] = field(default_factory=dict)


class SourceManager:
    """Scrape legal sites and register discovered PDFs in source_inventory.csv.

    Configurations describe where a particular site keeps documents. The
    manager does not assume that every legal website uses the same HTML.

    Supported ``config`` keys:

    - ``follow_internal``: open further pages on the same host. Default ``False``.
    - ``max_pages``: maximum HTML pages to fetch. Default ``1``.
    - ``allowed_path_regex``: only follow links whose path matches this regex.
      The registered URL is always fetched.
    - ``pdf_selectors``: extra CSS selectors that identify download links.
    - ``pdf_url_pattern``: extra regular expression for PDF URLs.
    - ``request_delay_seconds``: pause between requests to the same host.
    - ``wait_for_selector`` and ``navigation_timeout_ms``: browser-scraper options.
    - ``lang``: language code for inventory rows (``am``, ``om``, ``en``, or
      ``mixed``). Default ``mixed``.
    - ``licence_note``, ``priority``, and ``notes``: inventory metadata.
    - ``save_html``: write fetched HTML under ``data/raw/html``. Default ``True``.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        base_scraper: BaseScraper | None = None,
        html_scraper: HTMLScraper | None = None,
        browser_scraper: BrowserScraper | None = None,
        inventory_path: str | Path | None = None,
        min_interval: float = 1.0,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else _default_data_dir()
        self.inventory_path = (
            Path(inventory_path)
            if inventory_path is not None
            else self.data_dir / "source_inventory.csv"
        )
        self.base_scraper = base_scraper or BaseScraper(min_interval=min_interval)
        self.html_scraper = html_scraper or HTMLScraper(self.base_scraper)
        self._browser_scraper = browser_scraper
        self._sources: dict[str, LegalSource] = {}

    def register_source(
        self,
        name: str,
        url: str,
        scraper_type: str = "html",
        config: dict[str, Any] | None = None,
    ) -> LegalSource:
        """Add or replace a named legal source."""

        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Source name cannot be empty")
        scraper = scraper_type.strip().lower()
        if scraper not in _SCRAPER_TYPES:
            raise ValueError("scraper_type must be 'html' or 'browser'")
        self.base_scraper._validate_http_url(url)
        prepared = _validate_config(dict(config or {}))
        if clean_name in self._sources:
            logger.warning("Replacing existing source %r", clean_name)
        source = LegalSource(name=clean_name, url=url, scraper_type=scraper, config=prepared)
        self._sources[clean_name] = source
        logger.info("Registered %s source %r at %s", scraper, clean_name, url)
        return source

    def list_sources(self) -> list[dict[str, Any]]:
        """Return the registered sources in insertion order."""

        return [
            {
                "name": source.name,
                "url": source.url,
                "scraper_type": source.scraper_type,
                "config": dict(source.config),
            }
            for source in self._sources.values()
        ]

    def scrape_source(
        self,
        name: str,
    ) -> dict[str, Any]:
        """Scrape one registered source and add its PDF links to the inventory."""

        source = self._sources.get(name)
        if source is None:
            known = ", ".join(self._sources) or "(none)"
            raise KeyError(f"Unknown source {name!r}. Registered sources: {known}")

        previous_interval = self.base_scraper.min_interval
        delay = source.config.get("request_delay_seconds")
        if delay is not None:
            self.base_scraper.min_interval = float(delay)
        try:
            return self._scrape(source)
        finally:
            self.base_scraper.min_interval = previous_interval

    def close(self) -> None:
        """Close the shared HTTP session."""

        self.base_scraper.close()

    def __enter__(self) -> SourceManager:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _scrape(self, source: LegalSource) -> dict[str, Any]:
        config = source.config
        max_pages = int(config.get("max_pages", 1))
        follow_internal = bool(config.get("follow_internal", False))
        allowed_pattern = config.get("allowed_path_regex")
        if follow_internal and not allowed_pattern:
            logger.warning(
                "Source %r follows internal links without allowed_path_regex. "
                "max_pages=%s limits the crawl; add a path filter before collecting a large site.",
                source.name,
                max_pages,
            )

        pages: list[dict[str, Any]] = []
        pdf_links: list[dict[str, str]] = []
        discovered: list[dict[str, str]] = []
        errors: list[dict[str, str]] = []
        seen_pages: set[str] = set()
        seen_pdfs: set[str] = set()
        queue: list[str] = [source.url]

        while queue and len(pages) < max_pages:
            url = queue.pop(0)
            canonical = _canonical_url(url)
            if canonical in seen_pages:
                continue
            seen_pages.add(canonical)
            try:
                page = self._fetch_page(source, url)
            except Exception as exc:
                logger.error("Failed to scrape %s: %s", url, exc)
                errors.append({"stage": "scrape", "url": url, "message": str(exc)})
                continue

            pages.append(page)
            for link in page.get("pdf_links") or []:
                link_url = link.get("url")
                if not link_url or link_url in seen_pdfs:
                    continue
                seen_pdfs.add(link_url)
                pdf_links.append(link)
                discovered.append(
                    _inventory_row(
                        source,
                        link,
                        page.get("final_url") or page.get("url") or url,
                    )
                )

            if not follow_internal:
                continue
            for link in (page.get("links") or {}).get("internal") or []:
                link_url = link.get("url")
                if not link_url or not is_probably_html_page(link_url):
                    continue
                if _canonical_url(link_url) in seen_pages:
                    continue
                if not _path_allowed(link_url, allowed_pattern):
                    continue
                if any(_canonical_url(queued) == _canonical_url(link_url) for queued in queue):
                    continue
                queue.append(link_url)

        inventory_added, inventory_skipped = _append_inventory(
            self.inventory_path,
            discovered,
        )

        return {
            "source": source.name,
            "url": source.url,
            "scraper_type": source.scraper_type,
            "success": not errors,
            "pages_scraped": len(pages),
            "pages": [_public_page(page) for page in pages],
            "pdf_links": pdf_links,
            "inventory_path": str(self.inventory_path),
            "inventory_added": inventory_added,
            "inventory_skipped": inventory_skipped,
            "errors": errors,
        }

    def _fetch_page(self, source: LegalSource, url: str) -> dict[str, Any]:
        config = source.config
        html_dir = self.data_dir / "raw" / "html" if config.get("save_html", True) else None
        selectors = config.get("pdf_selectors")
        pattern = config.get("pdf_url_pattern")
        if source.scraper_type == "browser":
            return self._browser().scrape(
                url,
                pdf_selectors=selectors,
                pdf_url_pattern=pattern,
                wait_for_selector=config.get("wait_for_selector"),
                navigation_timeout_ms=config.get("navigation_timeout_ms"),
                html_output_dir=html_dir,
            )
        return self.html_scraper.fetch(
            url,
            pdf_selectors=selectors,
            pdf_url_pattern=pattern,
            html_output_dir=html_dir,
        )

    def _browser(self) -> BrowserScraper:
        if self._browser_scraper is None:
            self._browser_scraper = BrowserScraper(
                html_scraper=self.html_scraper,
                user_agent=self.base_scraper.user_agent,
            )
        return self._browser_scraper


def _validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if "max_pages" in config:
        config["max_pages"] = int(config["max_pages"])
        if config["max_pages"] < 1:
            raise ValueError("max_pages must be at least 1")
    if "pdf_selectors" in config and not isinstance(config["pdf_selectors"], list):
        raise ValueError("pdf_selectors must be a list of CSS selectors")
    if "lang" in config and config["lang"] not in ("am", "om", "en", "mixed"):
        raise ValueError("lang must be 'am', 'om', 'en', or 'mixed'")
    if "priority" in config:
        config["priority"] = int(config["priority"])
        if config["priority"] < 1:
            raise ValueError("priority must be at least 1")
    for key in ("allowed_path_regex", "pdf_url_pattern"):
        if config.get(key):
            try:
                re.compile(str(config[key]))
            except re.error as exc:
                raise ValueError(f"Invalid regular expression for {key}: {exc}") from exc
    if "request_delay_seconds" in config and float(config["request_delay_seconds"]) < 0:
        raise ValueError("request_delay_seconds cannot be negative")
    return config


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def _inventory_row(
    source: LegalSource,
    link: dict[str, str],
    page_url: str,
) -> dict[str, str]:
    url = link["url"]
    filename = link.get("filename", "").strip()
    if filename:
        title = (
            Path(filename).stem
            if Path(filename).suffix.lower() == ".pdf"
            else filename
        )
    else:
        title = link.get("text", "").strip() or url
    title_slug = _slug(title)[:40] or "document"
    source_slug = _slug(source.name)[:32] or "source"
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    config = source.config
    notes = str(config.get("notes") or "").strip()
    discovered_note = f"Discovered on {page_url}"
    if notes:
        notes = f"{notes}; {discovered_note}"
    else:
        notes = discovered_note

    return {
        "doc_id": f"{source_slug}_{title_slug}_{digest}",
        "title": title,
        "lang": str(config.get("lang") or "mixed"),
        "url": url,
        "licence_note": str(
            config.get("licence_note") or "Verify source website terms"
        ),
        "method": "discovered PDF link",
        "priority": str(config.get("priority", 3)),
        "notes": notes,
    }


def _append_inventory(
    path: Path,
    rows: list[dict[str, str]],
) -> tuple[int, int]:
    if not rows:
        return 0, 0

    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    if file_exists:
        with path.open(newline="", encoding="utf-8") as inventory:
            reader = csv.DictReader(inventory)
            if reader.fieldnames != _INVENTORY_FIELDS:
                raise ValueError(
                    f"{path} must have these columns in order: "
                    f"{', '.join(_INVENTORY_FIELDS)}"
                )
            existing = list(reader)
    else:
        existing = []

    known_urls = {row.get("url", "") for row in existing}
    known_ids = {row.get("doc_id", "") for row in existing}
    new_rows: list[dict[str, str]] = []
    skipped = 0
    for row in rows:
        if row["url"] in known_urls:
            skipped += 1
            continue
        if row["doc_id"] in known_ids:
            raise ValueError(f"Generated duplicate doc_id: {row['doc_id']}")
        new_rows.append(row)
        known_urls.add(row["url"])
        known_ids.add(row["doc_id"])

    if new_rows:
        with path.open("a", newline="", encoding="utf-8") as inventory:
            writer = csv.DictWriter(inventory, fieldnames=_INVENTORY_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerows(new_rows)
    return len(new_rows), skipped


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _canonical_url(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return f"{parts.scheme.lower()}://{host}{path}"


def _path_allowed(url: str, pattern: str | None) -> bool:
    if not pattern:
        return True
    compiled = re.compile(pattern)
    path = urlsplit(url).path or "/"
    candidates = {path, path.rstrip("/") or "/"}
    if not path.endswith("/"):
        candidates.add(path + "/")
    return any(compiled.search(candidate) for candidate in candidates)


def _public_page(page: dict[str, Any]) -> dict[str, Any]:
    text = page.get("text") or ""
    return {
        "url": page.get("url"),
        "final_url": page.get("final_url"),
        "status_code": page.get("status_code"),
        "title": page.get("title"),
        "text": text,
        "text_characters": len(text),
        "internal_links": len((page.get("links") or {}).get("internal") or []),
        "external_links": len((page.get("links") or {}).get("external") or []),
        "pdf_links": page.get("pdf_links") or [],
        "html_path": page.get("html_path"),
    }


