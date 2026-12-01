"""Discover PDF links from a legal website and add them to source_inventory.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

from .source_manager import SourceManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover PDF links and add them to the source inventory."
    )
    parser.add_argument("--name", required=True, help="Short name for this website")
    url_args = parser.add_mutually_exclusive_group(required=True)
    url_args.add_argument("--url", help="Scrape one website page")
    url_args.add_argument(
        "--urls-file",
        type=Path,
        help="File containing one website page URL per line",
    )
    parser.add_argument("--lang", choices=["am", "om", "en", "mixed"], default="mixed")
    parser.add_argument("--scraper-type", choices=["html", "browser"], default="html")
    parser.add_argument("--inventory", type=Path, help="Inventory CSV path")
    parser.add_argument("--follow-internal", action="store_true")
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--allowed-path-regex")
    parser.add_argument("--pdf-url-pattern")
    parser.add_argument("--pdf-selector", action="append", dest="pdf_selectors")
    parser.add_argument("--licence-note", default="Verify source website terms")
    parser.add_argument("--priority", type=int, default=3)
    parser.add_argument("--request-delay-seconds", type=float, default=1.0)
    parser.add_argument("--no-save-html", action="store_true")
    args = parser.parse_args()

    if args.url:
        urls = [args.url]
    else:
        try:
            urls = _load_urls(args.urls_file)
        except OSError as exc:
            parser.error(f"Cannot read URL list {args.urls_file}: {exc}")
        if not urls:
            parser.error(f"No webpage URLs found in {args.urls_file}")

    config = {
        "lang": args.lang,
        "follow_internal": args.follow_internal,
        "max_pages": args.max_pages,
        "allowed_path_regex": args.allowed_path_regex,
        "pdf_url_pattern": args.pdf_url_pattern,
        "pdf_selectors": args.pdf_selectors or [],
        "licence_note": args.licence_note,
        "priority": args.priority,
        "request_delay_seconds": args.request_delay_seconds,
        "save_html": not args.no_save_html,
    }

    total_pages = 0
    total_links = 0
    total_added = 0
    total_skipped = 0
    succeeded = True
    with SourceManager(inventory_path=args.inventory) as manager:
        for index, url in enumerate(urls, start=1):
            source_name = args.name if len(urls) == 1 else f"{args.name}-{index:02d}"
            manager.register_source(
                source_name,
                url,
                scraper_type=args.scraper_type,
                config=config,
            )
            result = manager.scrape_source(source_name)
            total_pages += result["pages_scraped"]
            total_links += len(result["pdf_links"])
            total_added += result["inventory_added"]
            total_skipped += result["inventory_skipped"]
            succeeded = succeeded and result["success"]

            print(
                f"[{index}/{len(urls)}] {url}: "
                f"{len(result['pdf_links'])} PDF link(s), "
                f"{result['inventory_added']} added, "
                f"{result['inventory_skipped']} duplicate(s)"
            )
            for link in result["pdf_links"]:
                print(f"  PDF: {link['url']}")

    print(
        f"Finished: scraped {total_pages} page(s), discovered {total_links} PDF "
        f"link(s), added {total_added} inventory row(s), skipped {total_skipped} "
        "duplicate(s)."
    )
    print(f"Inventory: {manager.inventory_path}")
    if not succeeded:
        raise SystemExit(1)


def _load_urls(path: Path) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        url = line.strip()
        if not url or url.startswith("#") or url in seen:
            continue
        urls.append(url)
        seen.add(url)
    return urls


if __name__ == "__main__":
    main()
