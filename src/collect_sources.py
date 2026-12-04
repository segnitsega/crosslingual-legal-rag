"""Collect documents listed in data/source_inventory.csv into data/raw.

Usage:
  python -m src.collect_sources                 # download all inventory rows
  python -m src.collect_sources --priority 1    # only high-priority rows
  python -m src.collect_sources --lang am       # Amharic only
  python -m src.collect_sources --dry-run       # print planned downloads
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    from .download import download
except ImportError:
    from download import download

INVENTORY = Path("data/source_inventory.csv")


def load_inventory(path: Path = INVENTORY) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def filter_entries(
    entries: list[dict],
    *,
    lang: str | None = None,
    priority: int | None = None,
    doc_ids: list[str] | None = None,
) -> list[dict]:
    out = entries
    if lang:
        out = [e for e in out if e["lang"] == lang]
    if priority is not None:
        out = [e for e in out if int(e.get("priority", 99)) <= priority]
    if doc_ids:
        wanted = set(doc_ids)
        out = [e for e in out if e["doc_id"] in wanted]
    return out


def collect(
    entries: list[dict],
    *,
    dry_run: bool = False,
    force: bool = False,
) -> list[dict]:
    results: list[dict] = []
    for entry in entries:
        print(
            f"[{entry['doc_id']}] {entry['lang']} | {entry['title'][:60]}…"
            if len(entry["title"]) > 60
            else f"[{entry['doc_id']}] {entry['lang']} | {entry['title']}"
        )
        if dry_run:
            print(f"  would fetch: {entry['url']}")
            continue
        row = download(
            doc_id=entry["doc_id"],
            title=entry["title"],
            lang=entry["lang"],
            url=entry["url"],
            licence_note=entry.get("licence_note")
            or "official publication / check site terms",
            method=entry.get("method") or "direct download",
            force=force,
        )
        if row:
            results.append(row)
    return results


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Download legal sources from data/source_inventory.csv"
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=INVENTORY,
        help="CSV inventory path (default: data/source_inventory.csv)",
    )
    parser.add_argument("--lang", choices=["am", "om", "en", "mixed"])
    parser.add_argument(
        "--priority",
        type=int,
        help="Only rows with priority <= this value (1 = highest)",
    )
    parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        help="Limit to one or more doc_id values (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    entries = filter_entries(
        load_inventory(args.inventory),
        lang=args.lang,
        priority=args.priority,
        doc_ids=args.doc_ids,
    )
    if not entries:
        print("No inventory rows matched the filters.")
        return

    print(f"Planned downloads: {len(entries)}")
    results = collect(entries, dry_run=args.dry_run, force=args.force)
    if not args.dry_run:
        print(f"Downloaded/logged: {len(results)} file(s)")


if __name__ == "__main__":
    _cli()
