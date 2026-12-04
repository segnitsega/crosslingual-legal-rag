"""Build data/processed/corpus.jsonl from extracted page JSONL files."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

try:
    from .chunker import chunk_decision, chunk_law, dedupe
    from .extract import strip_repeated_lines
except ImportError:
    from chunker import chunk_decision, chunk_law, dedupe
    from extract import strip_repeated_lines

# Docs without article markers → paragraph/decision chunking
DECISION_STYLE = {
    "oromia_law_journal_om",
}


def build_corpus(
    sources_csv: Path = Path("data/sources.csv"),
    extracted_dir: Path = Path("data/extracted"),
    out_path: Path = Path("data/processed/corpus.jsonl"),
) -> list[dict]:
    meta = {
        row["doc_id"]: row
        for row in csv.DictReader(sources_csv.open(encoding="utf-8"))
    }
    all_chunks: list[dict] = []

    paths = sorted(extracted_dir.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"No extracted JSONL files under {extracted_dir}")

    for path in paths:
        doc_id = path.stem
        if doc_id not in meta:
            print(f"skip (not in sources.csv): {doc_id}")
            continue
        pages = [
            (row["page"], row["text"])
            for row in (json.loads(line) for line in path.open(encoding="utf-8"))
        ]
        pages = strip_repeated_lines(pages)
        text = "\n".join(t for _, t in pages)
        info = meta[doc_id]
        lang = info["lang"]
        title = info["title"]
        url = info["url"]

        if doc_id in DECISION_STYLE:
            chunks = chunk_decision(text, doc_id, title, lang, url)
        elif lang == "om" and not re_search_keewwata(text):
            chunks = chunk_decision(text, doc_id, title, lang, url)
        else:
            chunks = chunk_law(text, doc_id, title, lang, url)

        print(f"{doc_id}: {len(chunks)} chunks before dedupe")
        all_chunks.extend(chunks)

    before = len(all_chunks)
    all_chunks = dedupe(all_chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("chunks before/after dedupe:", before, len(all_chunks))
    print(collections.Counter((c["law_id"], c["lang"]) for c in all_chunks))
    _sanity(all_chunks)
    return all_chunks


def re_search_keewwata(text: str) -> bool:
    import re

    return bool(re.search(r"(?i)\bkeewwata\s+\d+", text))


def _sanity(chunks: list[dict]) -> None:
    if not chunks:
        print("WARNING: empty corpus")
        return
    longish = [c for c in chunks if len(c["text_raw"].split()) > 300]
    missing = [
        c["id"]
        for c in chunks
        if not c.get("article") or not c.get("law") or not c.get("lang")
    ]
    print(f"sanity: chunks={len(chunks)}, >300 words={len(longish)}, missing fields={len(missing)}")
    by_law = collections.Counter(c["law_id"] for c in chunks)
    for law_id, n in by_law.most_common():
        arts = {c["article"] for c in chunks if c["law_id"] == law_id}
        print(f"  {law_id}: chunks={n}, unique articles/keys={len(arts)}")


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build article-aware corpus.jsonl")
    parser.add_argument("--sources", type=Path, default=Path("data/sources.csv"))
    parser.add_argument("--extracted", type=Path, default=Path("data/extracted"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/processed/corpus.jsonl")
    )
    args = parser.parse_args()
    build_corpus(args.sources, args.extracted, args.out)


if __name__ == "__main__":
    _cli()
