"""Pull small Hugging Face Amharic/Oromo splits for tokenizer sanity checks.

These are *not* indexed into the legal corpus — they support Step 5 fertility
stats and zero-shot embedder sanity checks (implementation guide Step 1).

Prefer public (ungated) datasets by default. FLORES is gated on the Hub and
requires `huggingface-cli login` if you want it later.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT_DIR = Path("data/processed/hf_samples")


def _save_sample(name: str, records: list[dict], limit: int) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in records[:limit]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def fetch_sib200(limit: int = 100) -> list[Path]:
    """Davlan/sib200 — topic-classified sentences covering Amharic & Oromo."""
    from datasets import load_dataset

    written: list[Path] = []
    for config, out_name, lang in [
        ("amh_Ethi", "sib200_am", "am"),
        # West Central Oromo (Afaan Oromoo) uses ISO 639-3 code `gaz` in SIB-200.
        ("gaz_Latn", "sib200_om", "om"),
    ]:
        try:
            ds = load_dataset("Davlan/sib200", config, split="test")
        except Exception as exc:
            print(f"skip sib200/{config}: {exc}")
            continue
        records = [
            {
                "text": row["text"],
                "category": row.get("category"),
                "lang": lang,
                "source": f"Davlan/sib200:{config}",
            }
            for row in ds
        ]
        path = _save_sample(out_name, records, limit)
        print(f"wrote {path} ({min(limit, len(records))} rows)")
        written.append(path)
    return written


def fetch_flores(limit: int = 100) -> list[Path]:
    """facebook/flores — gated; only works after HF login."""
    from datasets import load_dataset

    written: list[Path] = []
    for config, out_name in [("amh_Ethi", "flores_am"), ("orm_Latn", "flores_om")]:
        try:
            ds = load_dataset("facebook/flores", config, split="devtest")
        except Exception as exc:
            print(f"skip facebook/flores/{config}: {exc}")
            continue
        cols = ds.column_names
        text_key = "sentence" if "sentence" in cols else cols[-1]
        records = [
            {"text": row[text_key], "source": f"facebook/flores:{config}"}
            for row in ds
        ]
        path = _save_sample(out_name, records, limit)
        print(f"wrote {path} ({min(limit, len(records))} rows)")
        written.append(path)
    return written


def fetch_opus_sample(limit: int = 100) -> list[Path]:
    """Optional parallel sample (Helsinki-NLP/opus-100) if Am-En / Om-En exist."""
    from datasets import load_dataset

    written: list[Path] = []
    for config, out_name in [("en-am", "opus100_en_am"), ("en-om", "opus100_en_om")]:
        try:
            ds = load_dataset("Helsinki-NLP/opus100", config, split="test")
        except Exception as exc:
            print(f"skip opus100/{config}: {exc}")
            continue
        records = []
        for row in ds:
            tr = row.get("translation") or {}
            records.append({"translation": tr, "source": f"opus100:{config}"})
        path = _save_sample(out_name, records, limit)
        print(f"wrote {path} ({min(limit, len(records))} rows)")
        written.append(path)
    return written


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Download small HF Am/Om samples (not for the legal index)"
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--with-flores",
        action="store_true",
        help="Also try gated facebook/flores (needs HF login)",
    )
    parser.add_argument(
        "--with-opus",
        action="store_true",
        help="Also try Helsinki-NLP/opus-100 parallel samples",
    )
    args = parser.parse_args()

    paths = fetch_sib200(args.limit)
    if args.with_flores:
        paths += fetch_flores(args.limit)
    if args.with_opus:
        paths += fetch_opus_sample(args.limit)
    print(f"done: {len(paths)} sample file(s) under {OUT_DIR}")


if __name__ == "__main__":
    _cli()
