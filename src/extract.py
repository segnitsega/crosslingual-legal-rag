"""PDF text extraction with Ethiopic-ratio quality check and optional OCR fallback."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

try:
    from .normalize import ethiopic_ratio
except ImportError:
    from normalize import ethiopic_ratio

EXTRACTED_DIR = Path("data/extracted")


def extract_pdf_text(path: str | Path) -> list[tuple[int, str]]:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required for PDF extraction") from exc

    pages: list[tuple[int, str]] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            pages.append((i, page.extract_text() or ""))
    return pages


def _configure_local_tesseract() -> None:
    """Prefer project-local tesseract + tessdata when system packages are missing."""
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    tess_bin = root / ".tools" / "tesseract" / "bin" / "tesseract"
    tess_lib = root / ".tools" / "tesseract" / "lib"
    tessdata = root / ".tools" / "tessdata"
    if tess_bin.exists():
        os.environ["PATH"] = f"{tess_bin.parent}:{os.environ.get('PATH', '')}"
        if tess_lib.exists():
            os.environ["LD_LIBRARY_PATH"] = (
                f"{tess_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            )
    if tessdata.exists():
        os.environ["TESSDATA_PREFIX"] = str(tessdata)
    try:
        import pytesseract

        if tess_bin.exists():
            pytesseract.pytesseract.tesseract_cmd = str(tess_bin)
    except Exception:
        pass


def ocr_pdf(
    path: str | Path,
    lang: str = "amh",
    dpi: int = 200,
    first_page: int | None = None,
    last_page: int | None = None,
) -> list[tuple[int, str]]:
    """OCR fallback for scanned / legacy-font PDFs (requires poppler + tesseract)."""
    from pdf2image import convert_from_path
    import pytesseract

    _configure_local_tesseract()
    kwargs = {"dpi": dpi}
    if first_page is not None:
        kwargs["first_page"] = first_page
    if last_page is not None:
        kwargs["last_page"] = last_page
    images = convert_from_path(str(path), **kwargs)
    start = first_page or 1
    out: list[tuple[int, str]] = []
    for offset, img in enumerate(images):
        page_no = start + offset
        print(f"  OCR page {page_no}…", flush=True)
        out.append((page_no, pytesseract.image_to_string(img, lang=lang)))
    return out


def extract(
    path: str | Path,
    expected_lang: str,
    *,
    allow_ocr: bool = True,
    ethiopic_min: float = 0.6,
    min_chars: int = 500,
) -> list[tuple[int, str]]:
    pages = extract_pdf_text(path)
    text = "\n".join(t for _, t in pages)
    name = os.path.basename(str(path))

    if expected_lang == "am":
        ratio = ethiopic_ratio(text)
        print(f"{name}: ethiopic ratio={ratio:.2f}, chars={len(text)}, pages={len(pages)}")
        if allow_ocr and (ratio < ethiopic_min or len(text) < min_chars):
            print("  -> falling back to OCR (amh)")
            pages = ocr_pdf(path, "amh")
    else:
        print(f"{name}: chars={len(text)}, pages={len(pages)}")
        if allow_ocr and len(text) < min_chars:
            print("  -> falling back to OCR (eng traineddata works for Latin Qubee)")
            pages = ocr_pdf(path, "eng")
    return pages


def strip_repeated_lines(
    pages: list[tuple[int, str]], min_frac: float = 0.3
) -> list[tuple[int, str]]:
    """Drop header/footer lines that repeat across many pages."""
    if not pages:
        return pages
    lines_per_page = [
        {line.strip() for line in text.splitlines() if line.strip()}
        for _, text in pages
    ]
    counts = Counter(line for page_lines in lines_per_page for line in page_lines)
    threshold = max(3, int(min_frac * len(pages)))
    bad = {
        line
        for line, count in counts.items()
        if count >= threshold and len(line) < 120
    }
    cleaned: list[tuple[int, str]] = []
    for page_no, text in pages:
        kept = [
            line
            for line in text.splitlines()
            if line.strip() not in bad
        ]
        cleaned.append((page_no, "\n".join(kept)))
    return cleaned


def extract_all(
    sources_csv: str | Path = "data/sources.csv",
    out_dir: str | Path = EXTRACTED_DIR,
    *,
    allow_ocr: bool = False,
    doc_ids: list[str] | None = None,
) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with open(sources_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        if doc_ids and row["doc_id"] not in doc_ids:
            continue
        local = row["local_path"]
        if not local.lower().endswith(".pdf"):
            continue
        if not Path(local).exists():
            print(f"missing file: {local}")
            continue

        pages = extract(local, row["lang"], allow_ocr=allow_ocr)
        dest = out_path / f"{row['doc_id']}.jsonl"
        with dest.open("w", encoding="utf-8") as out:
            for page_no, text in pages:
                out.write(
                    json.dumps({"page": page_no, "text": text}, ensure_ascii=False)
                    + "\n"
                )
        written.append(dest)
        print(f"  wrote {dest} ({len(pages)} pages)")
    return written


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Extract UTF-8 page text from legal PDFs listed in sources.csv"
    )
    parser.add_argument("--sources", default="data/sources.csv")
    parser.add_argument("--out-dir", default=str(EXTRACTED_DIR))
    parser.add_argument(
        "--allow-ocr",
        action="store_true",
        help="Fall back to Tesseract OCR when Ethiopic ratio / length is low",
    )
    parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        help="Limit to one or more doc_id values (repeatable)",
    )
    args = parser.parse_args()
    extract_all(
        args.sources,
        args.out_dir,
        allow_ocr=args.allow_ocr,
        doc_ids=args.doc_ids,
    )


if __name__ == "__main__":
    _cli()
