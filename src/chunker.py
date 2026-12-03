"""Article-aware chunking for Amharic / Afaan Oromoo legal texts."""

from __future__ import annotations

import hashlib
import re

from src.normalize import normalize

# After aggressive normalisation አንቀጽ/አንቀፅ both become አንቀጽ
ART_AM = re.compile(r"^\s*አንቀጽ\s*(\d+)\s*[\.፡:።\-–]?\s*(.*)$")
ART_OM = re.compile(r"^\s*keewwata\s+(\d+)\s*[\.:\-–]?\s*(.*)$", re.I)
HEAD_AM = re.compile(
    r"^\s*(መጽሐፍ|መጽሀፍ|ክፍል|ምእራፍ|ምዕራፍ|ርዕስ|ንዑስ ክፍል)\s+\S+"
)
HEAD_OM = re.compile(
    r"^\s*(kitaaba|kutaa|boqonnaa|mata duree)\s+\S+", re.I
)


def _split_long(text: str, max_words: int = 180, overlap: int = 30) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    out: list[str] = []
    i = 0
    while i < len(words):
        out.append(" ".join(words[i : i + max_words]))
        if i + max_words >= len(words):
            break
        i += max_words - overlap
    return out


def chunk_law(
    raw_text: str,
    law_id: str,
    law_title: str,
    lang: str,
    source_url: str = "",
    max_words: int = 180,
) -> list[dict]:
    art_re, head_re = (ART_AM, HEAD_AM) if lang == "am" else (ART_OM, HEAD_OM)
    chunks: list[dict] = []
    cur: dict | None = None
    section = ""

    def flush() -> None:
        nonlocal cur
        if cur and cur["lines"]:
            body = " ".join(cur["lines"]).strip()
            for j, part in enumerate(_split_long(body, max_words)):
                cid = f"{law_id}:{cur['art']}" + (f"#{j}" if j else "")
                chunks.append(
                    dict(
                        id=cid,
                        law_id=law_id,
                        law=law_title,
                        lang=lang,
                        article=cur["art"],
                        section=cur["section"],
                        text_raw=part,
                        text_norm=normalize(part, lang),
                        source_url=source_url,
                    )
                )
        cur = None

    for line in raw_text.splitlines():
        probe = normalize(line, lang)
        if m := art_re.match(probe):
            flush()
            cur = dict(art=m.group(1), section=section, lines=[line.strip()])
        elif head_re.match(probe):
            flush()
            section = line.strip()
        elif cur is not None and line.strip():
            cur["lines"].append(line.strip())
    flush()
    return chunks


def chunk_decision(
    raw_text: str,
    law_id: str,
    law_title: str,
    lang: str,
    source_url: str = "",
    max_words: int = 180,
    volume: str = "",
    file_no: str = "",
) -> list[dict]:
    """Paragraph-group chunking for court decisions / journals without articles."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
    chunks: list[dict] = []
    buf: list[str] = []
    buf_words = 0
    part_idx = 0

    def flush_buf() -> None:
        nonlocal buf, buf_words, part_idx
        if not buf:
            return
        body = " ".join(buf).strip()
        for j, part in enumerate(_split_long(body, max_words)):
            cid = f"{law_id}:decision#{part_idx}"
            if j:
                cid = f"{law_id}:decision#{part_idx}.{j}"
            chunks.append(
                dict(
                    id=cid,
                    law_id=law_id,
                    law=law_title,
                    lang=lang,
                    article="decision",
                    section="",
                    volume=volume,
                    file_no=file_no,
                    text_raw=part,
                    text_norm=normalize(part, lang),
                    source_url=source_url,
                )
            )
            part_idx += 1
        buf = []
        buf_words = 0

    for para in paragraphs:
        n = len(para.split())
        if buf and buf_words + n > max_words:
            flush_buf()
        buf.append(para)
        buf_words += n
    flush_buf()
    return chunks


def dedupe(chunks: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for chunk in chunks:
        digest = hashlib.sha1(chunk["text_norm"].encode()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            out.append(chunk)
    return out
