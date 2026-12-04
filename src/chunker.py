"""Article-aware chunking for Amharic / Afaan Oromoo legal texts."""

from __future__ import annotations

import hashlib
import re

try:
    from .normalize import normalize
except ImportError:
    from normalize import normalize

# Ethiopic digits / tens / hundreds as produced by Amharic OCR
_ETH_ONES = {
    "፩": 1,
    "፪": 2,
    "፫": 3,
    "፬": 4,
    "፭": 5,
    "፮": 6,
    "፯": 7,
    "፰": 8,
    "፱": 9,
}
_ETH_TENS = {
    "፲": 10,
    "፳": 20,
    "፴": 30,
    "፵": 40,
    "፶": 50,
    "፷": 60,
    "፸": 70,
    "፹": 80,
    "፺": 90,
}
_ETH_HUND = "፻"
_ETH_THOU = "፼"


def ethiopic_numeral_to_int(token: str) -> int | None:
    """Convert a simple Ethiopic numeral token (e.g. ፳፪, ፻፲፭) to int."""
    token = token.strip()
    if not token:
        return None
    # Only treat ASCII 0-9 as Western digits (Ethiopic digits also .isdigit()).
    if re.fullmatch(r"[0-9]+", token):
        return int(token)
    total = 0
    i = 0
    n = len(token)
    while i < n:
        ch = token[i]
        if ch == _ETH_THOU:
            total = (total or 1) * 1000
            i += 1
            continue
        if ch == _ETH_HUND:
            total = (total or 1) * 100
            i += 1
            continue
        if ch in _ETH_TENS:
            total += _ETH_TENS[ch]
            i += 1
            if i < n and token[i] in _ETH_ONES:
                total += _ETH_ONES[token[i]]
                i += 1
            continue
        if ch in _ETH_ONES:
            total += _ETH_ONES[ch]
            i += 1
            continue
        return None
    return total or None


# After aggressive normalisation አንቀጽ/አንቀፅ both become አንቀጽ
# Accept Arabic digits or Ethiopic numerals from OCR.
ART_AM = re.compile(
    r"^\s*አንቀጽ\s*([0-9]+|[፩-፼]+)\s*[\.፡:።\-–]?\s*(.*)$"
)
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
            art_tok = m.group(1)
            art_num = ethiopic_numeral_to_int(art_tok)
            art = str(art_num) if art_num is not None else art_tok
            cur = dict(art=art, section=section, lines=[line.strip()])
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
