"""Text normalisation for Amharic (Fidel) and Afaan Oromoo (Qubee)."""

from __future__ import annotations

import argparse
import re
import unicodedata

def _am_table(aggressive: bool) -> dict[int, int]:
    m: dict[int, int] = {}
    for i in range(7):  # 7 vowel orders
        m[0x1210 + i] = 0x1200 + i  # ሐ-family -> ሀ-family
        m[0x1280 + i] = 0x1200 + i  # ኀ-family -> ሀ-family
        m[0x1220 + i] = 0x1230 + i  # ሠ-family -> ሰ-family
        m[0x12D0 + i] = 0x12A0 + i  # ዐ-family -> አ-family
        m[0x1340 + i] = 0x1338 + i  # ፀ-family -> ጸ-family
    if aggressive:  # 4th-order variants (index-only!)
        for c in "ሃኃሓ":
            m[ord(c)] = ord("ሀ")
        for c in "ኣዓ":
            m[ord(c)] = ord("አ")
    return str.maketrans({chr(k): chr(v) for k, v in m.items()})


_AM_SAFE = _am_table(False)
_AM_AGG = _am_table(True)

ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
URL = re.compile(r"https?://\S+|www\.\S+")
EMAIL = re.compile(r"\S+@\S+\.\S+")
MULTI_WS = re.compile(r"[ \t\u00a0\u1361]+")  # \u1361 = Ethiopic wordspace ፡
APOS = re.compile(r"[\u2018\u2019\u02bc\u02bb`\u00b4\u2032]")

EN_STOP = {
    "the",
    "and",
    "of",
    "is",
    "what",
    "how",
    "are",
    "for",
    "to",
    "in",
    "a",
    "that",
    "which",
    "can",
    "does",
}


def ethiopic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(0x1200 <= ord(c) <= 0x139F for c in letters) / len(letters)


def detect_lang(text: str) -> str:
    """Script-based: Ethiopic -> 'am'; Latin -> 'om', unless it looks like English -> 'en'."""
    if ethiopic_ratio(text) > 0.4:
        return "am"
    words = re.findall(r"[a-z']+", text.lower())
    if words and sum(w in EN_STOP for w in words) / len(words) > 0.25:
        return "en"
    return "om"


def basic_clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = ZERO_WIDTH.sub("", text)
    text = URL.sub(" ", text)
    text = EMAIL.sub(" ", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)  # keeps \n and \t
    text = MULTI_WS.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_am(text: str, aggressive: bool = True) -> str:
    return basic_clean(text).translate(_AM_AGG if aggressive else _AM_SAFE)


def normalize_om(text: str) -> str:
    text = APOS.sub("'", basic_clean(text))
    return text.lower()  # keep doubled vowels and digraphs on purpose


def normalize(
    text: str, lang: str | None = None, aggressive: bool = True
) -> str:
    lang = lang or detect_lang(text)
    if lang == "am":
        return normalize_am(text, aggressive)
    return normalize_om(text)


def _demo() -> None:
    samples = [
        "ሐምሌ ፡ ሥልጣን ፡ ዓመት",
        "ኀይል ሠራተኛ ዐቃቤ አንቀፅ",
        "Waan ’ba'e’ kana http://x.com HIKKA",
    ]
    for raw in samples:
        print("RAW  :", raw)
        print("CLEAN:", normalize(raw))
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize Amharic/Oromo text")
    parser.add_argument("text", nargs="?", help="Text to normalize")
    parser.add_argument("--lang", choices=["am", "om", "en"])
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo or not args.text:
        _demo()
    else:
        print(normalize(args.text, lang=args.lang))
