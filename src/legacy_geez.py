"""Convert legacy Power/Visual Geez PDF-extracted bytes to Unicode Ethiopic.

Amharic legal PDFs often embed custom-encoded fonts: pdfplumber yields Latin
gibberish. We apply ICU-style mapping tables from geezorg/DocxConverter
(PowerGeez / VisualGeez) to recover Unicode Fidel text.
"""

from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path

MAP_DIR = Path("resources/legacy_maps")


def _unescape_icu_char(token: str) -> str:
    token = token.strip()
    if token.startswith("\\x") and len(token) >= 4:
        return chr(int(token[2:4], 16))
    if token.startswith("\\u") and len(token) >= 6:
        return chr(int(token[2:6], 16))
    # literal single char / ASCII letter
    return token


def _parse_vars(text: str) -> dict[str, str]:
    """Parse `$name = [ \\x3c ] ;` / `$name = \\x41 ;` into name -> characters."""
    vars_: dict[str, str] = {}
    for m in re.finditer(
        r"\$(\w+)\s*=\s*(.+?)\s*;", text
    ):
        name, rhs = m.group(1), m.group(2).strip()
        chars: list[str] = []
        if rhs.startswith("["):
            inner = rhs.strip("[] ")
            for part in re.findall(r"\\x[0-9A-Fa-f]{2}|\\u[0-9A-Fa-f]{4}|\S", inner):
                if part in {",", " "}:
                    continue
                chars.append(_unescape_icu_char(part))
        else:
            chars.append(_unescape_icu_char(rhs))
        vars_[name] = "".join(chars)
    return vars_


def _parse_rules(text: str, vars_: dict[str, str]) -> list[tuple[str, str]]:
    """Parse `ሀ ← G ;` and `ሁ ← \\x47 $kaib ;` into (legacy_seq, unicode)."""
    rules: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "←" not in line:
            continue
        left, right = line.split("←", 1)
        uni = left.strip()
        rhs = right.split(";")[0].strip()
        # expand $vars on the right into alternatives (cartesian for sets)
        tokens = rhs.split()
        expanded = [""]
        ok = True
        for tok in tokens:
            if tok.startswith("$"):
                name = tok[1:]
                if name not in vars_:
                    ok = False
                    break
                choices = list(vars_[name])
                expanded = [prefix + c for prefix in expanded for c in choices]
            else:
                ch = _unescape_icu_char(tok)
                expanded = [prefix + ch for prefix in expanded]
        if not ok:
            continue
        for leg in expanded:
            if leg:
                rules.append((leg, uni))
    # longest match first
    rules.sort(key=lambda p: len(p[0]), reverse=True)
    return rules


@lru_cache(maxsize=8)
def load_rules(map_name: str = "PowerGeez") -> list[tuple[str, str]]:
    path = MAP_DIR / f"{map_name}.txt"
    text = path.read_text(encoding="utf-8")
    vars_ = _parse_vars(text)
    return _parse_rules(text, vars_)


def convert_legacy(text: str, map_name: str = "PowerGeez") -> str:
    rules = load_rules(map_name)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for leg, uni in rules:
            if text.startswith(leg, i):
                out.append(uni)
                i += len(leg)
                matched = True
                break
        if not matched:
            out.append(text[i])
            i += 1
    return "".join(out)


def best_convert(text: str) -> tuple[str, str, float]:
    """Try available maps; return (converted, map_name, ethiopic_ratio)."""
    try:
        from .normalize import ethiopic_ratio
    except ImportError:
        from normalize import ethiopic_ratio

    best = ("", "", -1.0)
    for name in ("PowerGeez", "VisualGeez", "VisualGeez2000"):
        path = MAP_DIR / f"{name}.txt"
        if not path.exists():
            continue
        converted = convert_legacy(text, name)
        ratio = ethiopic_ratio(converted)
        if ratio > best[2]:
            best = (converted, name, ratio)
    return best


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Convert legacy Geez text to Unicode")
    parser.add_argument("text", nargs="?", help="Legacy-encoded sample text")
    parser.add_argument("--map", default="PowerGeez")
    parser.add_argument("--file", type=Path, help="Read text from a file")
    args = parser.parse_args()
    raw = args.file.read_text(encoding="utf-8") if args.file else (args.text or "")
    if not raw:
        raise SystemExit("Provide text or --file")
    converted, name, ratio = best_convert(raw)
    print(f"best map={name} ethiopic_ratio={ratio:.3f}")
    print(converted[:2000])


if __name__ == "__main__":
    _cli()
