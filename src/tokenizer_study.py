"""Tokenization study: XLM-R vs Llama-3 vs custom legal BPE (fertility + examples)."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

CORPUS = Path("data/processed/corpus.jsonl")
BPE_TRAIN = Path("data/processed/bpe_train.txt")
BPE_OUT = Path("models/bpe_legal.json")
REPORT_OUT = Path("reports/tokenizer_fertility.json")


def load_chunks(path: Path = CORPUS) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_bpe_train(chunks: list[dict], out: Path = BPE_TRAIN) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk["text_norm"].replace("\n", " ") + "\n")
    return out


def train_bpe(
    files: list[str],
    vocab_size: int = 16000,
    out: str | Path = BPE_OUT,
):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers, Regex

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>", continuing_subword_prefix="##"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(r"[።፣፤፥፦፧፨፡.,;:!?()\[\]\"“”]"),
                behavior="isolated",
            ),
            pre_tokenizers.WhitespaceSplit(),
        ]
    )
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<unk>", "<pad>", "<s>", "</s>"],
        continuing_subword_prefix="##",
    )
    tok.train(files, trainer)
    tok.save(str(out))
    return tok


def fertility(fn, texts: list[str]) -> float:
    words = sum(len(t.split()) for t in texts)
    if words == 0:
        return 0.0
    toks = sum(len(fn(t)) for t in texts)
    return toks / words


def pick_example_words(chunks: list[dict], n_am: int = 3, n_om: int = 3) -> list[str]:
    """Prefer long morphological words from the actual corpus."""
    am_words: Counter[str] = Counter()
    om_words: Counter[str] = Counter()
    for chunk in chunks:
        for w in chunk["text_norm"].split():
            w = w.strip("።፣፤፥፦፧፨.,;:!?()[]\"“”")
            if len(w) < 6 or len(w) > 40:
                continue
            # Skip glued OCR/PDF artifacts with no vowels / spaces removed badly.
            if chunk["lang"] == "am" and re.fullmatch(r"[\u1200-\u137F]+", w):
                am_words[w] += 1
            elif chunk["lang"] == "om" and re.fullmatch(r"[A-Za-z']+", w):
                # Prefer real Qubee morphology (hudhaa / long vowels), skip glued English.
                if "'" in w or re.search(r"(aa|ee|ii|oo|uu)", w.lower()):
                    om_words[w] += 1
    am = sorted(am_words, key=lambda w: (len(w), am_words[w]), reverse=True)[:n_am]
    om = sorted(om_words, key=lambda w: (len(w), om_words[w]), reverse=True)[:n_om]
    return am + om


def run_study(
    *,
    skip_llama: bool = False,
    vocab_size: int = 16000,
    sample_size: int = 1000,
) -> dict:
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    chunks = load_chunks()
    if not chunks:
        raise SystemExit("corpus.jsonl is empty — run build_corpus first")

    write_bpe_train(chunks)
    print(f"training BPE on {BPE_TRAIN} (vocab={vocab_size})…")
    bpe = train_bpe([str(BPE_TRAIN)], vocab_size=vocab_size, out=BPE_OUT)
    # reload to confirm save
    bpe = Tokenizer.from_file(str(BPE_OUT))

    random.seed(0)
    sample = random.sample(chunks, min(sample_size, len(chunks)))

    xlmr = AutoTokenizer.from_pretrained("xlm-roberta-base")
    tokenizers = {
        "XLM-R (SentencePiece, 250k)": xlmr.tokenize,
        "Custom legal BPE (16k)": lambda t: bpe.encode(t).tokens,
    }

    llama = None
    if not skip_llama:
        try:
            llama = AutoTokenizer.from_pretrained(
                "meta-llama/Meta-Llama-3-8B-Instruct"
            )
        except Exception:
            try:
                llama = AutoTokenizer.from_pretrained(
                    "unsloth/llama-3-8b-Instruct-bnb-4bit"
                )
            except Exception as exc:
                print(f"Llama-3 tokenizer unavailable ({exc}); skipping")
        if llama is not None:
            tokenizers["Llama-3 (byte-level BPE, 128k)"] = llama.tokenize

    # Also report word-level / char-level baselines for the assignment comparison.
    tokenizers["Word-level"] = lambda t: t.split()
    tokenizers["Character-level"] = list

    fertility_table: dict[str, dict[str, float]] = {}
    for lang in ["am", "om"]:
        texts = [c["text_norm"] for c in sample if c["lang"] == lang]
        if not texts:
            continue
        fertility_table[lang] = {}
        for name, fn in tokenizers.items():
            val = fertility(fn, texts)
            fertility_table[lang][name] = round(val, 3)
            print(f"{lang} | {name:34s} fertility = {val:.2f}")

    words = pick_example_words(chunks)
    examples: dict[str, dict[str, list]] = {}
    print("\nExample tokenizations:")
    for w in words:
        examples[w] = {}
        print(f"\n{w}")
        for name, fn in tokenizers.items():
            toks = fn(w)
            examples[w][name] = toks
            print(f"  {name:34s} {toks}")

    report = {
        "fertility": fertility_table,
        "examples": examples,
        "bpe_path": str(BPE_OUT),
        "n_chunks": len(chunks),
        "n_sample": len(sample),
        "decisions": {
            "embedder": "Keep pretrained XLM-R SentencePiece (weights tied to vocab).",
            "llm": "Keep pretrained Llama-3 tokenizer; Ethiopic fertility is expected to be high.",
            "bm25": "Use custom legal BPE so morphologically related forms share subwords.",
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {REPORT_OUT}")
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Train legal BPE and compare fertility")
    parser.add_argument("--skip-llama", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--sample-size", type=int, default=1000)
    args = parser.parse_args()
    run_study(
        skip_llama=args.skip_llama,
        vocab_size=args.vocab_size,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    _cli()
