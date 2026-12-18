"""Quantitative and qualitative evaluation for grounded generated answers."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

GOLD_PATH = Path("data/gold/generation_answers.jsonl")
REPORT_PATH = Path("reports/generation_evaluation.json")


def load_answers(path: Path = GOLD_PATH) -> list[dict]:
    if not path.exists():
        raise ValueError(
            f"Gold generation file not found: {path}. "
            "Add reference answers and generated predictions before evaluation."
        )
    rows = []
    with path.open(encoding="utf-8") as answer_file:
        for line_number, line in enumerate(answer_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            reference = row.get("reference", row.get("answer"))
            prediction = row.get("prediction", row.get("generated"))
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(
                    f"{path}:{line_number}: missing non-empty 'reference' or 'answer'"
                )
            if not isinstance(prediction, str) or not prediction.strip():
                raise ValueError(
                    f"{path}:{line_number}: missing non-empty 'prediction' or 'generated'"
                )
            rows.append(dict(row, reference=reference.strip(), prediction=prediction.strip()))
    if not rows:
        raise ValueError(f"No gold generated answers found in {path}")
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.lower(), flags=re.UNICODE)


def token_f1(reference: str, prediction: str) -> float:
    reference_tokens = Counter(tokenize(reference))
    prediction_tokens = Counter(tokenize(prediction))
    overlap = sum(
        min(count, prediction_tokens[token])
        for token, count in reference_tokens.items()
    )
    if overlap == 0:
        return 0.0
    reference_count = sum(reference_tokens.values())
    prediction_count = sum(prediction_tokens.values())
    precision = overlap / prediction_count
    recall = overlap / reference_count
    return 2 * precision * recall / (precision + recall)


def _ngram_counts(tokens: list[str], size: int) -> Counter:
    return Counter(tuple(tokens[index:index + size]) for index in range(len(tokens) - size + 1))


def bleu(reference: str, prediction: str) -> float:
    reference_tokens = tokenize(reference)
    prediction_tokens = tokenize(prediction)
    if not prediction_tokens:
        return 0.0
    precisions = []
    for size in range(1, 5):
        predicted_counts = _ngram_counts(prediction_tokens, size)
        reference_counts = _ngram_counts(reference_tokens, size)
        overlap = sum(
            min(count, reference_counts[ngram])
            for ngram, count in predicted_counts.items()
        )
        total = sum(predicted_counts.values())
        precisions.append(overlap / total if total else 0.0)
    if any(value == 0 for value in precisions):
        return 0.0
    geometric_mean = math.exp(sum(math.log(value) for value in precisions) / 4)
    brevity = 1.0
    if len(prediction_tokens) < len(reference_tokens):
        brevity = math.exp(1 - len(reference_tokens) / len(prediction_tokens))
    return max(0.0, brevity * geometric_mean)


def _lcs_length(reference: list[str], prediction: list[str]) -> int:
    previous = [0] * (len(prediction) + 1)
    for reference_token in reference:
        current = [0]
        for column, prediction_token in enumerate(prediction, start=1):
            if reference_token == prediction_token:
                current.append(previous[column - 1] + 1)
            else:
                current.append(max(previous[column], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(reference: str, prediction: str) -> float:
    reference_tokens = tokenize(reference)
    prediction_tokens = tokenize(prediction)
    if not reference_tokens or not prediction_tokens:
        return 0.0
    lcs = _lcs_length(reference_tokens, prediction_tokens)
    precision = lcs / len(prediction_tokens)
    recall = lcs / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def chrf_plus_plus(reference: str, prediction: str) -> float:
    if not reference or not prediction:
        return 0.0
    try:
        from sacrebleu import CHRF

        return float(CHRF(word_order=2).sentence_score(prediction, [reference]).score / 100)
    except ImportError:
        def counts(text: str, size: int) -> Counter:
            text = " " + text.strip().lower() + " "
            grams = [
                text[index:index + size]
                for index in range(len(text) - size + 1)
            ]
            return Counter(grams)

        matches = 0
        possible = 0
        for size in range(1, 7):
            reference_counts = counts(reference, size)
            prediction_counts = counts(prediction, size)
            matches += sum(
                min(count, reference_counts[gram])
                for gram, count in prediction_counts.items()
            )
            possible += sum(prediction_counts.values())
        return matches / possible if possible else 0.0


def _longest_common_prefix(reference: str, prediction: str) -> int:
    length = 0
    for reference_char, prediction_char in zip(reference, prediction):
        if reference_char != prediction_char:
            break
        length += 1
    return length


def _character_error_rate(reference: str, prediction: str) -> float:
    if not reference:
        return 1.0 if prediction else 0.0
    previous = list(range(len(prediction) + 1))
    for row, reference_char in enumerate(reference, start=1):
        current = [row]
        for column, prediction_char in enumerate(prediction, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (reference_char != prediction_char),
                )
            )
        previous = current
    return previous[-1] / len(reference)


def _detect_morphology(row: dict, reference: str, prediction: str) -> list[str]:
    issues = []
    reference_tokens = set(tokenize(reference))
    prediction_tokens = set(tokenize(prediction))
    missing = reference_tokens - prediction_tokens
    extra = prediction_tokens - reference_tokens
    if missing:
        issues.append("missing_reference_content")
    if extra:
        issues.append("unsupported_or_extra_content")
    if len(reference) and abs(len(reference) - len(prediction)) / len(reference) > 0.35:
        issues.append("large_length_mismatch")
    if re.search(r"[\u1200-\u137f]", reference):
        if missing or extra:
            issues.append("amharic_morphological_mismatch")
    if re.search(r"[A-Za-z]", reference) and row.get("query_lang") == "om":
        if missing or extra:
            issues.append("oromo_morphological_mismatch")
    if missing or extra:
        issues.append("possible_affix_or_inflection_error")
    return sorted(set(issues))


def evaluate_generation_answers(
    gold_path: Path = GOLD_PATH,
    ks: Iterable[float] = (),
) -> dict:
    del ks
    rows = load_answers(gold_path)
    bleu_scores = []
    rouge_scores = []
    chrf_scores = []
    f1_scores = []
    perplexities = []
    per_answer = []
    by_language: dict[str, list[dict]] = {}

    for row in rows:
        reference = row["reference"]
        prediction = row["prediction"]
        language = str(row.get("answer_lang", row.get("query_lang", "unknown")))
        bleu_score = bleu(reference, prediction)
        rouge_score = rouge_l(reference, prediction)
        chrf_score = chrf_plus_plus(reference, prediction)
        f1_score = token_f1(reference, prediction)
        perplexity = row.get("perplexity")
        if perplexity is not None:
            perplexity = float(perplexity)
            if not math.isfinite(perplexity) or perplexity <= 0:
                raise ValueError("perplexity values must be finite and greater than zero")
            perplexities.append(perplexity)

        scores = {
            "BLEU": bleu_score,
            "ROUGE-L": rouge_score,
            "chrF++": chrf_score,
            "F1": f1_score,
        }
        bleu_scores.append(bleu_score)
        rouge_scores.append(rouge_score)
        chrf_scores.append(chrf_score)
        f1_scores.append(f1_score)
        by_language.setdefault(language, []).append(scores)
        per_answer.append(
            {
                "id": row.get("id"),
                "query": row.get("query"),
                "query_lang": language,
                "reference": reference,
                "prediction": prediction,
                "scores": scores,
                "character_error_rate": _character_error_rate(reference, prediction),
                "morphological_error_types": _detect_morphology(row, reference, prediction),
                "perplexity": perplexity,
            }
        )

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    language_summary = {
        language: {
            metric: mean([row[metric] for row in rows])
            for metric in ("BLEU", "ROUGE-L", "chrF++", "F1")
        }
        for language, rows in by_language.items()
    }
    report = {
        "gold_path": str(gold_path),
        "answer_count": len(rows),
        "metrics": {
            "BLEU": mean(bleu_scores),
            "ROUGE-L": mean(rouge_scores),
            "chrF++": mean(chrf_scores),
            "F1": mean(f1_scores),
        },
        "by_language": language_summary,
        "perplexity": {
            "available": bool(perplexities),
            "mean": mean(perplexities),
        },
        "qualitative_error_analysis": [
            row for row in per_answer
            if row["morphological_error_types"]
        ],
        "answers": per_answer,
    }
    return report


def write_evaluation_report(
    report_path: Path = REPORT_PATH,
    gold_path: Path = GOLD_PATH,
) -> dict:
    report = evaluate_generation_answers(gold_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"evaluated {report['answer_count']} generated answers; "
        f"chrF++={report['metrics']['chrF++']:.4f}; "
        f"wrote {report_path}"
    )
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate grounded answers with text-generation metrics"
    )
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    write_evaluation_report(args.out, args.gold)


if __name__ == "__main__":
    _cli()
