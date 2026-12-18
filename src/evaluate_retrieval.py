"""Evaluate E5 dense retrieval against human-verified gold questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from src.retrieve import INDEX_PATH, TextEncoder, retrieve

GOLD_PATH = Path("data/gold/retrieval_questions.jsonl")
REPORT_PATH = Path("reports/retrieval_evaluation.json")
DEFAULT_KS = (1, 3, 5, 10)


def load_gold_questions(path: Path = GOLD_PATH) -> list[dict]:
    questions = []
    with path.open(encoding="utf-8") as gold_file:
        for line_number, line in enumerate(gold_file, start=1):
            if not line.strip():
                continue
            try:
                question = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(question, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            query = question.get("query", question.get("question"))
            if not isinstance(query, str) or not query.strip():
                raise ValueError(
                    f"{path}:{line_number}: missing non-empty 'query' or 'question'"
                )
            relevant = _relevant_ids(question)
            if not relevant:
                raise ValueError(
                    f"{path}:{line_number}: missing relevant chunk identifiers"
                )
            normalized = dict(question)
            normalized["_query"] = query.strip()
            normalized["_relevant_ids"] = relevant
            questions.append(normalized)
    if not questions:
        raise ValueError(f"No gold retrieval questions found in {path}")
    return questions


def _relevant_ids(question: dict) -> set[str]:
    for key in (
        "relevant_chunk_ids",
        "expected_chunk_ids",
        "relevant_ids",
        "relevant_chunk_id",
        "chunk_ids",
        "gold_chunk_ids",
        "answer_chunk_ids",
    ):
        value = question.get(key)
        if isinstance(value, str):
            return {value} if value.strip() else set()
        if isinstance(value, list):
            return {
                str(item).strip()
                for item in value
                if item is not None and str(item).strip()
            }
    return set()


def _chunk_matches(chunk: dict, relevant_ids: set[str]) -> bool:
    for key in ("id", "chunk_id", "doc_id", "law_id"):
        value = chunk.get(key)
        if value is not None and str(value) in relevant_ids:
            return True
    return False


def _reciprocal_rank(results: Iterable[dict], relevant_ids: set[str]) -> float:
    for rank, result in enumerate(results, start=1):
        if _chunk_matches(result["chunk"], relevant_ids):
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    gold_path: Path = GOLD_PATH,
    index_path: Path = INDEX_PATH,
    *,
    encoder: TextEncoder | None = None,
    top_k: int = 10,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict:
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive cutoffs")
    ks = tuple(sorted(set(ks)))
    if top_k < max(ks):
        top_k = max(ks)

    questions = load_gold_questions(gold_path)
    metrics = {f"Recall@{k}": [] for k in ks}
    reciprocal_ranks: list[float] = []
    per_question = []
    by_language: dict[str, list[dict]] = {}

    for question in questions:
        relevant_ids = question["_relevant_ids"]
        results = retrieve(
            question["_query"],
            index_path=index_path,
            top_k=top_k,
            encoder=encoder,
        )
        matched_ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if _chunk_matches(result["chunk"], relevant_ids)
        ]
        reciprocal_ranks.append(
            1.0 / matched_ranks[0] if matched_ranks else 0.0
        )
        for k in ks:
            hits = sum(
                _chunk_matches(result["chunk"], relevant_ids)
                for result in results[:k]
            )
            metrics[f"Recall@{k}"].append(hits / len(relevant_ids))

        language = question.get("query_lang", question.get("lang", "unknown"))
        language = str(language)
        by_language.setdefault(language, []).append(
            {
                "reciprocal_rank": reciprocal_ranks[-1],
                **{
                    name: values[-1]
                    for name, values in metrics.items()
                },
            }
        )
        per_question.append(
            {
                "query": question["_query"],
                "query_lang": language,
                "relevant_ids": sorted(relevant_ids),
                "reciprocal_rank": reciprocal_ranks[-1],
                "retrieved": [
                    {
                        "rank": result["rank"],
                        "score": result["score"],
                        "chunk_id": result["chunk"].get("id"),
                        "law": result["chunk"].get("law"),
                        "article": result["chunk"].get("article"),
                    }
                    for result in results
                ],
            }
        )

    summary = {
        name: sum(values) / len(values)
        for name, values in metrics.items()
    }
    summary["MRR"] = sum(reciprocal_ranks) / len(reciprocal_ranks)

    language_summary = {}
    for language, rows in by_language.items():
        language_summary[language] = {
            name: sum(row[name] for row in rows) / len(rows)
            for name in ["reciprocal_rank", *metrics.keys()]
        }
        language_summary[language]["MRR"] = language_summary[language].pop(
            "reciprocal_rank"
        )

    return {
        "gold_path": str(gold_path),
        "index_path": str(index_path),
        "question_count": len(questions),
        "metrics": summary,
        "by_language": language_summary,
        "questions": per_question,
    }


def write_evaluation_report(
    report_path: Path = REPORT_PATH,
    gold_path: Path = GOLD_PATH,
    index_path: Path = INDEX_PATH,
    *,
    encoder: TextEncoder | None = None,
    top_k: int = 10,
) -> dict:
    report = evaluate_retrieval(
        gold_path,
        index_path,
        encoder=encoder,
        top_k=top_k,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"evaluated {report['question_count']} questions; "
        f"MRR={report['metrics']['MRR']:.4f}; "
        f"wrote {report_path}"
    )
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-lingual legal retrieval"
    )
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    write_evaluation_report(
        args.out,
        args.gold,
        args.index,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    _cli()
