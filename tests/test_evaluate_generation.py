import json
import tempfile
import unittest
from pathlib import Path

from src.evaluate_generation import (
    chrf_plus_plus,
    evaluate_generation_answers,
    load_answers,
    rouge_l,
    token_f1,
)


class GenerationEvaluationTests(unittest.TestCase):
    def test_load_answers_rejects_missing_gold_file_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            gold_path = Path(temp_dir) / "missing.jsonl"
            with self.assertRaisesRegex(ValueError, "Gold generation file not found"):
                load_answers(gold_path)

    def test_load_answers_accepts_reference_and_answer_field_names(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            gold_path = Path(temp_dir) / "answers.jsonl"
            gold_path.write_text(
                json.dumps(
                    {
                        "query": "Mirga seeraa",
                        "answer": "Mirga seeraa qaba.",
                        "generated": "Mirga seeraa qaba.",
                        "query_lang": "om",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            rows = load_answers(gold_path)
        self.assertEqual(rows[0]["reference"], "Mirga seeraa qaba.")
        self.assertEqual(rows[0]["prediction"], "Mirga seeraa qaba.")

    def test_token_f1_and_rouge_reward_matching_content(self) -> None:
        reference = "Seera hojii bu'uuraa"
        prediction = "Seera hojii bu'uuraa"
        self.assertEqual(token_f1(reference, prediction), 1.0)
        self.assertEqual(rouge_l(reference, prediction), 1.0)
        self.assertGreater(chrf_plus_plus(reference, prediction), 0.9)

    def test_report_contains_language_metrics_and_morphological_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            gold_path = Path(temp_dir) / "answers.jsonl"
            gold_path.write_text(
                json.dumps(
                    {
                        "id": "om-1",
                        "query": "Seera maalii?",
                        "query_lang": "om",
                        "reference": "Mirga seeraa qabu.",
                        "prediction": "Mirga seeraa qaba.",
                        "perplexity": 12.5,
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            report = evaluate_generation_answers(gold_path)

        self.assertEqual(report["answer_count"], 1)
        self.assertIn("om", report["by_language"])
        self.assertTrue(report["perplexity"]["available"])
        self.assertEqual(report["perplexity"]["mean"], 12.5)
        self.assertTrue(report["qualitative_error_analysis"])


if __name__ == "__main__":
    unittest.main()
