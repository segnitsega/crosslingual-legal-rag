import json
import tempfile
import unittest
from pathlib import Path

from src.adapt_mlm import load_corpus, split_corpus


class AdaptMlmTests(unittest.TestCase):
    def test_load_corpus_reads_normalized_amharic_and_oromo_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = Path(temp_dir) / "corpus.jsonl"
            rows = [
                {"text_norm": "የሕግ ጽሑፍ", "lang": "am"},
                {"text_norm": "Seera mootummaa", "lang": "om"},
            ]
            corpus_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            self.assertEqual(
                load_corpus(corpus_path),
                [
                    {"text": "የሕግ ጽሑፍ", "lang": "am"},
                    {"text": "Seera mootummaa", "lang": "om"},
                ],
            )

    def test_split_is_deterministic_disjoint_and_keeps_both_languages(self) -> None:
        records = [
            {"text": f"{lang} text {index}", "lang": lang}
            for lang, count in (("am", 10), ("om", 20))
            for index in range(count)
        ]

        train, validation = split_corpus(records, seed=19)
        train_texts = {row["text"] for row in train}
        validation_texts = {row["text"] for row in validation}

        self.assertFalse(train_texts & validation_texts)
        self.assertEqual(train_texts | validation_texts, {row["text"] for row in records})
        self.assertEqual(
            split_corpus(records, seed=19),
            (train, validation),
        )
        self.assertEqual({row["lang"] for row in validation}, {"am", "om"})

    def test_split_rejects_an_empty_validation_fraction(self) -> None:
        with self.assertRaisesRegex(ValueError, "validation_fraction"):
            split_corpus(
                [{"text": "one", "lang": "am"}, {"text": "two", "lang": "am"}],
                validation_fraction=0,
            )


if __name__ == "__main__":
    unittest.main()
