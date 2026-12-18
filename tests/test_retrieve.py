import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluate_retrieval import evaluate_retrieval
from src.retrieve import retrieve


class FakeEncoder:
    def __init__(self) -> None:
        self.sentences: list[str] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        self.sentences = sentences
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


class RetrievalTests(unittest.TestCase):
    def test_retrieve_uses_e5_query_prefix_and_ranks_cosine_scores(self) -> None:
        chunks = [
            {"id": "chunk-a", "lang": "am", "text_norm": "A"},
            {"id": "chunk-b", "lang": "om", "text_norm": "B"},
        ]
        encoder = FakeEncoder()
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "index.npz"
            np.savez(
                index_path,
                embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                chunks_json=np.asarray(json.dumps(chunks, ensure_ascii=False)),
                model_name=np.asarray("test-model"),
            )

            results = retrieve(
                "  legal question  ",
                index_path=index_path,
                top_k=2,
                encoder=encoder,
            )

        self.assertEqual(encoder.sentences, ["query: legal question"])
        self.assertEqual(results[0]["chunk"]["id"], "chunk-a")
        self.assertEqual(results[1]["chunk"]["id"], "chunk-b")
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_evaluation_reports_recall_and_mrr(self) -> None:
        chunks = [
            {"id": "chunk-a", "lang": "am", "text_norm": "A"},
            {"id": "chunk-b", "lang": "om", "text_norm": "B"},
        ]
        encoder = FakeEncoder()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            index_path = temp / "index.npz"
            gold_path = temp / "gold.jsonl"
            np.savez(
                index_path,
                embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                chunks_json=np.asarray(json.dumps(chunks, ensure_ascii=False)),
                model_name=np.asarray("test-model"),
            )
            gold_path.write_text(
                json.dumps(
                    {
                        "query": "guddina",
                        "query_lang": "om",
                        "relevant_chunk_ids": ["chunk-a"],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            report = evaluate_retrieval(
                gold_path,
                index_path,
                encoder=encoder,
                top_k=2,
            )

        self.assertEqual(report["question_count"], 1)
        self.assertEqual(report["metrics"]["MRR"], 1.0)
        self.assertEqual(report["metrics"]["Recall@1"], 1.0)
        self.assertEqual(report["by_language"]["om"]["MRR"], 1.0)


if __name__ == "__main__":
    unittest.main()
