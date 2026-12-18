import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.build_index import build_index, load_chunks


class FakeEncoder:
    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.options: dict[str, object] = {}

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
        self.options = {
            "batch_size": batch_size,
            "convert_to_numpy": convert_to_numpy,
            "normalize_embeddings": normalize_embeddings,
            "show_progress_bar": show_progress_bar,
        }
        return np.asarray([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)


class BuildIndexTests(unittest.TestCase):
    def test_build_index_persists_normalized_vectors_and_matching_chunks(self) -> None:
        chunks = [
            {
                "id": "law:1",
                "law": "Civil Code",
                "lang": "am",
                "article": "1",
                "section": "Part One",
                "text_norm": "የሕግ ጽሑፍ",
            },
            {
                "id": "law:2",
                "law": "Civil Code",
                "lang": "om",
                "article": "2",
                "text_norm": "Seera mootummaa",
            },
        ]
        encoder = FakeEncoder()

        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = Path(temp_dir) / "corpus.jsonl"
            index_path = Path(temp_dir) / "vectors.npz"
            corpus_path.write_text(
                "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks),
                encoding="utf-8",
            )

            count = build_index(
                corpus_path,
                index_path,
                "test-model",
                batch_size=7,
                encoder=encoder,
            )

            self.assertEqual(count, 2)
            self.assertIn("passage: Law: Civil Code", encoder.sentences[0])
            self.assertIn("Article: 1", encoder.sentences[0])
            self.assertEqual(encoder.options["batch_size"], 7)
            self.assertTrue(encoder.options["normalize_embeddings"])
            with np.load(index_path, allow_pickle=False) as index:
                vectors = index["embeddings"]
                saved_chunks = json.loads(str(index["chunks_json"].item()))
                self.assertEqual(str(index["model_name"].item()), "test-model")
                self.assertEqual(saved_chunks, chunks)
                np.testing.assert_allclose(
                    np.linalg.norm(vectors, axis=1), np.ones(2), atol=1e-6
                )

    def test_load_chunks_rejects_missing_embedding_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = Path(temp_dir) / "corpus.jsonl"
            corpus_path.write_text('{"id":"law:1","lang":"am"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "text_norm"):
                load_chunks(corpus_path)


if __name__ == "__main__":
    unittest.main()
