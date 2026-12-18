import unittest

from fastapi.testclient import TestClient

from src.api import app
from src.rag import extractive_answer, format_citations


class RagTests(unittest.TestCase):
    def test_home_page_explains_usage_and_lists_endpoints(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Cross-Lingual Legal RAG", response.text)
        self.assertIn("POST /retrieve", response.text)
        self.assertIn("POST /generate", response.text)
        self.assertIn("Interactive API documentation", response.text)

    def test_extractive_answer_uses_retrieved_text(self) -> None:
        results = [
            {
                "rank": 1,
                "score": 0.9,
                "chunk": {"id": "law:1", "text_norm": "Legal text"},
            }
        ]
        self.assertEqual(extractive_answer("question", results), "Legal text")

    def test_extractive_answer_handles_empty_retrieval(self) -> None:
        self.assertIn("could not find", extractive_answer("question", []))

    def test_citations_are_structured_and_keep_source_url(self) -> None:
        citations = format_citations(
            [
                {
                    "rank": 1,
                    "score": 0.75,
                    "chunk": {
                        "id": "law:2",
                        "law": "Civil Code",
                        "article": "2",
                        "section": "Part One",
                        "source_url": "https://example.com/law.pdf",
                    },
                }
            ]
        )
        self.assertEqual(citations[0]["chunk_id"], "law:2")
        self.assertEqual(citations[0]["source_url"], "https://example.com/law.pdf")


if __name__ == "__main__":
    unittest.main()
