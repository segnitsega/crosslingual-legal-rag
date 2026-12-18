"""Dense retrieval helpers for the legal vector index."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

INDEX_PATH = Path("data/index/legal_vectors.npz")
DEFAULT_MODEL = "intfloat/multilingual-e5-base"


class TextEncoder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray: ...


def load_index(
    index_path: Path = INDEX_PATH,
) -> tuple[np.ndarray, list[dict], str]:
    import json

    with np.load(index_path, allow_pickle=False) as index:
        required = {"embeddings", "chunks_json", "model_name"}
        missing = required.difference(index.files)
        if missing:
            raise ValueError(
                f"{index_path}: missing index fields: {', '.join(sorted(missing))}"
            )
        embeddings = np.asarray(index["embeddings"], dtype=np.float32)
        chunks = json.loads(str(index["chunks_json"].item()))
        model_name = str(index["model_name"].item())

    if embeddings.ndim != 2:
        raise ValueError(f"{index_path}: embeddings must be a two-dimensional array")
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"{index_path}: chunk count does not match embedding row count"
        )
    if embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
        raise ValueError(f"{index_path}: embeddings contain invalid vectors")
    return embeddings, chunks, model_name


def retrieve(
    query: str,
    *,
    index_path: Path = INDEX_PATH,
    top_k: int = 10,
    encoder: TextEncoder | None = None,
) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")

    embeddings, chunks, model_name = load_index(index_path)
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name)

    raw = encoder.encode(
        [f"query: {query.strip()}"],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vector = np.asarray(raw, dtype=np.float32)
    if query_vector.ndim != 2 or query_vector.shape != (1, embeddings.shape[1]):
        raise ValueError(
            "The embedding model returned a query vector with an invalid shape"
        )
    if not np.isfinite(query_vector).all():
        raise ValueError("The embedding model returned an invalid query vector")

    query_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
    if np.any(query_norm == 0):
        raise ValueError("The embedding model returned a zero-length query vector")
    query_vector /= query_norm
    scores = embeddings @ query_vector[0]
    limit = min(top_k, len(chunks))
    ranked_indices = np.argsort(-scores, kind="stable")[:limit]
    return [
        {
            "rank": rank,
            "score": float(scores[index]),
            "chunk": chunks[index],
        }
        for rank, index in enumerate(ranked_indices, start=1)
    ]
