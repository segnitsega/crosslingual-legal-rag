"""Embed the legal corpus and save a compact vector index."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Protocol

import numpy as np

CORPUS_PATH = Path("data/processed/corpus.jsonl")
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


def load_chunks(path: Path = CORPUS_PATH) -> list[dict]:
    chunks = []
    with path.open(encoding="utf-8") as corpus_file:
        for line_number, line in enumerate(corpus_file, start=1):
            if not line.strip():
                continue
            chunk = json.loads(line)
            if not isinstance(chunk, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            for field in ("id", "lang", "text_norm"):
                if not isinstance(chunk.get(field), str) or not chunk[field].strip():
                    raise ValueError(
                        f"{path}:{line_number}: missing non-empty {field!r}"
                    )
            chunks.append(chunk)
    if not chunks:
        raise ValueError(f"No legal chunks found in {path}")
    return chunks


def _passage_text(chunk: dict) -> str:
    parts = [f"Law: {chunk['law']}"] if chunk.get("law") else []
    if chunk.get("section"):
        parts.append(f"Section: {chunk['section']}")
    if chunk.get("article"):
        parts.append(f"Article: {chunk['article']}")
    parts.append(chunk["text_norm"])
    return "passage: " + "\n".join(parts)


def _write_index(
    index_path: Path,
    embeddings: np.ndarray,
    chunks: list[dict],
    model_name: str,
) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": np.asarray(1, dtype=np.int64),
        "model_name": np.asarray(model_name),
        "embeddings": embeddings,
        "chunks_json": np.asarray(json.dumps(chunks, ensure_ascii=False)),
    }
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=index_path.parent, prefix=f".{index_path.name}.", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        with temporary_path.open("wb") as output_file:
            np.savez_compressed(output_file, **payload)
        os.replace(temporary_path, index_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def build_index(
    corpus_path: Path = CORPUS_PATH,
    index_path: Path = INDEX_PATH,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    *,
    encoder: TextEncoder | None = None,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    chunks = load_chunks(corpus_path)
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name)

    raw_embeddings = encoder.encode(
        [_passage_text(chunk) for chunk in chunks],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(raw_embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError(
            "The embedding model must return one vector per corpus chunk"
        )
    if embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
        raise ValueError("The embedding model returned invalid vectors")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("The embedding model returned a zero-length vector")
    embeddings /= norms

    _write_index(index_path, embeddings, chunks, model_name)
    print(
        f"wrote {len(chunks)} normalized {embeddings.shape[1]}-dimensional "
        f"vectors to {index_path} (model={model_name})"
    )
    return len(chunks)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build the legal corpus vector index")
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--out", type=Path, default=INDEX_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    build_index(args.corpus, args.out, args.model, args.batch_size)


if __name__ == "__main__":
    _cli()
