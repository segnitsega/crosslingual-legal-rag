"""Grounded retrieval and optional local LLM generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from src.retrieve import INDEX_PATH, retrieve


class RetrievalResult(Protocol):
    def retrieve(self, query: str, top_k: int) -> list[dict]: ...


def extractive_answer(query: str, results: list[dict], max_chars: int = 900) -> str:
    del query
    if not results:
        return "I could not find a relevant passage in the legal corpus."

    passages = []
    used = 0
    for result in results:
        chunk = result["chunk"]
        text = str(chunk.get("text_norm", "")).strip()
        if not text:
            continue
        remaining = max_chars - used
        if remaining <= 0:
            break
        passage = text if len(text) <= remaining else text[:remaining].rstrip()
        passages.append(passage)
        used += len(passage)
        if used >= max_chars:
            break
    if not passages:
        return "I could not find readable text in the retrieved passages."
    return "\n\n".join(passages)


def format_citations(results: list[dict]) -> list[dict]:
    citations = []
    for result in results:
        chunk = result["chunk"]
        citations.append(
            {
                "rank": result["rank"],
                "score": result["score"],
                "chunk_id": chunk.get("id"),
                "law": chunk.get("law"),
                "section": chunk.get("section"),
                "article": chunk.get("article"),
                "source_url": chunk.get("source_url"),
            }
        )
    return citations


class LocalLLMGenerator:
    def __init__(self, model_name: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            self.model = self.model.cuda()

    def generate(self, query: str, passages: list[dict], max_new_tokens: int) -> str:
        import torch

        context = "\n\n".join(
            f"[Source {result['rank']}]\n{str(result['chunk'].get('text_norm', '')).strip()}"
            for result in passages
        )
        prompt = (
            "Answer the user's legal question only from the provided sources. "
            "Respond in the user's language, preserve uncertainty, and cite sources "
            "using [Source N].\n\n"
            f"Question: {query}\n\nSources:\n{context}\n\nAnswer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.to("cuda")
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class LegalRAG:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        llm_model: str | None = None,
    ) -> None:
        self.index_path = index_path
        self.llm_model = llm_model or os.getenv("RAG_LLM_MODEL")
        self.generator: LocalLLMGenerator | None = None

    def answer(
        self,
        query: str,
        top_k: int = 5,
        max_new_tokens: int = 256,
    ) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k < 1 or top_k > 50:
            raise ValueError("top_k must be between 1 and 50")
        if max_new_tokens < 1 or max_new_tokens > 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048")

        results = retrieve(query, index_path=self.index_path, top_k=top_k)
        if self.llm_model:
            if self.generator is None:
                self.generator = LocalLLMGenerator(self.llm_model)
            answer = self.generator.generate(query, results, max_new_tokens)
            mode = "llm"
        else:
            answer = extractive_answer(query, results)
            mode = "extractive"

        return {
            "query": query.strip(),
            "answer": answer,
            "mode": mode,
            "citations": format_citations(results),
        }
