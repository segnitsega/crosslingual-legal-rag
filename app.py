"""Gradio web interface for the FastAPI RAG backend."""

from __future__ import annotations

import os

import gradio as gr
import httpx

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


def ask(query: str, top_k: int, max_new_tokens: int) -> tuple[str, str]:
    if not query or not query.strip():
        return "Please enter a legal question.", ""
    try:
        with httpx.Client(timeout=300.0) as client:
            response = client.post(
                f"{API_URL}/generate",
                json={
                    "query": query.strip(),
                    "top_k": int(top_k),
                    "max_new_tokens": int(max_new_tokens),
                },
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json().get("detail", exc.response.text)
        return f"API error: {detail}", ""
    except Exception as exc:
        return f"Could not reach the RAG API at {API_URL}: {exc}", ""

    citations = []
    for citation in payload["citations"]:
        title = citation["law"] or "Legal source"
        article = citation["article"]
        section = citation["section"]
        location = " · ".join(
            str(value)
            for value in (article, section)
            if value
        )
        source_url = citation["source_url"]
        heading = f"[{citation['rank']}] {title}"
        if location:
            heading += f" — {location}"
        if source_url:
            heading += f" ([source]({source_url}))"
        citations.append(
            f"- {heading} — score {citation['score']:.4f}"
        )
    return payload["answer"], "\n".join(citations)


demo = gr.Interface(
    fn=ask,
    inputs=[
        gr.Textbox(
            label="Legal question",
            placeholder="Amharic or Afaan Oromoo legal question",
            lines=3,
        ),
        gr.Slider(1, 20, value=5, step=1, label="Retrieved passages"),
        gr.Slider(32, 1024, value=256, step=32, label="Maximum generated tokens"),
    ],
    outputs=[
        gr.Markdown(label="Grounded answer"),
        gr.Markdown(label="Sources"),
    ],
    title="Cross-Lingual Legal RAG",
    description="Ask a legal question in Amharic or Afaan Oromoo.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
