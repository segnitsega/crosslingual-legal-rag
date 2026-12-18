"""FastAPI backend for the cross-lingual legal RAG system."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import HTMLResponse

from src.rag import LegalRAG

app = FastAPI(
    title="Cross-Lingual Legal RAG",
    description="Amharic and Afaan Oromoo legal document retrieval and generation",
    version="1.0.0",
)
rag = LegalRAG()


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    llm_status = (
        "Configured: /generate uses LLM generation."
        if rag.llm_model
        else "Not configured: /generate returns retrieved legal passages."
    )
    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Cross-Lingual Legal RAG</title>
    <style>
      body {{ margin: 0; background: #f3f6fb; color: #172033; font: 16px/1.6 system-ui, sans-serif; }}
      main {{ max-width: 860px; margin: 40px auto; padding: 32px; background: white; border-radius: 16px; box-shadow: 0 8px 32px #17203312; }}
      h1, h2 {{ line-height: 1.2; }}
      h1 {{ color: #173b70; }}
      code, pre {{ background: #f0f3f8; border-radius: 6px; }}
      code {{ padding: 2px 6px; }}
      pre {{ overflow-x: auto; padding: 16px; }}
      a {{ color: #145db5; }}
      .status {{ padding: 12px 16px; border-left: 4px solid #3478c8; background: #edf5ff; }}
      .endpoint {{ margin: 16px 0; padding: 0 16px; border-left: 3px solid #d6e2f2; }}
      @media (max-width: 600px) {{ main {{ margin: 12px; padding: 20px; }} }}
    </style>
  </head>
  <body>
    <main>
      <h1>Cross-Lingual Legal RAG</h1>
      <p>Ask questions about Ethiopian legal documents in Amharic or Afaan Oromoo.
      The system searches its legal-document index and returns relevant passages
      with source citations.</p>

      <h2>How to use it</h2>
      <p>Start the Gradio interface with <code>python app.py</code> in a second
      terminal, then open <a href="http://localhost:7860">localhost:7860</a>.
      You can also send requests directly to the API below.</p>
      <p class="status"><strong>LLM status:</strong> {llm_status}</p>

      <h2>API endpoints</h2>
      <section class="endpoint">
        <h3><code>GET /health</code></h3>
        <p>Check whether the API is running and whether an LLM is configured.</p>
      </section>
      <section class="endpoint">
        <h3><code>POST /retrieve</code></h3>
        <p>Find relevant legal passages. Request JSON:</p>
        <pre><code>{{"query": "Your legal question", "top_k": 5}}</code></pre>
      </section>
      <section class="endpoint">
        <h3><code>POST /generate</code></h3>
        <p>Return an answer with citations. Request JSON:</p>
        <pre><code>{{"query": "Your legal question", "top_k": 5, "max_new_tokens": 256}}</code></pre>
        <p>Without an LLM, this returns retrieved text in extractive mode.</p>
      </section>
      <p><a href="/docs">Interactive API documentation</a> ·
      <a href="/health">Health status</a></p>
    </main>
  </body>
</html>"""


class QuestionRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_configured": rag.llm_model is not None}


@app.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest) -> dict:
    try:
        from src.retrieve import retrieve

        results = retrieve(request.query, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Vector index unavailable: {exc}") from exc
    return {
        "query": request.query,
        "results": results,
    }


@app.post("/generate")
def generate_endpoint(request: QuestionRequest) -> dict:
    try:
        return rag.answer(
            request.query,
            top_k=request.top_k,
            max_new_tokens=request.max_new_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Vector index unavailable: {exc}") from exc
