# Cross-Lingual Legal RAG (Amharic & Afaan Oromoo)

Legal question answering over Ethiopian civil laws and court materials.
Users ask in **Amharic (Fidel)** or **Afaan Oromoo (Qubee)**; the system retrieves
relevant articles, generates a grounded answer in the query language, and cites sources.

## Repository layout

```
data/
  raw/           # original PDFs/HTML (never edit)
  extracted/     # page-level text per document
  processed/     # corpus.jsonl, training pairs
  gold/          # human-verified evaluation questions
  sources.csv    # download manifest (url, sha256, licence, …)
src/             # collection, cleaning, retrieval, RAG, API, UI
models/          # fine-tuned embedder, LoRA adapters, custom BPE
runs/            # TensorBoard / training logs
reports/         # evaluation tables and figures
```

## Quick start (Step 1 — data collection)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Dry-run, then download every row in data/source_inventory.csv
python -m src.collect_sources --dry-run
python -m src.collect_sources

# Optional: small HF Am/Om samples for tokenizer stats (not legal index)
python -m src.fetch_hf_datasets --limit 100
```

Collected files land in `data/raw/` with one row per file in `data/sources.csv`.

## Status

- [x] Step 1 — Data collection (scrapers, manifest, raw corpus)
- [ ] Step 2+ — Extraction, normalization, retrieval, generation, demo

done.
