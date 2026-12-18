# Cross-Lingual Legal RAG (Amharic & Afaan Oromoo)

Legal question answering over Ethiopian civil laws and court materials.
Users ask in **Amharic (Fidel)** or **Afaan Oromoo (Qubee)**; the system retrieves
relevant articles, generates a grounded answer in the query language, and cites sources.

## Repository layout

```
data/
  raw/           # original PDFs/HTML (never edit)
  extracted/     # page-level text per document
  processed/     # corpus.jsonl, BPE training text, and HF samples
  index/         # generated dense legal-text vectors and chunk metadata
  gold/          # human-verified evaluation questions
  sources.csv    # download manifest (url, sha256, licence, …)
src/             # collection, cleaning, retrieval, RAG, API, UI
models/          # fine-tuned embedder, LoRA adapters, custom BPE
runs/            # TensorBoard / training logs
reports/         # evaluation tables and figures
```

## Complete pipeline

The project pipeline is run in the following order. The commands below use a
Linux virtual environment named `.venv`; activate it first or call
`.venv/bin/python` directly.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Discover PDF sources

Add Amharic and Afaan Oromoo legal-page URLs to
`scraping/am_urls.txt` and `scraping/om_urls.txt`. Each file contains one
starting webpage URL per line.

The HTML scraper visits each page, finds PDF links, removes duplicate URLs,
and appends newly discovered sources to `data/source_inventory.csv`. It does
not download or extract the PDFs.

```bash
python -m scraping --name am-sites --urls-file scraping/am_urls.txt --lang am
python -m scraping --name om-sites --urls-file scraping/om_urls.txt --lang om
```

Use `--scraper-type browser` for JavaScript-rendered pages. Use
`--follow-internal --max-pages 20` to crawl linked pages, and optionally use
`--allowed-path-regex '/laws/'` to limit the crawl to matching paths.

### 2. Review and collect source PDFs

The collection script reads `data/source_inventory.csv`. A dry run prints the
planned downloads without writing files.

```bash
python -m src.collect_sources --dry-run
python -m src.collect_sources
```

Downloaded PDFs are stored in `data/raw/`. The downloader also writes one
verified manifest row per source in `data/sources.csv`.

### 3. Extract PDF text

This stage reads PDFs listed in `data/sources.csv`, extracts text page by
page, and writes a JSON Lines file per document under `data/extracted/`.

```bash
python -m src.extract
```

For a PDF with poor text extraction, the optional OCR fallback can be enabled:

```bash
python -m src.extract --allow-ocr
```

OCR fallback uses Tesseract and is primarily needed for Amharic or scanned
documents.

### 4. Normalize and build the legal corpus

The corpus builder combines extracted pages, removes repeated headers and
footers, detects law articles or legal sections, deduplicates chunks, and writes
the final article-aware dataset to `data/processed/corpus.jsonl`.

```bash
python -m src.build_corpus
```

The corpus also supplies the text used for `data/processed/bpe_train.txt`.

### 5. Fetch small language benchmark samples

This optional stage downloads small Amharic and Afaan Oromoo samples from
SIB-200 for tokenizer fertility comparisons. These samples are benchmark
reference data, not part of the legal retrieval corpus.

```bash
python -m src.fetch_hf_datasets --limit 100
```

### Tokenization benchmark (optional)

The tokenizer study trains a 16,000-vocabulary legal BPE model and compares its
fertility with XLM-R, word-level, and character-level tokenization.

```bash
python -m src.tokenizer_study --skip-llama --vocab-size 16000 --sample-size 1000
```

`--skip-llama` skips downloading and loading the Llama tokenizer; pretrained
Llama fertility can be evaluated later when that model is available. The
generated artifacts are:

- `models/bpe_legal.json` — trained custom legal BPE model
- `reports/tokenizer_fertility.json` — fertility metrics and examples
- `data/processed/bpe_train.txt` — text used to train and evaluate BPE

### 5. Build multilingual embeddings and the vector index

Build normalized passage vectors for the legal corpus with the multilingual
E5-base retrieval model:

```bash
python -m src.build_index
```

The script embeds each chunk's normalized text together with its law, section,
and article labels, using the E5-required `passage:` prefix. Query embeddings in
Retrieval must use the corresponding `query:` prefix. The default model
is `intfloat/multilingual-e5-base`, initialized from XLM-R and trained for
multilingual retrieval. It covers 100 languages, though performance can be
lower for low-resource languages; the retrieval evaluator supports evaluation
on the project languages once a labeled gold set is available. Use `--model`
only with a compatible E5 model; `--batch-size` can
be lowered to reduce memory use. The model weights are downloaded on the first
run.

The compressed `data/index/legal_vectors.npz` file stores float32 normalized
vectors, the source chunk records in matching order, and the model name. It is
generated locally and ignored by Git. Rebuild it after changing the corpus.

### Step 6. Retrieval and cross-lingual evaluation

The dense retrieval implementation and evaluation tooling are present, but
quantitative evaluation has not yet been run: `data/gold/` currently contains
no human-verified question set.

Add human-verified queries to `data/gold/retrieval_questions.jsonl`, one JSON
object per line. A query can use Amharic or Afaan Oromoo; `relevant_chunk_ids`
must contain one or more IDs from `data/processed/corpus.jsonl`.

```json
{"query":"...", "query_lang":"am", "relevant_chunk_ids":["civil_code:1"]}
```

Evaluate top-k Recall and mean reciprocal rank (MRR) with the E5 query prefix:

```bash
python -m src.evaluate_retrieval
```

The report is written to `reports/retrieval_evaluation.json`. Use `--gold`,
`--index`, `--out`, or `--top-k` to evaluate a different dataset or artifact.

### Step 7. Generation, API, and demo

The FastAPI backend and Gradio web interface are implemented and have been
smoke-tested locally. Without `RAG_LLM_MODEL`, `/generate` returns grounded
extractive passages; a generative LLM has not been configured or evaluated.
Public hosting (including Hugging Face Spaces) has not been set up.

#### Generation evaluation

Add reference answers and generated predictions to
`data/gold/generation_answers.jsonl`, one JSON object per line:

```json
{"id":"example-1","query":"...","query_lang":"om","reference":"...","prediction":"...","perplexity":12.5}
```

The evaluator reports BLEU, ROUGE-L, chrF++, token-level F1, per-language
aggregates, character error rate, and candidate morphological mismatches.
Perplexity is only averaged from values supplied in the input; it is not
computed by this evaluator. Morphological mismatch flags are heuristic and
require human review; they are not a completed expert error analysis.

```bash
python -m src.evaluate_generation
```

The report is written to `reports/generation_evaluation.json`. Human-verified
references and actual model predictions are not present, so no real generation
scores or qualitative error analysis have been produced yet.

#### Run the API and web interface locally

Start the FastAPI backend from the project root:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

The API exposes `GET /health`, `POST /retrieve`, and `POST /generate`.
Visit `http://localhost:8000/` for the project overview and endpoint guide, or
`http://localhost:8000/docs` for interactive API documentation.
The generation endpoint uses extractive grounded answers by default. To enable
a local Hugging Face causal LLM, set `RAG_LLM_MODEL` before starting FastAPI:

```bash
RAG_LLM_MODEL=meta-llama/Meta-Llama-3-8B-Instruct uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Access-controlled or gated model IDs may require Hugging Face credentials.
For an LLM without a configured model name, the system intentionally returns
retrieved legal passages rather than silently inventing an answer.

Start the Gradio interface in another terminal:

```bash
python app.py
```

Open `http://localhost:7860`. Set `RAG_API_URL` when the backend runs on another
host. For Hugging Face Spaces, use the FastAPI server URL as `RAG_API_URL`.

### Optional: Adapt XLM-R with masked language modeling

Continue pretraining the XLM-R masked-language-model checkpoint on the
Amharic and Afaan Oromoo legal corpus. The script makes a deterministic,
language-stratified train/validation split, masks 15% of tokens, evaluates the
held-out loss, and saves the model, tokenizer, and training metrics locally:

```bash
python -m src.adapt_mlm
```

This full-corpus run defaults to one epoch and can take a long time on CPU. For
a shorter run, use `--max-steps 20`; for lower memory use, reduce
`--batch-size` or `--max-length`. The output defaults to
`models/mlm-legal-xlm-roberta/` and is ignored by Git. This adapted XLM-R
checkpoint is a separate MLM experiment; it does not modify the
`intfloat/multilingual-e5-base` embedder or the existing vector index. Using it
for retrieval would require retrieval-specific fine-tuning and rebuilding the
index.

## Latest data summary

After the latest complete run:

| Dataset or artifact | Amount |
|---|---:|
| Source inventory entries | 151 |
| Verified download manifest rows | 150 |
| Downloaded PDF files | 150 |
| Extracted JSONL documents | 150 |
| Final legal corpus chunks | 4,019 |
| Amharic corpus chunks | 1,251 |
| Afaan Oromoo corpus chunks | 2,768 |
| Corpus size | 11.84 MB |
| BPE training records | 4,019 |
| BPE training text size | 5.14 MB |
| Custom BPE vocabulary | 16,000 tokens |
| Amharic benchmark samples | 100 |
| Afaan Oromoo benchmark samples | 100 |
| Multilingual E5 vector index | 4,019 x 768 float32 vectors |

One inventory candidate did not return a valid PDF; the other 150 sources
were downloaded and extracted. Compared with the previous run, the dataset
added 109 PDFs and 1,696 corpus chunks, growing from 41 PDFs and 2,323 chunks
to 150 PDFs and 4,019 chunks (about 73% more chunks). The Amharic and Afaan
Oromoo benchmark sample counts remained at 100 each.

### Tokenizer results

| Language | Custom legal BPE fertility | XLM-R fertility |
|---|---:|---:|
| Amharic | 1.422 | 2.159 |
| Afaan Oromoo | 1.463 | 2.141 |

Fertility is the average number of subword tokens produced per word or
sample unit; lower values indicate more compact tokenization. The custom
legal BPE model therefore produced fewer tokens than XLM-R in both
languages in this evaluation. These values were measured on a 1,000-chunk
sample of the current corpus.

## Commands

Run the complete pipeline from the project root:

```bash
# Create and activate the environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Discover PDF sources
python -m scraping --name am-sites --urls-file scraping/am_urls.txt --lang am
python -m scraping --name om-sites --urls-file scraping/om_urls.txt --lang om

# Optional browser-based discovery for JavaScript-rendered pages
# python -m scraping --name am-sites --urls-file scraping/am_urls.txt --lang am --scraper-type browser
# python -m scraping --name om-sites --urls-file scraping/om_urls.txt --lang om --scraper-type browser

# Review and download every source
python -m src.collect_sources --dry-run
python -m src.collect_sources

# Extract text from PDFs
python -m src.extract

# Use OCR only when text extraction quality is poor
# python -m src.extract --allow-ocr

# Build the article-aware legal corpus
python -m src.build_corpus

# Download small Amharic and Afaan Oromoo benchmark samples
python -m src.fetch_hf_datasets --limit 100

# Train and evaluate the 16,000-vocabulary custom BPE tokenizer
python -m src.tokenizer_study --skip-llama --vocab-size 16000 --sample-size 1000

# Encode the legal corpus and save its vector index
python -m src.build_index

# Evaluate cross-lingual dense retrieval
python -m src.evaluate_retrieval

# Evaluate generated answers when gold answers and predictions are available
python -m src.evaluate_generation

# Start the FastAPI backend
uvicorn src.api:app --host 0.0.0.0 --port 8000

# In a second terminal, start the Gradio web interface
python app.py
```

Useful filtered collection commands:

```bash
# Download only a language
python -m src.collect_sources --lang am
python -m src.collect_sources --lang om

# Download only high-priority sources
python -m src.collect_sources --priority 1

# Download or extract selected documents
python -m src.collect_sources --doc-id civil_code_am
python -m src.extract --doc-id civil_code_am
```

## Status

- [x] Step 1 — Source discovery and PDF collection
- [x] Step 2 — PDF text extraction
- [x] Step 3 — Chunking and corpus construction
- [x] Step 4 — Custom BPE training and fertility comparison
- [x] Step 5 — Embedding model and vector index
- [ ] Optional — XLM-R masked-language-model adaptation
- [x] Step 6 — Retrieval engine and evaluation tooling implemented; gold questions and measured retrieval metrics pending
- [x] Step 7 — Local API and Gradio demo implemented; configured LLM and public hosting pending
