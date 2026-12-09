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

### 6. Train and evaluate the custom tokenizer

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
- [ ] Step 5 — Embedding model and vector index
- [ ] Step 6 — Retrieval and cross-lingual evaluation
- [ ] Step 7 — LLM generation, API, and demo
