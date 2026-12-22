# Fine-Tuned Domain Extractor

**Turn PDFs, scans, photos and handwritten notes into clean, structured data (JSON, Excel, CSV, SQL).**

An end-to-end document-intelligence project that combines a fine-tuned language model (LoRA), OCR and handwriting recognition, retrieval (RAG) and a full MLOps / CI/CD workflow. It acts like a strict data-entry robot: it does not chat, it returns only the fields you asked for, in a fixed format that software can store immediately.

> **Example**
> Input: *"Hi team, please process invoice #INV-4092 from Acme Cloud Services dated Dec 18, 2026 for a total of $1,250.00."*
> ```json
> {"vendor": "Acme Cloud Services", "invoice_number": "INV-4092", "date": "2026-12-18", "total_amount": "$1,250.00"}
> ```

## Contents
1. [The problem it solves](#1-the-problem-it-solves)
2. [Features](#2-features)
3. [How it works](#3-how-it-works)
4. [Supported documents and output fields](#4-supported-documents-and-output-fields)
5. [Tech stack](#5-tech-stack)
6. [Installation](#6-installation)
7. [Using the web application](#7-using-the-web-application)
8. [REST API](#8-rest-api)
9. [Fine-tuning the LLM](#9-fine-tuning-the-llm)
10. [Retrieval (RAG)](#10-retrieval-rag)
11. [Handwriting and OCR](#11-handwriting-and-ocr)
12. [Output verification](#12-output-verification)
13. [MLOps](#13-mlops)
14. [CI/CD](#14-cicd)
15. [Docker](#15-docker)
16. [Configuration reference](#16-configuration-reference)
17. [Testing](#17-testing)
18. [Project structure](#18-project-structure)
19. [Limitations and security](#19-limitations-and-security)
20. [Troubleshooting](#20-troubleshooting)
21. [Roadmap](#21-roadmap)
22. [Author and license](#22-author-and-license)

---

## 1. The problem it solves
Business information is locked inside invoices, résumés, financial reports, emails, scans and handwritten notes. Typing it into spreadsheets or databases is slow, costly and error-prone. This project reads the document and returns only the needed fields, in a predictable schema, ready for Excel, SQL or any application.

## 2. Features
- **Many input types:** PDF (digital or scanned), JPG, PNG, WEBP, BMP, TIFF, GIF; several files per upload.
- **Four document types** with automatic detection or manual selection.
- **Two extraction modes:** a LoRA fine-tuned LLM (Qwen2.5-0.5B by default) or a lightweight rule-based mode that needs no model download.
- **Handwriting:** free offline reader (Microsoft TrOCR) or optional Claude vision through an API key.
- **Retrieval (RAG):** keeps the relevant chunks of long documents and can supply similar labelled examples to the LLM.
- **Verification:** values that do not appear in the source are removed; missing fields are returned as `null`.
- **Export:** Excel (one sheet per document type), JSON, CSV, SQLite.
- **Web app:** landing page with a Start button, then an upload page with a results table and downloads.
- **API:** FastAPI with interactive documentation.
- **MLOps and CI/CD:** MLflow tracking, accuracy quality gate, Prometheus metrics, Docker, Docker Compose, GitHub Actions.

## 3. How it works
```mermaid
flowchart LR
  A[Upload: PDF or image] --> B{Reader}
  B -->|text layer| C[Text]
  B -->|scan or photo| D[Tesseract OCR] --> C
  B -->|handwriting| E[TrOCR offline or Claude vision] --> C
  C --> F[Retrieval: relevant chunks, similar examples]
  F --> G[Extractor: fine-tuned LLM or rules]
  G --> H[Grounding check]
  H --> I[JSON, Excel, CSV, SQLite]
```
1. **Read** (`app/reader.py`): PDFs use their text layer when it has content; otherwise pages are rendered at 300 DPI and read with Tesseract. Only the first 5 pages are processed. Images are rotated using EXIF data, upscaled if narrow and contrast-adjusted. If OCR confidence is below 55 and an API key exists, the page falls back to Claude vision.
2. **Retrieve** (`app/rag.py`): documents longer than about 7,000 characters are split into 800-character chunks, and only chunks relevant to the document type's fields are kept (the first chunk is always kept).
3. **Extract** (`app/rules.py` or `app/model.py`): the document type is detected (or chosen), then fields are filled by regex rules or the fine-tuned LLM.
4. **Verify**: for the LLM, every value must appear in the source text or it becomes `null`.
5. **Export**: results are shown in a table and can be saved as Excel, JSON, CSV or SQLite.

## 4. Supported documents and output fields
| Type | Fields |
|---|---|
| `invoice` | `vendor`, `invoice_number`, `date`, `total_amount` |
| `resume` | `name`, `email`, `phone`, `skills` (list) |
| `financial` | `company`, `period`, `revenue`, `net_profit` |
| `email` | `sender`, `subject`, `date` |

Dates are normalised to `YYYY-MM-DD`. Slash dates are read as `DD/MM/YYYY`. Add new types by extending `FIELDS` in `app/rules.py`, the data generator in `ml/data.py` and the extraction rules.

## 5. Tech stack
Python 3.11+, FastAPI, Uvicorn, Pydantic, Hugging Face Transformers, PEFT (LoRA), PyTorch, scikit-learn (TF-IDF retrieval), Tesseract / pytesseract, pypdfium2, Pillow, TrOCR, Anthropic SDK (optional), MLflow, Prometheus client, SheetJS (Excel export), Docker, GitHub Actions, pytest, ruff.

## 6. Installation
### Prerequisites
- Python 3.11 or newer (add it to PATH on Windows).
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and on PATH. Linux: `sudo apt install tesseract-ocr`. macOS: `brew install tesseract`.

### Rule-based mode (no model download)
```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest -q
uvicorn app.main:app --reload
```
Open <http://127.0.0.1:8000>.

### LLM and offline handwriting
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU build; skip on GPU machines
pip install -r requirements-ml.txt
```

## 7. Using the web application
1. Open <http://127.0.0.1:8000> and read the overview, then select **Start**.
2. On the upload page, drop one or more files or select them.
3. Optionally choose a document type, and tick **Handwritten note** for handwriting.
4. Select **Extract data**. Each file appears as a table; missing fields are marked "not found".
5. Choose **Download Excel (.xlsx)** (one sheet per document type, one row per file) or **Download JSON**.
6. Expand "Text read from the file" to check what was recognised.

## 8. REST API
Interactive documentation: <http://127.0.0.1:8000/docs>

| Method | Path | Purpose |
|---|---|---|
| POST | `/extract-file` | Upload a PDF or image. Query: `doc_type`, `handwritten` |
| POST | `/extract` | Extract from plain text. Body: `text`, `doc_type`, `save` |
| GET | `/export/{doc_type}.csv` | Export saved records |
| GET | `/metrics` | Prometheus metrics |
| GET | `/health` | Health check |

```bash
curl -X POST "http://127.0.0.1:8000/extract-file" -F "file=@invoice.pdf"
curl -X POST http://127.0.0.1:8000/extract -H "Content-Type: application/json" \
  -d '{"text": "Please process invoice #INV-4092 from Acme Cloud Services dated Dec 18, 2026 for a total of $1,250.00.", "save": true}'
```
Response: `doc_type`, `data`, `missing` (null fields), `backend`, `record_id`, and for files also `source_text` and `shortened_by_retrieval`. Limits: 10 MB per file, 8,000 characters per text. Errors return clear messages (422 unreadable file, 413 too large, 503 missing dependency or key).

## 9. Fine-tuning the LLM
- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (change with `BASE_MODEL`).
- **Method:** LoRA through PEFT: rank 8, alpha 16, dropout 0.05, applied to the `q/k/v/o` projections. Only the response (JSON) tokens are trained; prompt tokens are masked.
- **Data:** `ml/data.py` generates labelled synthetic examples for all four types with varied templates, date formats and currencies. Add real, anonymised data for better results.
- **Hyper-parameters:** learning rate 3e-4, batch size 4, default 800 samples and 3 epochs.

```bash
python -m ml.train --samples 800 --epochs 3      # saves artifacts/adapter
python -m ml.evaluate --backend model --min-accuracy 0.85
BACKEND=model uvicorn app.main:app                # PowerShell: $env:BACKEND="model"
```
A GPU (for example free Google Colab) is recommended; CPU training works but is slow. Start with `--samples 200 --epochs 1` to check the pipeline.

## 10. Retrieval (RAG)
`app/rag.py` uses TF-IDF vectors (no model download):
- **Long documents:** only the relevant chunks are sent to the extractor.
- **Few-shot retrieval:** with `USE_RAG=1`, the most similar labelled examples are added to the LLM prompt.
- **Knowledge base:** add your own examples to `data/knowledge.jsonl`, one JSON object per line: `{"doc_type": "...", "text": "...", "output": {...}}`.
- Compare with and without: `python -m ml.evaluate --backend model --rag`. The adapter is trained without retrieved examples, so measure before enabling it.

## 11. Handwriting and OCR
| Input | Reader | Cost | Notes |
|---|---|---|---|
| Digital PDF | Text layer | free | fast and exact |
| Scan or printed photo | Tesseract OCR | free, offline | English |
| Handwriting (default) | TrOCR small | free, offline | ~250 MB one-time download; page is split into lines; best on neat writing |
| Handwriting (optional) | Claude vision | billed per use | needs `ANTHROPIC_API_KEY`; sends pages to the API |

Select with `HANDWRITING_BACKEND=trocr` or `claude`. Without it, Claude is used only when a key exists. For better TrOCR accuracy use `TROCR_MODEL=microsoft/trocr-base-handwritten` (slower, ~1.3 GB). iPhone HEIC photos are not supported; export them as JPG.

## 12. Output verification
The LLM can invent values. `app/model.py` compares every returned value with the source text (dates are compared after normalisation, list items individually) and replaces anything not found with `null`. The result lists missing fields so a reviewer knows where to look. This reduces hallucinations but does not guarantee correctness, so review important results.

## 13. MLOps
- **Experiment tracking:** `ml/track.py` logs parameters, loss, accuracy and the adapter to MLflow (`mlflow ui`). Without MLflow installed it prints metrics instead.
- **Quality gate:** `ml.evaluate` exits with an error when field accuracy is below `--min-accuracy`, which blocks a bad model in CI.
- **Monitoring:** `/metrics` exposes `extractions_total` (by type, backend, status), `missing_fields_total` (by type and field, useful to detect drift) and `extraction_seconds`.
- **Reproducibility:** pinned dependency ranges, seeded data generation, containers.

## 14. CI/CD
`.github/workflows/ci.yml`:
- **test** (every push and pull request): ruff lint, pytest, accuracy gate (rules mode, minimum 0.9).
- **docker** (push to `main`): builds the image and publishes it to GitHub Container Registry.
- **train** (manual "Run workflow"): trains a small adapter, runs the model quality gate (minimum 0.85) and uploads the adapter as an artifact. This is slow on free runners.

## 15. Docker
```bash
docker build -t domain-extractor .                                          # rules mode
docker build --build-arg REQS=requirements-ml.txt -t domain-extractor-llm .  # with the LLM
docker run -p 8000:8000 -e BACKEND=rules domain-extractor
docker compose up                                                            # API on 8000, MLflow on 5000
```

## 16. Configuration reference
| Variable | Default | Purpose |
|---|---|---|
| `BACKEND` | `rules` | `rules` or `model` |
| `BASE_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | base LLM |
| `ADAPTER_DIR` | `artifacts/adapter` | trained LoRA adapter |
| `USE_RAG` | off | `1` adds retrieved examples to the prompt |
| `RAG_EXAMPLES` | `400` | synthetic examples indexed |
| `KNOWLEDGE_BASE` | `data/knowledge.jsonl` | your own labelled examples |
| `HANDWRITING_BACKEND` | auto | `trocr` or `claude` |
| `TROCR_MODEL` | `microsoft/trocr-small-handwritten` | offline handwriting model |
| `ANTHROPIC_API_KEY` | none | enables Claude vision |
| `VISION_MODEL` | `claude-sonnet-5-5` | Claude model for handwriting |
| `DB_PATH` | `records.db` | SQLite file |
| `MLFLOW_TRACKING_URI` | `file:./mlruns` | MLflow location |

## 17. Testing
```bash
ruff check .
pytest -q
python -m ml.evaluate --backend rules --min-accuracy 0.9
```
The suite covers the API, PDF and image formats (PNG, JPG, WEBP, BMP, TIFF, PDF), handwriting dispatch and line splitting (with mocked recognisers), retrieval, hallucination removal, metrics and error cases. Image tests are skipped automatically if Tesseract is missing.

## 18. Project structure
```
app/
  main.py        FastAPI routes, metrics, SQLite, CSV export
  reader.py      PDF / OCR / handwriting readers
  rules.py       document schemas and rule-based extractor
  model.py       LLM backend and output verification
  rag.py         TF-IDF retrieval
  static/        web interface and bundled Excel library
ml/
  data.py        synthetic data generator
  train.py       LoRA fine-tuning
  evaluate.py    accuracy gate
  track.py       MLflow tracking
tests/           pytest suite
.github/workflows/ci.yml
Dockerfile  docker-compose.yml  requirements*.txt  ruff.toml  LICENSE
```

## 19. Limitations and security
- **Synthetic data:** training and test data are generated from templates, so reported accuracy is optimistic. Evaluate on real, anonymised documents before relying on results.
- Rule-based mode suits common layouts; unusual layouts need the fine-tuned model.
- OCR and handwriting can misread text, especially photos and messy writing. Review important results.
- OCR is English only; only the first 5 PDF pages are read.
- **No authentication** is included. Add it (and HTTPS) before exposing the API publicly.
- Uploaded files are processed in memory; extracted records are stored only when `save` is requested.
- With Claude vision enabled, page images are sent to the Anthropic API. Keep API keys out of the repository.
- Do not upload sensitive personal documents to services you do not control.

## 20. Troubleshooting
| Problem | Fix |
|---|---|
| `503 Tesseract OCR is not installed` | install Tesseract, add its folder to PATH, restart the terminal |
| `503 Handwriting needs ANTHROPIC_API_KEY` | set the key, or use `HANDWRITING_BACKEND=trocr` |
| `503 Offline handwriting needs ...` | `pip install -r requirements-ml.txt` |
| `No adapter at artifacts/adapter` | run `python -m ml.train` or use `BACKEND=rules` |
| `422 no readable text` | use a clearer or higher-resolution file |
| Port in use | add `--port 8001` |
| Many "not found" fields | choose the document type manually, or train and use the LLM |

## 21. Roadmap
- Train and publish the adapter with real, anonymised data and report measured accuracy.
- Authentication and role-based access.
- More document types and languages (including multilingual OCR).
- A local vision-language model for handwriting.
- A review screen to correct values and feed them back as training data.
- Deployment to a cloud host with model versioning.

## 22. Author and license
Muhammed Shaheer A K · M.Sc. Artificial Intelligence

