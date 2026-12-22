# Fine-Tuned Domain Extractor
Messy text (invoice, resume, financial note, email) -> clean JSON -> SQLite / CSV (opens in Excel).

## Run now (no model download)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements-dev.txt
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000/docs, choose POST /extract and send:

    {"text": "Please process invoice #INV-4092 from Acme Cloud Services dated Dec 18, 2026 for a total of $1,250.00.", "save": true}

Then open http://127.0.0.1:8000/export/invoice.csv

This mode uses regex rules (`BACKEND=rules`), not an LLM.

## Fine-tune the LLM (Qwen2.5-0.5B + LoRA)
Use a GPU such as Google Colab; CPU works but is slow.

    pip install -r requirements-ml.txt
    python -m ml.train
    python -m ml.evaluate --backend model --min-accuracy 0.85
    BACKEND=model uvicorn app.main:app        # PowerShell: $env:BACKEND="model" first

Docker with the model: `docker build --build-arg REQS=requirements-ml.txt -t extractor .` then `docker run -e BACKEND=model -p 8000:8000 extractor`

## CI/CD (.github/workflows/ci.yml)
- Every push: tests + accuracy gate.
- Push to main: build and publish the Docker image (rules mode) to GitHub Container Registry.
- Manual "Run workflow": train, evaluate, upload the adapter (slow on free runners; reduce samples if needed).

## Limits
- Training and test data are synthetic and share templates, so scores overstate real-world accuracy. Test on real, anonymised documents.
- Slash dates are read as DD/MM/YYYY.
- The API has no authentication; add it before exposing it publicly.

## Upload PDFs and pictures
Install Tesseract OCR first (Windows: the UB Mannheim installer, then add it to PATH; Ubuntu: `sudo apt install tesseract-ocr`; macOS: `brew install tesseract`).
Run `pip install -r requirements-dev.txt`, `uvicorn app.main:app`, open http://127.0.0.1:8000, choose a file and download the JSON.
English OCR only, first 5 PDF pages.

## v3: formats, handwriting, RAG, MLOps
- Images: JPG, PNG, WEBP, BMP, TIFF, GIF (HEIC from iPhones is not supported; export as JPG). PDFs use the text layer, or OCR for scans.
- Handwriting: Tesseract cannot read it. Set `ANTHROPIC_API_KEY`, tick "Handwritten" (or leave it set and low-confidence scans fall back automatically). Pages are sent to the Anthropic API, which is billed. Override the model with `VISION_MODEL`.
- RAG (`app/rag.py`): long documents keep only the relevant chunks; with `USE_RAG=1` the LLM gets similar labelled examples as few-shot context. Add your own labelled examples to `data/knowledge.jsonl` (`{"doc_type","text","output"}` per line). Compare with `python -m ml.evaluate --backend model --rag`.
- MLOps: MLflow tracking (`mlflow ui`), accuracy gate, Prometheus metrics at `/metrics`, `docker compose up` (API + MLflow), ruff and pytest in CI.

## Free offline handwriting (no API key)
`pip install -r requirements-ml.txt`, then tick "Handwritten". Without `ANTHROPIC_API_KEY` the app uses Microsoft TrOCR (`microsoft/trocr-small-handwritten`), downloaded once (~250 MB) and then run locally on CPU. Use `$env:TROCR_MODEL="microsoft/trocr-base-handwritten"` for better accuracy (slower, ~1.3 GB). Force a backend with `HANDWRITING_BACKEND=trocr` or `claude`. Best on neat handwriting written on separate lines; messy or cursive notes will have errors.
