import csv
import io
import json
import os
import sqlite3
import time
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from . import model, rag, reader, rules

app = FastAPI(title="Fine-Tuned Domain Extractor")
DocType = Literal["invoice", "resume", "financial", "email"]


app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")
RUNS = Counter("extractions_total", "Extraction requests", ["doc_type", "backend", "status"])
MISSING = Counter("missing_fields_total", "Fields returned as null (watch for drift)", ["doc_type", "field"])
LATENCY = Histogram("extraction_seconds", "Extraction time in seconds")


class Request(BaseModel):
    text: str = Field(min_length=5, max_length=8000)
    doc_type: DocType | None = None
    save: bool = False


def db():
    con = sqlite3.connect(os.getenv("DB_PATH", "records.db"))
    con.execute("CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, doc_type TEXT, data TEXT)")
    return con


@app.get("/health")
def health():
    return {"status": "ok", "backend": os.getenv("BACKEND", "rules")}


@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/extract-file")
def extract_file(file: UploadFile = File(...), doc_type: DocType | None = None, handwritten: bool = False):
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "file is larger than 10 MB")
    try:
        text = reader.read(data, handwritten)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(503 if isinstance(e, RuntimeError) else 422, str(e))
    if len(text) < 5:
        raise HTTPException(422, "too little text found in file")
    kind = doc_type or rules.detect_type(text)
    short = rag.top_chunks(text, kind)  # long documents: keep only relevant chunks
    result = extract(Request(text=short, doc_type=kind))
    return {**result, "shortened_by_retrieval": short != text, "source_text": short}


@app.post("/extract")
def extract(req: Request):
    doc_type = req.doc_type or rules.detect_type(req.text)
    name = os.getenv("BACKEND", "rules")
    start = time.time()
    try:
        data = (model if name == "model" else rules).extract(req.text, doc_type)
    except (RuntimeError, ValueError) as e:
        RUNS.labels(doc_type, name, "error").inc()
        raise HTTPException(503 if isinstance(e, RuntimeError) else 422, str(e))
    LATENCY.observe(time.time() - start)
    RUNS.labels(doc_type, name, "ok").inc()
    record_id = None
    if req.save:
        con = db()
        with con:
            record_id = con.execute("INSERT INTO records(doc_type, data) VALUES (?, ?)",
                                    (doc_type, json.dumps(data))).lastrowid
        con.close()
    missing = [k for k, v in data.items() if v is None]
    for f in missing:
        MISSING.labels(doc_type, f).inc()
    return {"doc_type": doc_type, "data": data, "missing": missing, "backend": name, "record_id": record_id}


@app.get("/export/{doc_type}.csv")
def export(doc_type: DocType):
    con = db()
    rows = [json.loads(r[0]) for r in con.execute("SELECT data FROM records WHERE doc_type=?", (doc_type,))]
    con.close()

    def cell(v):
        v = "; ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else str(v))
        return "'" + v if v.startswith(("=", "+", "-", "@")) else v  # block spreadsheet formula injection

    buf = io.StringIO()
    w = csv.DictWriter(buf, rules.FIELDS[doc_type])
    w.writeheader()
    w.writerows({k: cell(r.get(k)) for k in rules.FIELDS[doc_type]} for r in rows)
    return Response(buf.getvalue(), media_type="text/csv")


XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def xlsx_response(rows, doc_type, filename):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = doc_type
    cols = rules.FIELDS[doc_type]
    ws.append(cols)
    for r in rows:
        ws.append(["; ".join(map(str, v)) if isinstance(v, list) else v for v in (r.get(k) for k in cols)])
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if isinstance(c.value, str):
                c.data_type = "s"  # store as text so "=..." is never run as a formula
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = min(50, max(len(str(c.value or "")) for c in col) + 2)
    buf = io.BytesIO()
    wb.save(buf)
    return Response(buf.getvalue(), media_type=XLSX, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


class ExcelRequest(BaseModel):
    doc_type: DocType
    data: dict


@app.post("/to-excel")
def to_excel(req: ExcelRequest):
    return xlsx_response([req.data], req.doc_type, f"{req.doc_type}.xlsx")


@app.get("/export/{doc_type}.xlsx")
def export_xlsx(doc_type: DocType):
    con = db()
    rows = [json.loads(r[0]) for r in con.execute("SELECT data FROM records WHERE doc_type=?", (doc_type,))]
    con.close()
    return xlsx_response(rows, doc_type, f"{doc_type}_records.xlsx")
