import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import parse

client = TestClient(app)
INVOICE = "Hi team, please process invoice #INV-4092 from Acme Cloud Services dated Dec 18, 2026 for a total of $1,250.00."


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("BACKEND", "rules")


def test_invoice_save_and_export():
    r = client.post("/extract", json={"text": INVOICE, "save": True}).json()
    assert r["data"] == {"vendor": "Acme Cloud Services", "invoice_number": "INV-4092",
                         "date": "2026-12-18", "total_amount": "$1,250.00"}
    assert "Acme Cloud Services" in client.get("/export/invoice.csv").text


def test_missing_is_null():
    r = client.post("/extract", json={"text": "Invoice attached, thanks."}).json()
    assert all(v is None for v in r["data"].values())


def test_hallucinations_removed():
    out = parse('{"vendor": "Fake Corp", "invoice_number": "INV-4092", "date": "2026-12-18"}', INVOICE, "invoice")
    assert out["vendor"] is None and out["date"] == "2026-12-18"


def test_rejects_empty():
    assert client.post("/extract", json={"text": ""}).status_code == 422


@pytest.mark.parametrize("fmt", ["PNG", "PDF"])
def test_file_upload(fmt):
    import io
    import shutil

    from PIL import Image, ImageDraw, ImageFont

    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    img = Image.new("RGB", (1400, 400), "white")
    text = "INVOICE\nVendor: Acme Cloud Services\nInvoice No: INV-4092\nDate: 2026-12-18\nTotal: $1,250.00"
    ImageDraw.Draw(img).multiline_text((40, 40), text, "black", ImageFont.load_default(size=40), spacing=20)
    buf = io.BytesIO()
    img.save(buf, fmt)
    r = client.post("/extract-file", files={"file": ("a." + fmt.lower(), buf.getvalue())})
    assert r.json()["data"]["invoice_number"] == "INV-4092"
    assert r.json()["data"]["total_amount"] == "$1,250.00"


def test_bad_file():
    assert client.post("/extract-file", files={"file": ("x.png", b"junk")}).status_code == 422


def _photo(fmt, text="INVOICE\nVendor: Acme Cloud Services\nInvoice No: INV-4092\nDate: 2026-12-18\nTotal: $1,250.00"):
    import io

    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1400, 400), "white")
    ImageDraw.Draw(img).multiline_text((40, 40), text, "black", ImageFont.load_default(size=40), spacing=20)
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP", "BMP", "TIFF"])
def test_other_image_formats(fmt):
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    r = client.post("/extract-file", files={"file": ("a." + fmt.lower(), _photo(fmt))})
    assert r.json()["data"]["invoice_number"] == "INV-4092"


def test_handwriting_uses_vision(monkeypatch):
    monkeypatch.setenv("HANDWRITING_BACKEND", "claude")
    # vision call is mocked: the real call needs an API key
    monkeypatch.setattr("app.reader.vision", lambda img: "Invoice INV-7788 from Lotus Traders dated 2026-01-05, total $90.00")
    r = client.post("/extract-file?handwritten=true", files={"file": ("n.jpg", _photo("JPEG", "x"))})
    assert r.json()["data"]["invoice_number"] == "INV-7788"


def test_handwriting_without_key(monkeypatch):
    monkeypatch.setenv("HANDWRITING_BACKEND", "claude")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = client.post("/extract-file?handwritten=true", files={"file": ("n.jpg", _photo("JPEG", "x"))})
    assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_rag_and_metrics():
    from app import rag
    assert all(e["doc_type"] == "invoice" for e in rag.similar_examples(INVOICE, "invoice"))
    long = ("filler words here. " * 2000) + INVOICE
    short = rag.top_chunks(long, "invoice")
    assert len(short) < 8000 and "INV-4092" in short
    assert "extractions_total" in client.get("/metrics").text
    assert client.get("/").status_code == 200


def test_excel_download():
    import io

    from openpyxl import load_workbook
    r = client.post("/to-excel", json={"doc_type": "invoice", "data": {
        "vendor": "=HYPERLINK(\"http://x\")", "invoice_number": "INV-1", "date": None, "total_amount": "$5.00"}})
    ws = load_workbook(io.BytesIO(r.content)).active
    assert [c.value for c in ws[1]] == ["vendor", "invoice_number", "date", "total_amount"]
    assert ws["A2"].value.startswith("=") and ws["A2"].data_type == "s" and ws["B2"].value == "INV-1"
    client.post("/extract", json={"text": INVOICE, "save": True})
    assert client.get("/export/invoice.xlsx").status_code == 200


def test_offline_handwriting_dispatch_and_line_split(monkeypatch):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1600, 500), "white")
    d = ImageDraw.Draw(img)
    for y in (60, 200, 340):  # three "handwritten" lines
        d.line([(80, y), (1500, y + 10)], fill="black", width=18)
    from app import reader
    assert len(reader.split_lines(img)) == 3
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("HANDWRITING_BACKEND", raising=False)
    monkeypatch.setattr("app.reader.trocr", lambda im: "Invoice INV-5150 from Nova Systems dated 2026-02-02, total $75.00")
    r = client.post("/extract-file?handwritten=true", files={"file": ("n.jpg", _photo("JPEG", "x"))})
    assert r.json()["data"]["invoice_number"] == "INV-5150"
