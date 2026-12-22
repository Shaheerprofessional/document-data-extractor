"""Regex baseline extractor. Needs no model; also used to sanity-check the pipeline."""
import re
from datetime import datetime

FIELDS = {
    "invoice": ["vendor", "invoice_number", "date", "total_amount"],
    "resume": ["name", "email", "phone", "skills"],
    "financial": ["company", "period", "revenue", "net_profit"],
    "email": ["sender", "subject", "date"],
}
EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
MONEY = r"(?:[$₹€£]|USD|INR|Rs\.?)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|lakh|crore)\b)?"
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
DATE = rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|{MONTH} \d{{1,2}},? \d{{4}}|\d{{1,2}} {MONTH},? \d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{4}})\b"


def normalize_date(raw):
    s = re.sub(r"[,.]", "", raw).replace("Sept ", "Sep ")
    for f in ("%Y-%m-%d", "%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, f).date().isoformat()
        except ValueError:
            pass
    return None


def find(pattern, text, flags=re.IGNORECASE):
    m = re.search(pattern, text, flags)
    return m.group(m.lastindex or 0).strip() if m else None


def detect_type(text):
    t = text.lower()
    if re.search(r"\binvoice\b|\binv-", t):
        return "invoice"
    if re.search(r"\bresume\b|\bskills\s*:", t):
        return "resume"
    if re.search(r"\brevenue\b|net (profit|income)", t):
        return "financial"
    return "email"


def extract(text, doc_type):
    date = find(DATE, text)
    date = normalize_date(date) if date else None
    if doc_type == "invoice":
        return {
            "vendor": find(r"Vendor\s*:\s*([^\n,]+)", text)
            or find(r"\b[Ff]rom\s+([A-Z][\w&'-]*(?: (?:[A-Z&][\w&'.-]*))*)", text, 0),
            "invoice_number": find(r"\b(INV-?\d[\w-]*)", text)
            or find(r"invoice\s*(?:no\.?|number|#)\s*[:#]?\s*([A-Z0-9-]*\d[A-Z0-9-]*)", text),
            "date": date,
            "total_amount": find(rf"\b(?:total|amount due)\b[^\n]{{0,30}}?({MONEY})", text)
            or find(MONEY, text),
        }
    if doc_type == "resume":
        skills = find(r"Skills\s*:\s*([^\n]+)", text)
        return {
            "name": find(r"Name\s*:\s*([^\n,]+)", text)
            or find(r"\A\s*(?:Resume\s*[:\-]?\s*)?([A-Z][a-z]*(?: [A-Z][a-z]*)+)", text, 0),
            "email": find(EMAIL, text),
            "phone": find(r"(?<!\w)(\+?\d[\d\s-]{8,}\d)", text),
            "skills": [s.strip(" .") for s in re.split(r"[,;|]", skills) if s.strip(" .")] if skills else None,
        }
    if doc_type == "financial":
        return {
            "company": find(r"\b([A-Z][\w&'-]*(?: [A-Z][\w&'-]*)*) (?:reported|posted|announced|recorded)", text, 0),
            "period": find(r"\b(Q[1-4] (?:FY)?\d{4}|FY ?\d{4})\b", text),
            "revenue": find(rf"revenue[^.\n]{{0,30}}?({MONEY})", text),
            "net_profit": find(rf"net (?:profit|income)[^.\n]{{0,30}}?({MONEY})", text),
        }
    return {
        "sender": find(rf"From\s*:[^\n]*?({EMAIL})", text),
        "subject": find(r"Subject\s*:\s*([^\n]+)", text),
        "date": date,
    }
