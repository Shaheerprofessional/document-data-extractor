"""Synthetic labelled data. Replace or extend with real, anonymised documents."""
import json
import random
from datetime import date, timedelta
from pathlib import Path

COMPANIES = ["Acme Cloud Services", "Nova Systems", "Bluepeak Logistics", "Kerala Tech Labs", "Orion Foods", "Vertex Analytics", "Lotus Traders", "Pinecrest Media"]
PEOPLE = ["Anu Joseph", "Rahul Menon", "Sara Khan", "David Lee", "Priya Nair", "John Mathew"]
SKILLS = ["Python", "SQL", "Docker", "FastAPI", "AWS", "Excel", "Java", "Linux"]


def sample(rng):
    kind = rng.choice(["invoice", "resume", "financial", "email"])
    d = date(2025, 1, 1) + timedelta(rng.randrange(720))
    shown = rng.choice([d.strftime("%b %d, %Y"), d.isoformat(), d.strftime("%d %B %Y")])
    money = lambda: f"{rng.choice(['$', '₹', '€'])}{rng.randrange(100, 99999):,}.00"
    company, person = rng.choice(COMPANIES), rng.choice(PEOPLE)
    mail = person.lower().replace(" ", ".") + "@example.com"
    if kind == "invoice":
        no, total = f"INV-{rng.randrange(1000, 9999)}", money()
        text = rng.choice([
            f"Hi team, please process invoice #{no} from {company} dated {shown} for a total of {total}.",
            f"INVOICE\nVendor: {company}\nInvoice No: {no}\nDate: {shown}\nTotal: {total}",
            f"Reminder: {no} from {company}, issued {shown}. Amount due is {total}."])
        out = {"vendor": company, "invoice_number": no, "date": d.isoformat(), "total_amount": total}
    elif kind == "resume":
        skills, phone = rng.sample(SKILLS, 3), f"+91 {rng.randrange(70000, 99999)} {rng.randrange(10000, 99999)}"
        text = rng.choice([
            f"{person}\nEmail: {mail}\nPhone: {phone}\nSkills: {', '.join(skills)}",
            f"Resume\nName: {person}\nContact: {phone}, {mail}\nSkills: {', '.join(skills)}"])
        out = {"name": person, "email": mail, "phone": phone, "skills": skills}
    elif kind == "financial":
        period, rev, profit = f"Q{rng.randrange(1, 5)} {d.year}", money(), money()
        text = rng.choice([
            f"{company} reported revenue of {rev} and net profit of {profit} for {period}.",
            f"In {period}, {company} posted revenue of {rev}. Net income was {profit}."])
        out = {"company": company, "period": period, "revenue": rev, "net_profit": profit}
    else:
        subject = rng.choice(["Meeting schedule", "Project update", "Delivery delay"])
        text = f"From: {person} <{mail}>\nDate: {shown}\nSubject: {subject}\n\nHi, please see the details."
        out = {"sender": mail, "subject": subject, "date": d.isoformat()}
    return {"doc_type": kind, "text": text, "output": out}


def dataset(n, seed):
    rng = random.Random(seed)
    return [sample(rng) for _ in range(n)]


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for name, n, seed in [("train", 800, 1), ("test", 100, 2)]:
        Path(f"data/{name}.jsonl").write_text("\n".join(json.dumps(r) for r in dataset(n, seed)), encoding="utf-8")
    print("wrote data/train.jsonl and data/test.jsonl")
