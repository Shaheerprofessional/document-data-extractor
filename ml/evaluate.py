"""Quality gate: exits non-zero if field accuracy is below the threshold."""
import argparse
import os
import sys

from app import model, rules
from ml import track
from ml.data import dataset

p = argparse.ArgumentParser()
p.add_argument("--backend", choices=["rules", "model"], default="rules")
p.add_argument("--samples", type=int, default=100)
p.add_argument("--min-accuracy", type=float, default=0.9)
p.add_argument("--rag", action="store_true", help="retrieve few-shot examples (model backend)")
a = p.parse_args()
os.environ["USE_RAG"] = "1" if a.rag else "0"

engine = model if a.backend == "model" else rules
hit = total = 0
for r in dataset(a.samples, 2):
    try:
        pred = engine.extract(r["text"], r["doc_type"])
    except ValueError:
        pred = {}
    for k, v in r["output"].items():
        hit += pred.get(k) == v
        total += 1
acc = hit / total
print(f"{a.backend} field accuracy: {acc:.3f} ({hit}/{total})")
with track.run("evaluate", {"backend": a.backend, "rag": a.rag, "samples": a.samples}) as log:
    log(field_accuracy=acc)
sys.exit(acc < a.min_accuracy)
