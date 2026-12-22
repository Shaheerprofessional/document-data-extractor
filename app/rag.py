"""Retrieval (RAG) with TF-IDF vectors, no model download needed.
1. similar_examples: labelled examples retrieved as few-shot prompts for the LLM.
2. top_chunks: long documents are cut into chunks and only the relevant ones are kept."""
import functools
import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.data import dataset

from .rules import FIELDS


@functools.lru_cache(maxsize=1)
def _index():
    examples = dataset(int(os.getenv("RAG_EXAMPLES", "400")), 1)
    kb = os.getenv("KNOWLEDGE_BASE", "data/knowledge.jsonl")  # your own labelled examples
    if os.path.exists(kb):
        examples += [json.loads(line) for line in open(kb, encoding="utf-8") if line.strip()]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([e["text"] for e in examples])
    return examples, vec, vec.transform([e["text"] for e in examples])


def similar_examples(text, doc_type, k=2):
    examples, vec, matrix = _index()
    sims = cosine_similarity(vec.transform([text]), matrix)[0]
    return [examples[i] for i in sims.argsort()[::-1] if examples[i]["doc_type"] == doc_type][:k]


def top_chunks(text, doc_type, limit=7000, size=800):
    if len(text) <= limit:
        return text
    chunks = [text[i:i + size] for i in range(0, len(text), size)]
    query = doc_type + " " + " ".join(FIELDS[doc_type]).replace("_", " ") + " total date name email"
    vec = TfidfVectorizer().fit(chunks)
    sims = cosine_similarity(vec.transform([query]), vec.transform(chunks))[0]
    keep = {0, *sims.argsort()[::-1][: limit // size - 1]}
    return "\n".join(chunks[i] for i in sorted(keep))
