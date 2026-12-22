"""LLM backend: small base model + your LoRA adapter."""
import json
import os
import re
from functools import lru_cache

from .rules import DATE, FIELDS, normalize_date

BASE = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def messages(text, doc_type, shots=()):
    system = ("Extract data from the text. Reply with only a JSON object with keys "
              f"{', '.join(FIELDS[doc_type])}. Dates are YYYY-MM-DD. Use null if missing.")
    msgs = [{"role": "system", "content": system}]
    for s in shots:  # retrieved examples (RAG)
        msgs += [{"role": "user", "content": s["text"]},
                 {"role": "assistant", "content": json.dumps(s["output"], ensure_ascii=False)}]
    return msgs + [{"role": "user", "content": text}]


def parse(reply, text, doc_type):
    """Parse model output and drop values that are not in the source text (anti-hallucination)."""
    m = re.search(r"\{.*\}", reply, re.DOTALL)
    if not m:
        raise ValueError("model did not return JSON")
    data = json.loads(m.group(0))
    dates = {normalize_date(d) for d in re.findall(DATE, text, re.IGNORECASE)}
    low = text.lower()

    def grounded(key, v):
        if isinstance(v, list):
            return [x for x in v if str(x).lower() in low] or None
        if v is None or (key == "date" and v in dates) or str(v).lower() in low:
            return v
        return None

    return {k: grounded(k, data.get(k)) for k in FIELDS[doc_type]}


@lru_cache(maxsize=1)
def load():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    adapter = os.getenv("ADAPTER_DIR", "artifacts/adapter")
    if not os.path.isdir(adapter):
        raise RuntimeError(f"No adapter at '{adapter}'. Run: python -m ml.train")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE), adapter)
    return tok, model.eval()


def extract(text, doc_type):
    tok, model = load()
    shots = ()
    if os.getenv("USE_RAG") == "1":
        from . import rag
        shots = rag.similar_examples(text, doc_type)
    ids = tok.apply_chat_template(messages(text, doc_type, shots), add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    out = model.generate(**ids, max_new_tokens=200, do_sample=False)
    reply = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return parse(reply, text, doc_type)
