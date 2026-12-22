"""LoRA fine-tuning. A GPU (e.g. free Google Colab) is strongly recommended."""
import argparse
import json

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from app.model import BASE, messages
from ml import track
from ml.data import dataset

p = argparse.ArgumentParser()
p.add_argument("--samples", type=int, default=800)
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--out", default="artifacts/adapter")
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(BASE)


def encode(r):
    chat = lambda m, **k: tok.apply_chat_template(m, tokenize=False, **k)
    msgs = messages(r["text"], r["doc_type"])
    prompt = chat(msgs, add_generation_prompt=True)
    full = prompt + json.dumps(r["output"], ensure_ascii=False) + tok.eos_token
    ids = tok(full, add_special_tokens=False)["input_ids"]
    n = len(tok(prompt, add_special_tokens=False)["input_ids"])
    return {"input_ids": ids, "labels": [-100] * n + ids[n:]}


def collate(batch):
    width = max(len(x["input_ids"]) for x in batch)
    pad = lambda key, v: torch.tensor([x[key] + [v] * (width - len(x[key])) for x in batch])
    ids = pad("input_ids", tok.eos_token_id)
    mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (width - len(x["input_ids"])) for x in batch])
    return {"input_ids": ids, "labels": pad("labels", -100), "attention_mask": mask}


model = get_peft_model(AutoModelForCausalLM.from_pretrained(BASE), LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
args = TrainingArguments(output_dir="artifacts/checkpoints", per_device_train_batch_size=4,
                         num_train_epochs=a.epochs, learning_rate=3e-4, logging_steps=20,
                         save_strategy="no", report_to=[])
with track.run("train", {"base": BASE, "samples": a.samples, "epochs": a.epochs, "lora_r": 8}) as log:
    trainer = Trainer(model=model, args=args, data_collator=collate,
                      train_dataset=[encode(r) for r in dataset(a.samples, 1)])
    trainer.train()
    model.save_pretrained(a.out)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    log(final_loss=losses[-1] if losses else 0.0)
    track.artifact(a.out)
print("adapter saved to", a.out)
