"""
ft_llm_ranker.py
Fine-tunes Qwen2.5-7B-Instruct with QLoRA (4-bit) on the headline ranking task.
Uses standard HuggingFace Trainer — no TRL dependency.

Training format (listwise):
  User:  article + 10 headlines
  Model: "t3 t2 t5 t1 t4 t8 t10 t9 t6 t7"   ← y_true

Only the assistant response tokens contribute to the loss (prompt tokens masked).
Outputs: ft_qwen_lora/
"""

import os, argparse, math
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np, pandas as pd, torch
from dataclasses import dataclass
from typing import List, Dict, Any
from pathlib import Path
from torch.utils.data import Dataset as TorchDataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          BitsAndBytesConfig, Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, TaskType

# ── Config ─────────────────────────────────────────────────────────────────────
BASE        = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
MODEL_ID    = "/zfs-home/202301034C/Iberlef2026/Grace/models/Qwen2.5-7B-Instruct"
TITLE_COLS  = [f"title_{i}" for i in range(1, 11)]
MAX_ARTICLE = 1800
MAX_SEQ_LEN = 2048

_p = argparse.ArgumentParser()
_p.add_argument("--train_csv",  default=f"{BASE}/data/train_large.csv")
_p.add_argument("--val_csv",    default=f"{BASE}/data/val_large.csv")
_p.add_argument("--output_dir", default=f"{BASE}/ft_qwen_lora")
_p.add_argument("--epochs",     type=int,   default=3)
_p.add_argument("--lr",         type=float, default=2e-4)
_p.add_argument("--batch_size", type=int,   default=1)
_p.add_argument("--grad_accum", type=int,   default=16)
args = _p.parse_args()

# ── Prompt builder ─────────────────────────────────────────────────────────────
SYSTEM = (
    "Eres un editor experto de noticias políticas españolas. "
    "Tu tarea es ordenar titulares del MÁS al MENOS adecuado para el artículo dado. "
    "Un buen titular debe reflejar fielmente el hecho principal, mencionar actores "
    "y acciones clave, y ser específico sin ser sensacionalista."
)

def make_messages(row, include_answer: bool = True):
    body   = str(row.get("article_body", "") or "")[:MAX_ARTICLE]
    titles = "\n".join(f"t{i}: {str(row.get(f'title_{i}', '') or '')}"
                       for i in range(1, 11))
    user   = (f"Artículo:\n{body}\n\n"
              f"Titulares candidatos:\n{titles}\n\n"
              f"Ordena los titulares del más al menos adecuado. "
              f"Responde SOLO con los identificadores separados por espacio.")
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user",   "content": user}]
    if include_answer:
        msgs.append({"role": "assistant",
                     "content": str(row.get("y_true", "")).strip()})
    return msgs

# ── Tokenizer ──────────────────────────────────────────────────────────────────
print("Loading tokenizer…")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── Dataset: tokenise + mask prompt tokens ────────────────────────────────────
class RankingDataset(TorchDataset):
    """
    Each example is the full chat prompt (system+user+assistant).
    Labels = -100 for the prompt portion so loss is only on the answer.
    """
    def __init__(self, df: pd.DataFrame):
        self.rows = df.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]

        # Full text with answer
        full = tokenizer.apply_chat_template(
            make_messages(row, include_answer=True),
            tokenize=False, add_generation_prompt=False)
        # Prompt-only text (to find where answer starts)
        prompt = tokenizer.apply_chat_template(
            make_messages(row, include_answer=False),
            tokenize=False, add_generation_prompt=True)

        full_ids   = tokenizer(full,   truncation=True, max_length=MAX_SEQ_LEN,
                               return_tensors="pt").input_ids[0]
        prompt_len = len(tokenizer(prompt, truncation=True,
                                   max_length=MAX_SEQ_LEN).input_ids)

        labels             = full_ids.clone()
        labels[:prompt_len] = -100          # mask prompt; only train on answer

        return {"input_ids": full_ids, "labels": labels}


@dataclass
class PaddingCollator:
    """Right-pad to the longest sequence in the batch."""
    pad_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(f["input_ids"].size(0) for f in features)
        input_ids, labels, attention_mask = [], [], []
        for f in features:
            seq_len = f["input_ids"].size(0)
            pad     = max_len - seq_len
            input_ids.append(
                torch.cat([f["input_ids"],
                           torch.full((pad,), self.pad_id, dtype=torch.long)]))
            labels.append(
                torch.cat([f["labels"],
                           torch.full((pad,), -100, dtype=torch.long)]))
            attention_mask.append(
                torch.cat([torch.ones(seq_len, dtype=torch.long),
                           torch.zeros(pad,   dtype=torch.long)]))
        return {
            "input_ids":      torch.stack(input_ids),
            "labels":         torch.stack(labels),
            "attention_mask": torch.stack(attention_mask),
        }


print("Building datasets…")
train_df = pd.read_csv(args.train_csv).dropna(subset=["y_true"])
val_df   = pd.read_csv(args.val_csv).dropna(subset=["y_true"])
train_ds = RankingDataset(train_df)
val_ds   = RankingDataset(val_df)
print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

# ── Model (4-bit QLoRA) ────────────────────────────────────────────────────────
print("Loading model in 4-bit…")
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_cfg,
    device_map="auto", trust_remote_code=True)
model.config.use_cache = False
model.enable_input_require_grads()   # required for gradient checkpointing with PEFT

lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=64, lora_alpha=128, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# ── Training ───────────────────────────────────────────────────────────────────
total_steps = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)) * args.epochs
warmup      = max(1, total_steps // 10)

training_args = TrainingArguments(
    output_dir=args.output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=warmup,
    bf16=True,
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    gradient_checkpointing=True,
    report_to="none",
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=PaddingCollator(pad_id=tokenizer.pad_token_id),
)

print(f"Training {len(train_ds)} examples × {args.epochs} epochs "
      f"({total_steps} steps, lr={args.lr})…")
trainer.train()

# Save only the LoRA adapter
model.save_pretrained(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f"Saved → {args.output_dir}")
