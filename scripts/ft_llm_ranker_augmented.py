"""
ft_llm_ranker_augmented.py
==========================
Fine-tunes Qwen2.5-7B-Instruct (QLoRA) on:
  1. Real labels   — data/train_large.csv        (~12 824 rows, y_true ground truth)
  2. Pseudo-labels — pseudo_labels_test.csv       (~4 912 rows, Borda LLM consensus)

Combined training set = ~17 736 examples → model sees the test distribution.
Uses standard HuggingFace Trainer — no TRL dependency.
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

BASE        = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
MODEL_PATH  = "/zfs-home/202301034C/Iberlef2026/Grace/models/Qwen2.5-7B-Instruct"
TITLE_COLS  = [f"title_{i}" for i in range(1, 11)]
MAX_ARTICLE = 1800
MAX_SEQ_LEN = 2048

_p = argparse.ArgumentParser()
_p.add_argument("--real_train",    default=f"{BASE}/data/train_large.csv")
_p.add_argument("--pseudo_labels", default=f"{BASE}/pseudo_labels_test.csv",
                help="Borda consensus labels from llm_label_ensemble.py")
_p.add_argument("--test_articles", default=f"{BASE}/test_public/test_public.csv",
                help="Article text for pseudo-labeled rows")
_p.add_argument("--val_csv",       default=f"{BASE}/data/val_large.csv")
_p.add_argument("--output_dir",    default=f"{BASE}/ft_qwen_lora_augmented")
_p.add_argument("--epochs",        type=int,   default=3)
_p.add_argument("--lr",            type=float, default=2e-4)
_p.add_argument("--batch_size",    type=int,   default=1)
_p.add_argument("--grad_accum",    type=int,   default=16)
_p.add_argument("--pseudo_weight", type=float, default=1.0,
                help="repeat real-label rows N times vs pseudo (1=equal weight)")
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
              f"Responde SOLO con los identificadores separados por espacio (ej: t3 t1 t7 ...).")
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user",   "content": user}]
    if include_answer:
        msgs.append({"role": "assistant",
                     "content": str(row.get("y_true", "")).strip()})
    return msgs

# ── Tokenizer ──────────────────────────────────────────────────────────────────
print("Loading tokenizer…")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"

def render_chat(messages, add_generation_prompt: bool = False) -> str:
    """Render native chat templates, with a plain fallback for models without one."""
    def _without_system(msgs):
        system = [str(m.get("content", "")).strip()
                  for m in msgs if m.get("role") == "system"]
        out = [dict(m) for m in msgs if m.get("role") != "system"]
        system_txt = "\n\n".join([s for s in system if s]).strip()
        if system_txt:
            for i, m in enumerate(out):
                if m.get("role") == "user":
                    out[i]["content"] = f"{system_txt}\n\n{m.get('content', '')}".strip()
                    break
            else:
                out.insert(0, {"role": "user", "content": system_txt})
        return out

    def _strict_alternating(msgs):
        seq = []
        for m in _without_system(msgs):
            role = str(m.get("role", "")).strip().lower()
            if role not in {"user", "assistant"}:
                continue
            text = str(m.get("content", "") or "").strip()
            if not seq:
                if role != "user":
                    continue
                seq.append({"role": "user", "content": text})
                continue
            if seq[-1]["role"] == role:
                prev = seq[-1]["content"]
                seq[-1]["content"] = f"{prev}\n\n{text}".strip() if text else prev
            else:
                seq.append({"role": role, "content": text})

        if not seq:
            seq = [{"role": "user", "content": ""}]
        if add_generation_prompt and seq[-1]["role"] != "user":
            seq.append({"role": "user", "content": ""})
        return seq

    if getattr(tokenizer, "chat_template", None):
        for candidate in (messages, _without_system(messages), _strict_alternating(messages)):
            try:
                return tokenizer.apply_chat_template(
                    candidate,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt)
            except Exception:
                continue

    blocks = []
    role_names = {"system": "Sistema", "user": "Usuario", "assistant": "Respuesta"}
    for message in _without_system(messages):
        role = role_names.get(message["role"], message["role"].title())
        blocks.append(f"{role}:\n{message['content']}")
    if add_generation_prompt:
        blocks.append("Respuesta:\n")
    return "\n\n".join(blocks)

# ── Dataset ────────────────────────────────────────────────────────────────────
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
        answer = str(row.get("y_true", "")).strip()

        full = render_chat(make_messages(row, include_answer=True),
                           add_generation_prompt=False)
        answer_start = full.rfind(answer)
        if answer_start < 0:
            prompt = render_chat(make_messages(row, include_answer=False),
                                 add_generation_prompt=True)
        else:
            prompt = full[:answer_start]

        full_ids   = tokenizer(full,   truncation=True, max_length=MAX_SEQ_LEN,
                               return_tensors="pt").input_ids[0]
        prompt_len = len(tokenizer(prompt, truncation=True,
                                   max_length=MAX_SEQ_LEN).input_ids)

        labels             = full_ids.clone()
        labels[:prompt_len] = -100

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


# ── Build datasets ─────────────────────────────────────────────────────────────
print("Building datasets…")

# 1. Real-label training data
real_df = pd.read_csv(args.real_train).dropna(subset=["y_true"])
print(f"  Real labels: {len(real_df)}")

# 2. Pseudo-label data (merge Borda predictions with article text)
pseudo_df_merged = None
if Path(args.pseudo_labels).exists() and Path(args.test_articles).exists():
    pseudo_df   = pd.read_csv(args.pseudo_labels)
    articles_df = pd.read_csv(args.test_articles)
    # pseudo_labels has: id, task_1, task_2 → rename task_1 → y_true
    pseudo_df   = pseudo_df.rename(columns={"task_1": "y_true"})[["id", "y_true"]]
    pseudo_df_merged = pseudo_df.merge(articles_df, on="id", how="inner")
    print(f"  Pseudo-labels: {len(pseudo_df_merged)}")
else:
    print("  No pseudo-labels found — training on real labels only.")

# 3. Validation data
val_df = pd.read_csv(args.val_csv).dropna(subset=["y_true"])

# Combine: oversample real labels by pseudo_weight
if pseudo_df_merged is not None and len(pseudo_df_merged) > 0:
    n_repeats   = max(1, round(args.pseudo_weight))
    real_rep_df = pd.concat([real_df] * n_repeats, ignore_index=True)
    combined_df = pd.concat([real_rep_df, pseudo_df_merged], ignore_index=True
                            ).sample(frac=1, random_state=42).reset_index(drop=True)
    train_ds = RankingDataset(combined_df)
    print(f"  Combined train (real×{n_repeats} + pseudo): {len(train_ds)}")
else:
    real_shuffled = real_df.sample(frac=1, random_state=42).reset_index(drop=True)
    train_ds = RankingDataset(real_shuffled)
    print(f"  Train (real only): {len(train_ds)}")

val_ds = RankingDataset(val_df)
print(f"  Val: {len(val_ds)}")

# ── Model (4-bit QLoRA) ────────────────────────────────────────────────────────
print("Loading Qwen2.5-7B-Instruct in 4-bit…")
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, quantization_config=bnb_cfg,
    device_map="auto", trust_remote_code=True)
model.config.use_cache = False
model.enable_input_require_grads()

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

model.save_pretrained(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f"Saved → {args.output_dir}")
