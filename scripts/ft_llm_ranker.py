"""
ft_llm_ranker.py
Fine-tunes a causal LLM with QLoRA (4-bit) on the headline ranking task.
Uses standard HuggingFace Trainer — no TRL dependency.

Training format (listwise):
  User:  article + 10 headlines
  Model: "t3 t2 t5 t1 t4 t8 t10 t9 t6 t7"   ← y_true

Only the assistant response tokens contribute to the loss (prompt tokens masked).

Supported model families (auto-detected from --model_id):
  - Qwen2 / Qwen2.5  →  ft_<model-name>_lora/
  - DeepSeek-R1-Distill-Qwen  (Qwen2 architecture)
  - LLaMA-3 / LLaMA-3.1
  - GLM-4 / ChatGLM
  - GPT-OSS (pass --lora_targets explicitly if needed)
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
from transformers import (AutoConfig, AutoTokenizer, AutoModelForCausalLM,
                          BitsAndBytesConfig, Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, TaskType

# ── Config ─────────────────────────────────────────────────────────────────────
BASE        = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
MODELS_DIR  = "/zfs-home/202301034C/Iberlef2026/Grace/models"
TITLE_COLS  = [f"title_{i}" for i in range(1, 11)]
MAX_ARTICLE = 1800
MAX_SEQ_LEN = 2048

_p = argparse.ArgumentParser()
_p.add_argument("--model_id",     default=f"{MODELS_DIR}/Qwen2.5-7B-Instruct",
                help="Local path or HuggingFace model ID")
_p.add_argument("--train_csv",    default=f"{BASE}/data/train_large.csv")
_p.add_argument("--val_csv",      default=f"{BASE}/data/val_large.csv",
                help="Validation CSV; pass 'none' to train on all data (no early stopping)")
_p.add_argument("--output_dir",   default=None,
                help="Output dir for LoRA adapter (auto-derived from model name if omitted)")
_p.add_argument("--epochs",       type=int,   default=3)
_p.add_argument("--lr",           type=float, default=2e-4)
_p.add_argument("--batch_size",   type=int,   default=1)
_p.add_argument("--grad_accum",   type=int,   default=16)
_p.add_argument("--lora_r",       type=int,   default=64)
_p.add_argument("--lora_alpha",   type=int,   default=128)
_p.add_argument("--lora_targets", nargs="+",  default=None,
                help="LoRA target module names (auto-detected from model family if omitted)")
args = _p.parse_args()

# Auto-derive output_dir from model name
if args.output_dir is None:
    model_slug = Path(args.model_id).name.lower().replace(".", "_").replace("-", "_")
    args.output_dir = f"{BASE}/ft_{model_slug}_lora"

# Auto-detect LoRA target modules per model architecture family
def _get_lora_targets(model_id: str) -> List[str]:
    mid = model_id.lower()
    try:
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        model_type = str(getattr(cfg, "model_type", "")).lower()
        architectures = [str(a).lower() for a in getattr(cfg, "architectures", []) or []]
    except Exception:
        model_type = ""
        architectures = []

    if model_type == "glm" or "glmforcausallm" in architectures:
        # Newer Hugging Face GLM-4 checkpoints use split attention projections and
        # a fused MLP gate/up projection.
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"]
    if any(k in mid for k in ["glm-4", "glm4", "chatglm"]):
        # Older ChatGLM checkpoints use combined QKV and ChatGLM-style MLP names.
        return ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    # LLaMA-3, Qwen2/2.5, DeepSeek-R1-Distill-Qwen, Mistral, GPT-OSS (Llama-based)
    return ["q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"]

lora_targets = args.lora_targets or _get_lora_targets(args.model_id)
print(f"Model   : {args.model_id}")
print(f"Output  : {args.output_dir}")
print(f"LoRA r={args.lora_r}, α={args.lora_alpha}, targets={lora_targets}")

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
tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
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

        answer = str(row.get("y_true", "")).strip()

        # Full text with answer
        full = render_chat(make_messages(row, include_answer=True),
                           add_generation_prompt=False)
        answer_start = full.rfind(answer)

        full_ids   = tokenizer(full,   truncation=True, max_length=MAX_SEQ_LEN,
                               return_tensors="pt").input_ids[0]
        if answer_start < 0:
            # Fallback for unexpected chat templates; kept only as a guard.
            prompt = render_chat(make_messages(row, include_answer=False),
                                 add_generation_prompt=True)
        else:
            # Use the exact assistant prefix from the full supervised template.
            # Some templates (DeepSeek-R1) add generation-only tokens such as
            # <think>; using them for masking trains behind a different prefix.
            prompt = full[:answer_start]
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
train_ds = RankingDataset(train_df)
no_eval  = args.val_csv.strip().lower() in ("", "none", "no", "null")
if no_eval:
    val_ds = None
    print(f"Train: {len(train_ds)}  Val: (none — training on all data, saving last epoch)")
else:
    val_df = pd.read_csv(args.val_csv).dropna(subset=["y_true"])
    val_ds = RankingDataset(val_df)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

# ── Model (4-bit QLoRA) ────────────────────────────────────────────────────────
print("Loading model in 4-bit…")
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
# Keep one-process/one-device placement. Using device_map="auto" with multiple
# visible GPUs can conflict with Trainer's DataParallel wrapper.
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
device_map = {"": local_rank}
model = AutoModelForCausalLM.from_pretrained(
    args.model_id, quantization_config=bnb_cfg,
    device_map=device_map, trust_remote_code=True)
model.config.use_cache = False
model.enable_input_require_grads()   # required for gradient checkpointing with PEFT

lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
    target_modules=lora_targets,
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
    eval_strategy="no"    if no_eval else "epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=False if no_eval else True,
    metric_for_best_model=None   if no_eval else "eval_loss",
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
      f"({total_steps} steps, lr={args.lr}, model={Path(args.model_id).name})…")
trainer.train()

# Save only the LoRA adapter
model.save_pretrained(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f"Saved → {args.output_dir}")
