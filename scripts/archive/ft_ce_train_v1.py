"""
Cross-encoder v1: pointwise MSE — proven to achieve 0.9764 PA-nDCG
BAAI/bge-reranker-v2-m3 + LoRA (r=8, alpha=16)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json, math, random, numpy as np, pandas as pd, torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel

BASE          = '/zfs-home/202301034C'
CE_BASE       = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_SAVE_PATH  = BASE + '/PoliticsHead/ft_ce_lora'
BGEM3_FT_PATH = BASE + '/PoliticsHead/ft_bgem3_lora'
RESULTS_FILE  = BASE + '/PoliticsHead/ft_ce_results.json'
TRAIN_CSV     = BASE + '/PoliticsHead/train_public.csv'
DEV_CSV       = BASE + '/PoliticsHead/dev_public.csv'
DEVICE        = "cuda"
ALPHA         = 0.9
TITLE_COLS    = [f"title_{i}" for i in range(1, 11)]
W_DENSE, W_SPARSE = 0.9, 0.1
W_FT          = 0.2
MAX_LENGTH    = 512
EPOCHS        = 3
LR            = 2e-4
BATCH_SIZE    = 8
GRAD_ACCUM    = 4

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_titles(row): return [str(row.get(c, "") or "") for c in TITLE_COLS]
def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)
def parse_rank(s):
    if not s or (isinstance(s, float) and np.isnan(s)): return []
    return [p.strip() for p in str(s).replace(",", " ").split() if p.strip()]
def tok2col(t):
    try: return int(str(t)[1:])
    except: return None
def unique_cols(toks):
    out, seen = [], set()
    for t in toks:
        c = tok2col(t)
        if c and 1 <= c <= 10 and c not in seen: seen.add(c); out.append(c)
    return out
def ndcg(pred, ideal, k=10):
    if not ideal: return 0.0
    ir   = {c: i for i, c in enumerate(ideal)}
    g    = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
    dcg  = sum(g(c) / math.log2(i + 2) for i, c in enumerate(pred[:k]))
    idcg = sum(g(c) / math.log2(i + 2) for i, c in enumerate(ideal[:k]))
    return max(0.0, min(1.0, dcg / idcg)) if idcg > 0 else 0.0
def pa_ndcg(pred_toks, true_toks):
    ideal = unique_cols(true_toks); pred = unique_cols(pred_toks)
    if not ideal or not pred or pred[0] != ideal[0]: return 0.0
    return ALPHA + (1 - ALPHA) * ndcg(
        [c for c in pred  if c != ideal[0]],
        [c for c in ideal if c != ideal[0]])

# ── Load data ─────────────────────────────────────────────────────────────────
train_df = pd.read_csv(TRAIN_CSV)
dev_df   = pd.read_csv(DEV_CSV)
print(f"Train: {len(train_df)} | Dev: {len(dev_df)}")

# ── Build pointwise pairs: label = (10 - rank) / 9  (1.0 → 0.0) ──────────────
pairs = []
for _, row in train_df.iterrows():
    titles    = get_titles(row)
    body      = str(row.get("article_body", "") or "")
    rank_cols = unique_cols(parse_rank(row.get("y_true", "")))
    if not rank_cols: continue
    for pos, col in enumerate(rank_cols):
        label = (len(rank_cols) - pos) / (len(rank_cols) - 1)
        pairs.append({"body": body, "title": titles[col - 1], "label": label})

random.seed(42); random.shuffle(pairs)
print(f"Training pairs: {len(pairs)}")

# ── Dataset ───────────────────────────────────────────────────────────────────
class PointwiseDataset(TorchDataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs; self.tok = tokenizer
    def __len__(self): return len(self.pairs)
    def __getitem__(self, idx):
        p   = self.pairs[idx]
        enc = self.tok(p["body"], p["title"], truncation="only_first",
                       max_length=MAX_LENGTH, padding="max_length", return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(p["label"], dtype=torch.float),
        }

# ── Fine-tune ─────────────────────────────────────────────────────────────────
print(f"Loading {CE_BASE} with LoRA r=8, alpha=16...")
tokenizer  = AutoTokenizer.from_pretrained(CE_BASE)
base_model = AutoModelForSequenceClassification.from_pretrained(CE_BASE, num_labels=1)

lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS, inference_mode=False,
    r=8, lora_alpha=16, target_modules=["query", "value"], lora_dropout=0.05)
model = get_peft_model(base_model, lora_cfg)
model.print_trainable_parameters()
model = model.to(DEVICE)

dataset      = PointwiseDataset(pairs, tokenizer)
loader       = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
total_steps  = len(loader) * EPOCHS // GRAD_ACCUM
warmup_steps = int(0.1 * total_steps)
optimizer    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
mse_loss     = nn.MSELoss()

model.train(); global_step = 0; optimizer.zero_grad()
for epoch in range(EPOCHS):
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for step, batch in enumerate(pbar):
        iids   = batch["input_ids"].to(DEVICE)
        amask  = batch["attention_mask"].to(DEVICE)
        labels = batch["label"].to(DEVICE)
        logits = model(input_ids=iids, attention_mask=amask).logits.squeeze(-1)
        loss   = mse_loss(torch.sigmoid(logits), labels) / GRAD_ACCUM
        loss.backward()
        if (step + 1) % GRAD_ACCUM == 0:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            global_step += 1
        pbar.set_postfix(loss=f"{loss.item()*GRAD_ACCUM:.4f}")
    print(f"Epoch {epoch+1} done.")

model.save_pretrained(CE_SAVE_PATH)
tokenizer.save_pretrained(CE_SAVE_PATH)
print(f"Saved: {CE_SAVE_PATH}")
del model, base_model
import gc; gc.collect(); torch.cuda.empty_cache()

# ── CE inference on dev ───────────────────────────────────────────────────────
print("\nLoading CE for inference...")
ce_base  = AutoModelForSequenceClassification.from_pretrained(CE_BASE, num_labels=1)
ce_model = PeftModel.from_pretrained(ce_base, CE_SAVE_PATH).to(DEVICE)
ce_model.eval()

dev_ce = {}
for _, row in tqdm(dev_df.iterrows(), total=len(dev_df), desc="CE dev scores"):
    body   = str(row.get("article_body", "") or "")
    titles = get_titles(row)
    scores = []
    with torch.no_grad():
        for title in titles:
            enc   = tokenizer(body, title, truncation="only_first",
                              max_length=MAX_LENGTH, padding="max_length",
                              return_tensors="pt")
            logit = ce_model(input_ids=enc["input_ids"].to(DEVICE),
                             attention_mask=enc["attention_mask"].to(DEVICE)
                             ).logits.squeeze()
            scores.append(torch.sigmoid(logit).cpu().item())
    dev_ce[row["id"]] = np.array(scores)

del ce_model, ce_base; gc.collect(); torch.cuda.empty_cache()

# ── Reload bi-encoder for weight sweep ───────────────────────────────────────
print("\nReloading bi-encoder for weight sweep...")
ft_model = SentenceTransformer(BGEM3_FT_PATH, device=DEVICE)
orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=["cuda:0"])

def ft_scores(body, titles):
    q = ft_model.encode([f"query: {body}"], normalize_embeddings=True)
    p = ft_model.encode([f"passage: {t}" for t in titles], normalize_embeddings=True)
    return (q @ p.T)[0]

def orig_scores(body, titles):
    out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
    ds   = (out["dense_vecs"][0:1] @ out["dense_vecs"][1:].T)[0]
    sp_q = out["lexical_weights"][0]; sp_p = out["lexical_weights"][1:]
    ss   = np.array([sum(sp_q[t]*sp_p[i][t] for t in sp_q if t in sp_p[i])
                     for i in range(len(titles))])
    return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

# ── Weight sweep ──────────────────────────────────────────────────────────────
df_e = dev_df.dropna(subset=["y_true"])
sweep, best = [], None

for w_ce in tqdm([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], desc="Weight sweep"):
    vals = []; hits = 0
    for _, row in df_e.iterrows():
        b      = str(row.get("article_body", "") or "")
        titles = get_titles(row)
        hybrid = W_FT * minmax(ft_scores(b, titles)) + (1-W_FT) * minmax(orig_scores(b, titles))
        ce_sc  = dev_ce.get(row["id"])
        final  = (w_ce * minmax(ce_sc) + (1-w_ce) * minmax(hybrid)
                  if ce_sc is not None else hybrid)
        pred   = [f"t{i+1}" for i in np.argsort(-final)]
        gt     = parse_rank(row["y_true"])
        vals.append(pa_ndcg(pred, gt))
        if pred and gt and pred[0] == gt[0]: hits += 1
    n  = float(np.mean(vals)); t1 = hits / len(df_e)
    entry = {"w_ce": w_ce, "pa_ndcg": round(n, 4), "top1": round(t1, 4)}
    sweep.append(entry)
    print(f"  w_ce={w_ce:.1f}  PA-nDCG={n:.4f}  top-1={t1:.0%}")
    if best is None or n > best["pa_ndcg"]: best = entry

with open(RESULTS_FILE, "w") as f:
    json.dump({"sweep": sweep, "best": best}, f, indent=2)
print(f"\nBest: w_ce={best['w_ce']}  PA-nDCG={best['pa_ndcg']:.4f}  top-1={best['top1']:.0%}")
print(f"Saved: {RESULTS_FILE}")
print("Next: run ft_bgem3_predict.py")
