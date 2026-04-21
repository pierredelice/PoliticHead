"""
Cross-encoder fine-tuning v3: BAAI/bge-reranker-v2-m3 + LoRA — LISTWISE
------------------------------------------------------------------------
Key difference from v2 (pairwise):
  - All 10 titles scored together per article in one batched forward pass
  - ListNet loss: KL(softmax(ideal/τ), log_softmax(pred/τ))
  - Temperature τ=0.3 → sharply focuses ~90% gradient on top-1 position,
    mirroring PA-nDCG's α=0.9 weighting — a tighter match to the metric
  - Hard-case oversampling 8× (training errors only, no dev data used)
  - Multi-window article scoring at inference (3 windows, take max)
  - Full cuda utilization: batched 10-title forward pass every training step
"""
import argparse, json, math, random, numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel

_PH = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
_p = argparse.ArgumentParser()
_p.add_argument("--train_csv",  default=f"{_PH}/data/train_large.csv")
_p.add_argument("--dev_csv",    default=f"{_PH}/data/val_large.csv")
_p.add_argument("--model_out",  default=f"{_PH}/ft_ce_listwise_lora")
_p.add_argument("--bgem3_path", default=f"{_PH}/ft_bgem3_lora")
_p.add_argument("--results",    default=f"{_PH}/experiments/ft_ce_listwise_results.json")
_args = _p.parse_args()

# ── Config ─────────────────────────────────────────────────────────────────────
DEVICE          = "cuda"
CE_BASE         = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_SAVE_PATH    = _args.model_out
BGEM3_FT_PATH   = _args.bgem3_path
RESULTS_FILE    = _args.results
TRAIN_CSV       = _args.train_csv
DEV_CSV         = _args.dev_csv
ALPHA           = 0.9
TITLE_COLS      = [f"title_{i}" for i in range(1, 11)]
W_DENSE, W_SPARSE = 0.9, 0.1
W_FT            = 0.2       # best from ft_bgem3_results.json
MAX_LENGTH      = 512
EPOCHS          = 5
LR              = 2e-4
BATCH_SIZE      = 4         # articles per batch (each = 10 title pairs → 40 items)
GRAD_ACCUM      = 4         # effective = 16 articles per update
HARD_OVERSAMPLE = 8
TEMPERATURE     = 0.3       # ListNet sharpness — 0.3 → ~90% weight on top-1
WINDOW_CHARS    = 1500

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    torch.cuda.set_per_process_memory_fraction(1.0)
    print(f"cuda start: {torch.cuda.memory_allocated()/1e9:.2f} GB")

if Path(CE_SAVE_PATH).exists():
    print(f"WARNING: {CE_SAVE_PATH} already exists — delete it first.")
    print(f"Run: rm -rf {CE_SAVE_PATH}")
    # raise SystemExit(1)

# ── Metric helpers ─────────────────────────────────────────────────────────────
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

# ── Load data ──────────────────────────────────────────────────────────────────
train_df = pd.read_csv(TRAIN_CSV)
dev_df   = pd.read_csv(DEV_CSV)
print(f"Train: {len(train_df)} | Dev: {len(dev_df)}")

# ── Identify hard training cases using BGE-M3 only ────────────────────────────
print("Identifying hard training cases...")
ft_model = SentenceTransformer(BGEM3_FT_PATH, device=DEVICE)
orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, 
                           devices=["cuda:0"])

def ft_scores(body, titles):
    q = ft_model.encode([f"query: {body}"],    normalize_embeddings=True)
    p = ft_model.encode([f"passage: {t}" for t in titles], normalize_embeddings=True)
    return (q @ p.T)[0]

def orig_scores(body, titles):
    out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
    ds   = (out["dense_vecs"][0:1] @ out["dense_vecs"][1:].T)[0]
    sp_q = out["lexical_weights"][0]; sp_p = out["lexical_weights"][1:]
    ss   = np.array([sum(sp_q[tok] * sp_p[i][tok] for tok in sp_q if tok in sp_p[i])
                     for i in range(len(titles))])
    return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

hard_ids = set()
for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Hard-case scan"):
    b = str(row.get("article_body", "") or ""); titles = get_titles(row)
    gt = parse_rank(row.get("y_true", ""))
    if not gt: continue
    sc   = W_FT * minmax(ft_scores(b, titles)) + (1 - W_FT) * minmax(orig_scores(b, titles))
    pred = [f"t{i+1}" for i in np.argsort(-sc)]
    if unique_cols(pred)[:1] != unique_cols(gt)[:1]:
        hard_ids.add(row["id"])
print(f"Hard training cases: {len(hard_ids)} (oversample {HARD_OVERSAMPLE}×)")

del ft_model, orig_bge
import gc; gc.collect(); torch.cuda.empty_cache()

# ── Build listwise training samples ───────────────────────────────────────────
# Each sample = (article_body, [10 titles], [10 relevance labels])
# Labels: linear from rank position → top-1 = 1.0, last = 0.0
# Rationale: with temperature τ=0.3, softmax([1.0,0.89,...]/0.3) puts
# ~90% mass on top-1, matching PA-nDCG's α=0.9 weight exactly.
articles = []
for _, row in train_df.iterrows():
    titles    = get_titles(row)
    body      = str(row.get("article_body", "") or "")
    rank_cols = unique_cols(parse_rank(row.get("y_true", "")))
    if not rank_cols: continue

    # Build label vector in title_1..title_10 order
    n = len(rank_cols)
    rank_map = {col: pos for pos, col in enumerate(rank_cols)}
    labels = []
    for col in range(1, 11):
        if col in rank_map:
            pos   = rank_map[col]
            labels.append(float(n - 1 - pos) / float(n - 1) if n > 1 else 1.0)
        else:
            labels.append(0.0)

    is_hard = row["id"] in hard_ids
    entry = {"body": body, "titles": titles, "labels": labels, "is_hard": is_hard}
    articles.append(entry)
    if is_hard:
        articles.extend([entry] * (HARD_OVERSAMPLE - 1))

random.seed(42); random.shuffle(articles)
hard_count = sum(1 for a in articles if a["is_hard"])
print(f"Training articles: {len(articles):,}  "
      f"({hard_count:,} hard / {len(articles)-hard_count:,} normal)")
print(f"  → ListNet τ={TEMPERATURE}  "
      f"top-1 gradient share ≈ "
      f"{F.softmax(torch.tensor([1.0]+[0.0]*9)/TEMPERATURE,dim=0)[0].item():.0%}")

# ── Listwise Dataset ───────────────────────────────────────────────────────────
class ListwiseDataset(TorchDataset):
    def __init__(self, articles, tokenizer):
        self.articles = articles; self.tok = tokenizer

    def __len__(self): return len(self.articles)

    def __getitem__(self, idx):
        a   = self.articles[idx]
        enc = self.tok(
            [a["body"]] * len(a["titles"]), a["titles"],
            truncation="only_first", max_length=MAX_LENGTH,
            padding="max_length", return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"],       # [10, 512]
            "attention_mask": enc["attention_mask"],  # [10, 512]
            "labels": torch.tensor(a["labels"], dtype=torch.float32),  # [10]
        }

def listwise_collate(batch):
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),  # [B, 10, 512]
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),  # [B, 10, 512]
        "labels":         torch.stack([b["labels"]         for b in batch]),  # [B, 10]
    }

# ── Fine-tune cross-encoder ────────────────────────────────────────────────────
print(f"\nLoading {CE_BASE} with LoRA r=16, α=32 (listwise)...")
tokenizer  = AutoTokenizer.from_pretrained(CE_BASE)
base_model = AutoModelForSequenceClassification.from_pretrained(CE_BASE, num_labels=1)

lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS, inference_mode=False,
    r=16, lora_alpha=32, target_modules=["query", "value"], lora_dropout=0.05)
model = get_peft_model(base_model, lora_cfg)
model.print_trainable_parameters()
model = model.to(DEVICE)

dataset = ListwiseDataset(articles, tokenizer)
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                     collate_fn=listwise_collate, num_workers=0)
total_steps  = len(loader) * EPOCHS // GRAD_ACCUM
warmup_steps = int(0.1 * total_steps)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

def listnet_loss(scores, labels, temperature):
    """ListNet: KL(softmax(labels/τ) ∥ log_softmax(scores/τ))"""
    p_ideal   = F.softmax(labels  / temperature, dim=-1)          # [B, K]
    log_p_pred = F.log_softmax(scores / temperature, dim=-1)       # [B, K]
    return -torch.sum(p_ideal * log_p_pred, dim=-1).mean()

print(f"Training {EPOCHS} epochs × {len(loader)} batches  "
      f"(each batch = {BATCH_SIZE} articles × 10 titles = {BATCH_SIZE*10} CE calls)...")
model.train(); global_step = 0; accum_loss = 0.0; optimizer.zero_grad()

for epoch in range(EPOCHS):
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}", unit="art")
    for step, batch in enumerate(pbar):
        B, K, L = batch["input_ids"].shape
        iids  = batch["input_ids"].view(B * K, L).to(DEVICE)
        amask = batch["attention_mask"].view(B * K, L).to(DEVICE)
        labs  = batch["labels"].to(DEVICE)                         # [B, K]

        logits = model(input_ids=iids, attention_mask=amask).logits  # [B*K, 1]
        scores = logits.view(B, K)                                    # [B, K]

        loss = listnet_loss(scores, labs, TEMPERATURE) / GRAD_ACCUM
        loss.backward(); accum_loss += loss.item()

        if (step + 1) % GRAD_ACCUM == 0:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            global_step += 1
            accum_loss = 0.0
        pbar.set_postfix(loss=f"{accum_loss:.4f}", step=global_step)
    print(f"Epoch {epoch+1} complete.")

model.save_pretrained(CE_SAVE_PATH)
tokenizer.save_pretrained(CE_SAVE_PATH)
print(f"Saved: {CE_SAVE_PATH}")
del model, base_model, dataset, loader, optimizer, scheduler
gc.collect(); torch.cuda.empty_cache()
print(f"cuda after training: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── Multi-window CE inference ──────────────────────────────────────────────────
print("\nLoading listwise CE for multi-window inference...")
ce_base  = AutoModelForSequenceClassification.from_pretrained(CE_BASE, num_labels=1)
ce_model = PeftModel.from_pretrained(ce_base, CE_SAVE_PATH).to(DEVICE)
ce_model.eval()

def article_windows(body):
    n = len(body)
    if n <= WINDOW_CHARS: return [body]
    mid = n // 2
    return [
        body[:WINDOW_CHARS],
        body[max(0, mid - WINDOW_CHARS//2): mid + WINDOW_CHARS//2],
        body[max(0, n - WINDOW_CHARS):],
    ]

def ce_scores_multiwindow(body, titles):
    """All 10 titles per window in one batched forward pass (3 passes total)."""
    windows = article_windows(body)
    best = np.full(len(titles), -1e9)
    with torch.no_grad():
        for win in windows:
            enc = tokenizer(
                [win] * len(titles), titles,
                truncation="only_first", max_length=MAX_LENGTH,
                padding="max_length", return_tensors="pt")
            logits = ce_model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE)
            ).logits.squeeze(-1).cpu().numpy()
            best = np.maximum(best, logits)
    return best

print("Scoring dev set (multi-window)...")
dev_ce = {}
for _, row in tqdm(dev_df.iterrows(), total=len(dev_df), desc="CE dev inference"):
    body   = str(row.get("article_body", "") or "")
    titles = get_titles(row)
    dev_ce[row["id"]] = ce_scores_multiwindow(body, titles)

del ce_model, ce_base
gc.collect(); torch.cuda.empty_cache()
print(f"cuda after CE inference: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── Reload bi-encoder ──────────────────────────────────────────────────────────
print("\nReloading bi-encoder for weight sweep...")
ft_model = SentenceTransformer(BGEM3_FT_PATH, device=DEVICE)
orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, 
                           devices=["cuda:0"])

# ── Weight sweep ───────────────────────────────────────────────────────────────
BASELINE_V2 = 0.9764
print(f"Weight sweep: w_ce in [0.0 … 0.7]  (pairwise v2 baseline = {BASELINE_V2})")
df_e = dev_df.dropna(subset=["y_true"])
sweep, best = [], None

for w_ce in tqdm([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], desc="Weight sweep"):
    vals = []; hits = 0
    for _, row in df_e.iterrows():
        b      = str(row.get("article_body", "") or "")
        titles = get_titles(row)
        hybrid = (W_FT * minmax(ft_scores(b, titles))
                  + (1 - W_FT) * minmax(orig_scores(b, titles)))
        ce_sc  = dev_ce.get(row["id"])
        final  = (w_ce * minmax(ce_sc) + (1 - w_ce) * minmax(hybrid)
                  if ce_sc is not None else hybrid)
        pred   = [f"t{i+1}" for i in np.argsort(-final)]
        gt     = parse_rank(row["y_true"])
        vals.append(pa_ndcg(pred, gt))
        if pred and gt and pred[0] == gt[0]: hits += 1
    n  = float(np.mean(vals)); t1 = hits / len(df_e)
    entry = {"w_ce": w_ce, "pa_ndcg": round(n, 4), "top1": round(t1, 4)}
    sweep.append(entry)
    tag = " <- bi-encoder only" if w_ce == 0.0 else ""
    if n > BASELINE_V2:  tag += "  *** BEATS pairwise v2 ***"
    if t1 >= 0.98:       tag += "  [≥98%]"
    if t1 >= 1.0:        tag += "  [100% TOP-1!]"
    print(f"  w_ce={w_ce:.1f}  PA-nDCG={n:.4f}  top-1={t1:.0%}{tag}")
    if best is None or n > best["pa_ndcg"]: best = entry

results = {"sweep": sweep, "best": best}
with open(RESULTS_FILE, "w") as f: json.dump(results, f, indent=2)
print(f"\nBest: w_ce={best['w_ce']}  PA-nDCG={best['pa_ndcg']:.4f}  top-1={best['top1']:.0%}")
print(f"Saved: {RESULTS_FILE}")
print("\nIf listwise beats pairwise, update CE_LORA_PATH in ft_bgem3_predict.py "
      f"to '{CE_SAVE_PATH}' and rerun predictions.")
