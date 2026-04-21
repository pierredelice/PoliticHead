"""
Cross-encoder fine-tuning v2: BAAI/bge-reranker-v2-m3 + LoRA
Upgrades over v1:
  - Pairwise margin ranking loss  (better than pointwise MSE for ranking)
  - r=16, alpha=32                (more LoRA capacity)
  - Hard-case oversampling 8x     (training errors only — no dev data used)
  - Multi-window article scoring  (3 article windows at inference, take max)
  - Extended sweep [0.0 … 0.7]
"""
import argparse, json, os, math, random, numpy as np, pandas as pd, torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # force single GPU, disables multiprocess pool

# ── Config ─────────────────────────────────────────────────────────────────────
DEVICE          = "cuda"
BASE            = "/zfs-home/202301034C"
CE_BASE         = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"

_p = argparse.ArgumentParser()
_p.add_argument("--train_csv",  default=BASE + "/PoliticsHead/train_public.csv")
_p.add_argument("--dev_csv",    default=BASE + "/PoliticsHead/dev_public.csv")
_p.add_argument("--model_out",  default=BASE + "/PoliticsHead/ft_ce_lora")
_p.add_argument("--bgem3_path", default=BASE + "/PoliticsHead/ft_bgem3_lora")
_p.add_argument("--results",    default=BASE + "/PoliticsHead/ft_ce_results.json")
_args = _p.parse_args()

def _abs(p, default_prefix):
    return p if p.startswith('/') else default_prefix + p

_PH = BASE + "/PoliticsHead/"
CE_SAVE_PATH    = _abs(_args.model_out,  _PH)
BGEM3_FT_PATH   = _abs(_args.bgem3_path, _PH)
RESULTS_FILE    = _abs(_args.results,    _PH)
TRAIN_CSV       = _abs(_args.train_csv,  _PH)
DEV_CSV         = _abs(_args.dev_csv,    _PH)
ALPHA           = 0.9
TITLE_COLS      = [f"title_{i}" for i in range(1, 11)]
W_DENSE, W_SPARSE = 0.9, 0.1
W_FT            = 0.2        # best from ft_bgem3_results.json
MAX_LENGTH      = 512 * 2
EPOCHS          = 10
LR              = 2e-4
BATCH_SIZE      = 8    # pos+neg concatenated → effective forward batch = 4
GRAD_ACCUM      = 8    # effective update batch = 16, same as before
HARD_OVERSAMPLE = 8          # extra copies of pairs from hard training cases
MARGIN          = 0.2        # margin for ranking loss
WINDOW_CHARS    = 1500       # character window size for multi-window inference

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    torch.cuda.set_per_process_memory_fraction(1.0)  # use full GPU memory
    print(f"cuda start: {torch.cuda.memory_allocated()/1e9:.2f} GB")

if Path(CE_SAVE_PATH).exists():
    print(f"WARNING: {CE_SAVE_PATH} already exists — delete it first to retrain.")
    print("Run: rm -rf ft_ce_lora")
    raise SystemExit(1)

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

# ── Identify hard training cases using BGE-M3 only (no dev data) ───────────────
print("Identifying hard training cases with BGE-M3 bi-encoder...")
ft_model = SentenceTransformer(BGEM3_FT_PATH, device=DEVICE)
orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=["cuda:0"])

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
print(f"Hard training cases: {len(hard_ids)} (will oversample {HARD_OVERSAMPLE}×)")

del ft_model, orig_bge
import gc; gc.collect(); torch.cuda.empty_cache()

# ── Build pairwise training pairs ──────────────────────────────────────────────
# top-1 vs all others  +  consecutive pairs from full ranking
pairs = []
for _, row in train_df.iterrows():
    titles    = get_titles(row)
    body      = str(row.get("article_body", "") or "")
    rank_cols = unique_cols(parse_rank(row.get("y_true", "")))
    if not rank_cols: continue
    is_hard   = row["id"] in hard_ids
    top_col   = rank_cols[0]

    # top-1 vs all others (PA-nDCG is dominated by top-1)
    for neg_col in rank_cols[1:]:
        pairs.append({"body": body, "pos": titles[top_col - 1],
                      "neg": titles[neg_col - 1], "is_hard": is_hard})
    # consecutive pairs (improves secondary ranking → nDCG component)
    for i in range(1, len(rank_cols) - 1):
        pairs.append({"body": body, "pos": titles[rank_cols[i] - 1],
                      "neg": titles[rank_cols[i + 1] - 1], "is_hard": is_hard})

# Oversample hard-case pairs
base = pairs.copy()
for p in base:
    if p["is_hard"]:
        pairs.extend([p] * (HARD_OVERSAMPLE - 1))

random.seed(42); random.shuffle(pairs)
hard_count = sum(1 for p in pairs if p["is_hard"])
print(f"Training pairs: {len(pairs):,}  ({hard_count:,} hard / {len(pairs)-hard_count:,} normal)")

# ── Dataset ────────────────────────────────────────────────────────────────────
class PairwiseDataset(TorchDataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs; self.tok = tokenizer

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        def enc(text): return self.tok(
            p["body"], text, truncation="only_first", max_length=MAX_LENGTH,
            padding="max_length", return_tensors="pt")
        ep = enc(p["pos"]); en = enc(p["neg"])
        return {
            "pos_input_ids":       ep["input_ids"].squeeze(0),
            "pos_attention_mask":  ep["attention_mask"].squeeze(0),
            "neg_input_ids":       en["input_ids"].squeeze(0),
            "neg_attention_mask":  en["attention_mask"].squeeze(0),
        }

# ── Fine-tune cross-encoder ────────────────────────────────────────────────────
print(f"\nLoading {CE_BASE} with LoRA r=16, α=32...")
tokenizer  = AutoTokenizer.from_pretrained(CE_BASE)
base_model = AutoModelForSequenceClassification.from_pretrained(CE_BASE, num_labels=1)

lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS, inference_mode=False,
    r=16, lora_alpha=32, target_modules=["query", "value"], lora_dropout=0.05)
model = get_peft_model(base_model, lora_cfg)
model.print_trainable_parameters()
model = model.to(DEVICE)

dataset    = PairwiseDataset(pairs, tokenizer)
loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
total_steps  = len(loader) * EPOCHS // GRAD_ACCUM
warmup_steps = int(0.1 * total_steps)
optimizer  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler  = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
rank_loss  = nn.MarginRankingLoss(margin=MARGIN)

print(f"Training {EPOCHS} epochs × {len(loader)} batches "
      f"(effective steps: {total_steps}, warmup: {warmup_steps})...")
gc.collect(); torch.cuda.empty_cache()
model.train(); global_step = 0; accum_loss = 0.0; optimizer.zero_grad()

for epoch in range(EPOCHS):
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}", unit="batch")
    for step, batch in enumerate(pbar):
        # Single forward pass: concat pos+neg → halves peak activation memory
        B = batch["pos_input_ids"].size(0)
        iids  = torch.cat([batch["pos_input_ids"],      batch["neg_input_ids"]],      dim=0).to(DEVICE)
        amask = torch.cat([batch["pos_attention_mask"], batch["neg_attention_mask"]], dim=0).to(DEVICE)
        all_logits = model(input_ids=iids, attention_mask=amask).logits.squeeze(-1)
        pos_logits, neg_logits = all_logits[:B], all_logits[B:]
        target = torch.ones(B, device=DEVICE)
        loss   = rank_loss(pos_logits, neg_logits, target) / GRAD_ACCUM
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
print(f"CUDA after training: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── Multi-window CE inference ──────────────────────────────────────────────────
# Split article into 3 character windows; score each (window, title) pair → take max
print("\nLoading CE for multi-window inference...")
ce_base  = AutoModelForSequenceClassification.from_pretrained(CE_BASE, num_labels=1)
ce_model = PeftModel.from_pretrained(ce_base, CE_SAVE_PATH).to(DEVICE)
ce_model.eval()

def article_windows(body):
    n = len(body)
    if n <= WINDOW_CHARS:
        return [body]
    mid = n // 2
    return [
        body[:WINDOW_CHARS],                                    # beginning
        body[max(0, mid - WINDOW_CHARS//2): mid + WINDOW_CHARS//2],  # middle
        body[max(0, n - WINDOW_CHARS):],                        # end
    ]

def ce_scores_multiwindow(body, titles):
    """Score all 10 titles per window in one batched forward pass (3 passes total)."""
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
print(f"CUDA after CE inference: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── Reload bi-encoder ──────────────────────────────────────────────────────────
print("\nReloading bi-encoder for weight sweep...")
ft_model = SentenceTransformer(BGEM3_FT_PATH, device=DEVICE)
orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=False)

# ── Weight sweep ───────────────────────────────────────────────────────────────
BASELINE = 0.9764
print(f"Weight sweep: w_ce in [0.0 … 0.7]  (baseline = {BASELINE})")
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
    tag = " <- v1 baseline" if w_ce == 0.0 else ""
    if n > BASELINE: tag += "  *** BEATS v1 ***"
    if t1 >= 0.98:   tag += "  [≥98%]"
    if t1 >= 1.0:    tag += "  [100% TOP-1!]"
    print(f"  w_ce={w_ce:.1f}  PA-nDCG={n:.4f}  top-1={t1:.0%}{tag}")
    if best is None or n > best["pa_ndcg"]: best = entry

results = {"sweep": sweep, "best": best}
with open(RESULTS_FILE, "w") as f: json.dump(results, f, indent=2)
print(f"\nBest: w_ce={best['w_ce']}  PA-nDCG={best['pa_ndcg']:.4f}  top-1={best['top1']:.0%}")
print(f"Saved: {RESULTS_FILE}")
print("\nNext step: run ft_bgem3_predict.py to regenerate results.csv + results.zip")
