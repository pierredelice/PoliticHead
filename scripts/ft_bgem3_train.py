import argparse, json, random, math, numpy as np, pandas as pd, torch
from pathlib import Path
from datasets import Dataset as HFDataset
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.trainer import SentenceTransformerTrainer
from peft import get_peft_model, LoraConfig, TaskType
from FlagEmbedding import BGEM3FlagModel

BASE         = '/zfs-home/202301034C'

_p = argparse.ArgumentParser()
_p.add_argument("--train_csv",  default=BASE + '/PoliticsHead/train_public.csv')
_p.add_argument("--dev_csv",    default=BASE + '/PoliticsHead/dev_public.csv')
_p.add_argument("--triplets",   default=BASE + '/PoliticsHead/ft_bgem3_triplets_augmented.json')
_p.add_argument("--model_out",  default=BASE + '/PoliticsHead/ft_bgem3_lora')
_p.add_argument("--eval_file",  default=BASE + '/PoliticsHead/ft_bgem3_results.json')
_args = _p.parse_args()

MODEL_PATH   = _args.model_out if _args.model_out.startswith('/') else BASE + '/PoliticsHead/' + _args.model_out
TRIPLET_FILE = _args.triplets  if _args.triplets.startswith('/')  else BASE + '/PoliticsHead/' + _args.triplets
EVAL_FILE    = _args.eval_file if _args.eval_file.startswith('/') else BASE + '/PoliticsHead/' + _args.eval_file
DEV_CSV      = _args.dev_csv   if _args.dev_csv.startswith('/')   else BASE + '/PoliticsHead/' + _args.dev_csv
TRAIN_CSV    = _args.train_csv if _args.train_csv.startswith('/') else BASE + '/PoliticsHead/' + _args.train_csv
DEVICE       = "cuda:0"
ALPHA        = 0.9
TITLE_COLS   = [f"title_{i}" for i in range(1, 11)]
W_DENSE, W_SPARSE = 0.9, 0.1

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"cuda start: {torch.cuda.memory_allocated()/1e9:.2f} GB")

def get_titles(row):
    return [str(row.get(c, "") or "") for c in TITLE_COLS]

def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)

def parse_rank(s):
    if not s or (isinstance(s, float) and np.isnan(s)):
        return []
    return [p.strip() for p in str(s).replace(",", " ").split() if p.strip()]

def tok2col(t):
    try: return int(str(t)[1:])
    except: return None

def unique_cols(toks):
    out, seen = [], set()
    for t in toks:
        c = tok2col(t)
        if c and 1 <= c <= 10 and c not in seen:
            seen.add(c); out.append(c)
    return out

def ndcg(pred, ideal, k=10):
    if not ideal: return 0.0
    ir = {c: i for i, c in enumerate(ideal)}
    g  = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
    dcg  = sum(g(c) / math.log2(i + 2) for i, c in enumerate(pred[:k]))
    idcg = sum(g(c) / math.log2(i + 2) for i, c in enumerate(ideal[:k]))
    return max(0.0, min(1.0, dcg / idcg)) if idcg > 0 else 0.0

def pa_ndcg(pred_toks, true_toks):
    ideal = unique_cols(true_toks)
    pred  = unique_cols(pred_toks)
    if not ideal or not pred or pred[0] != ideal[0]: return 0.0
    p = [c for c in pred  if c != ideal[0]]
    i = [c for c in ideal if c != ideal[0]]
    return ALPHA + (1 - ALPHA) * ndcg(p, i)

dev_df   = pd.read_csv(DEV_CSV)
train_df = pd.read_csv(TRAIN_CSV)
print(f"Train: {len(train_df)} | Dev: {len(dev_df)}")

if not Path(MODEL_PATH).exists():
    with open(TRIPLET_FILE) as f:
        data = json.load(f)
    random.seed(42); random.shuffle(data)
    print(f"Training on {len(data):,} triplets...")

    model = SentenceTransformer("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", device=DEVICE)
    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False, r=4, lora_alpha=8,
        target_modules=["query", "value"], lora_dropout=0.05)
    model[0].auto_model = get_peft_model(model[0].auto_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,}/{total:,} ({100*trainable/total:.2f}%)")

    hf_ds = HFDataset.from_dict({
        "anchor":   [d["anchor"]   for d in data],
        "positive": [d["positive"] for d in data],
        "negative": [d["negative"] for d in data],
    })
    loss_fn = losses.TripletLoss(
        model=model,
        distance_metric=losses.TripletDistanceMetric.COSINE,
        triplet_margin=0.15)
    args = SentenceTransformerTrainingArguments(
        output_dir=MODEL_PATH,
        num_train_epochs=5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_ratio=0.1,
        fp16=False, bf16=False,
        learning_rate=1e-4,
        logging_steps=20,
        save_strategy="no",
        report_to="none")
    SentenceTransformerTrainer(
        model=model, args=args,
        train_dataset=hf_ds, loss=loss_fn).train()
    model.save_pretrained(MODEL_PATH)
    print(f"Saved: {MODEL_PATH}")
    del model
    import gc; gc.collect()
    torch.cuda.empty_cache()
else:
    print(f"Loading existing model: {MODEL_PATH}")

print("Loading fine-tuned BGE-M3 (SentenceTransformer)...")
ft_model = SentenceTransformer(MODEL_PATH, device=DEVICE)
print("Loading original BGE-M3 (BGEM3FlagModel)...")
orig_bge = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, 
                          device=["cuda:0"])

def ft_scores(body, titles):
    q = ft_model.encode([f"query: {body}"], normalize_embeddings=True)
    p = ft_model.encode([f"passage: {t}" for t in titles], normalize_embeddings=True)
    return (q @ p.T)[0]

def orig_scores(body, titles):
    out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
    q_d  = out["dense_vecs"][0:1]
    p_d  = out["dense_vecs"][1:]
    ds   = (q_d @ p_d.T)[0]
    sp_q = out["lexical_weights"][0]
    sp_p = out["lexical_weights"][1:]
    def sp(qw, pw): return sum(qw[t] * pw[t] for t in qw if t in pw)
    ss   = np.array([sp(sp_q, pp) for pp in sp_p])
    return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

print("Weight sweep: w_ft in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]")
df_e = dev_df.dropna(subset=["y_true"])
sweep, best = [], None

for w_ft in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    vals = []; hits = 0
    for _, row in df_e.iterrows():
        t  = get_titles(row)
        b  = str(row.get("article_body", "") or "")
        sc = w_ft * minmax(ft_scores(b, t)) + (1 - w_ft) * minmax(orig_scores(b, t))
        pred = [f"t{i+1}" for i in np.argsort(-sc)]
        gt   = parse_rank(row["y_true"])
        vals.append(pa_ndcg(pred, gt))
        if pred and gt and pred[0] == gt[0]: hits += 1
    n  = float(np.mean(vals))
    t1 = hits / len(df_e)
    sweep.append({"w_ft": w_ft, "pa_ndcg": round(n, 4), "top1": round(t1, 4)})
    marker = " <- baseline" if w_ft == 0.0 else (" BEATS" if n > 0.9562 else "")
    print(f"  w_ft={w_ft:.1f}  PA-nDCG={n:.4f}  top-1={t1:.1%}{marker}")
    if best is None or n > best["pa_ndcg"]:
        best = {"w_ft": w_ft, "pa_ndcg": round(n, 4), "top1": round(t1, 4)}

results = {"sweep": sweep, "best": best}
with open(EVAL_FILE, "w") as f:
    json.dump(results, f, indent=2)
print(f"Best: w_ft={best['w_ft']}  PA-nDCG={best['pa_ndcg']:.4f}  top-1={best['top1']:.1%}")
print(f"Saved: {EVAL_FILE}")
