import json, numpy as np, pandas as pd, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel

DEVICE        = "cuda"
BASE          = "/zfs-home/202301034C"
BGEM3_FT_PATH = BASE + "/PoliticsHead/ft_bgem3_lora"
CE_MODEL_NAME = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_LORA_PATH  = BASE + "/PoliticsHead/ft_ce_lora"
CE_RESULTS    = BASE + "/PoliticsHead/ft_ce_results.json"
DEV_CSV       = BASE + "/PoliticsHead/dev_public.csv"
OUTPUT_FILE   = BASE + "/PoliticsHead/results.csv"
W_FT          = 0.2
W_DENSE, W_SPARSE = 0.9, 0.1
MAX_LENGTH    = 512
TITLE_COLS    = [f"title_{i}" for i in range(1, 11)]

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"cuda start: {torch.cuda.memory_allocated()/1e9:.2f} GB")

def get_titles(row):
    return [str(row.get(c, "") or "") for c in TITLE_COLS]

def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)

dev_df = pd.read_csv(DEV_CSV)
print(f"Dev set: {len(dev_df)} rows")

# Determine best w_ce (0.0 means CE is disabled / not trained yet)
w_ce = 0.0
ce_available = Path(CE_LORA_PATH).exists()
if ce_available and Path(CE_RESULTS).exists():
    with open(CE_RESULTS) as f:
        ce_res = json.load(f)
    w_ce = ce_res["best"]["w_ce"]
    print(f"CE model found: w_ce={w_ce} (PA-nDCG={ce_res['best']['pa_ndcg']})")
elif ce_available:
    w_ce = 0.2  # default blend weight if results not yet computed
    print(f"CE model found (no results file), using w_ce={w_ce}")
else:
    print("No CE model found, using bi-encoder only (w_ce=0.0)")

# ── Phase 1: CE scores (if model available) ────────────────────────────────────

dev_ce = {}
if ce_available and w_ce > 0.0:
    print(f"Loading CE tokenizer from {CE_LORA_PATH}...")
    ce_tok  = AutoTokenizer.from_pretrained(CE_LORA_PATH)
    base    = AutoModelForSequenceClassification.from_pretrained(
        CE_MODEL_NAME, num_labels=1)
    ce_model = PeftModel.from_pretrained(base, CE_LORA_PATH)
    ce_model = ce_model.to(DEVICE)
    ce_model.eval()

    print("Computing CE scores...")
    for idx, (_, row) in enumerate(dev_df.iterrows()):
        body   = str(row.get("article_body", "") or "")
        titles = get_titles(row)
        scores = []
        with torch.no_grad():
            for title in titles:
                enc   = ce_tok(body, title,
                               truncation="only_first", max_length=MAX_LENGTH,
                               padding="max_length", return_tensors="pt")
                iids  = enc["input_ids"].to(DEVICE)
                amask = enc["attention_mask"].to(DEVICE)
                logit = ce_model(input_ids=iids, attention_mask=amask).logits.squeeze()
                scores.append(torch.sigmoid(logit).cpu().item())
        dev_ce[row["id"]] = np.array(scores)
        if (idx + 1) % 10 == 0:
            print(f"  CE scored {idx+1}/{len(dev_df)}")

    del ce_model, base
    import gc; gc.collect()
    torch.cuda.empty_cache()
    print(f"cuda after CE: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── Phase 2: Bi-encoder scores ─────────────────────────────────────────────────

print("Loading fine-tuned BGE-M3 (SentenceTransformer)...")
ft_model = SentenceTransformer(BGEM3_FT_PATH, device=DEVICE)
print("Loading original BGE-M3 (BGEM3FlagModel)...")
orig_bge = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=["cuda:3"])

def ft_scores(body, titles):
    q = ft_model.encode([f"query: {body}"],    normalize_embeddings=True)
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

# ── Phase 3: Generate predictions ─────────────────────────────────────────────

results = []
for idx, (_, row) in enumerate(dev_df.iterrows()):
    row_id = row["id"]
    titles = get_titles(row)
    body   = str(row.get("article_body", "") or "")

    ft_sc   = ft_scores(body, titles)
    orig_sc = orig_scores(body, titles)
    hybrid  = W_FT * minmax(ft_sc) + (1 - W_FT) * minmax(orig_sc)

    if dev_ce and row_id in dev_ce:
        final_sc = w_ce * minmax(dev_ce[row_id]) + (1 - w_ce) * minmax(hybrid)
    else:
        final_sc = hybrid

    ranked_indices = np.argsort(-final_sc)
    ranking = " ".join([f"t{i+1}" for i in ranked_indices])

    results.append({
        "id":     row_id,
        "task_1": ranking,
        "task_2": ranking,
    })

    if (idx + 1) % 10 == 0:
        print(f"  Processed {idx+1}/{len(dev_df)}")

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_FILE, index=False)
print(f"Saved: {OUTPUT_FILE}")
print(f"Sample output:\n{results_df.head()}")
