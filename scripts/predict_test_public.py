"""
predict_test_public.py  —  multi-GPU version
Splits test_public.csv across N_GPUS workers (one per GPU) via multiprocessing.

Output: test_predictions.csv  (id, task_1, task_2)
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import json, numpy as np, pandas as pd, torch, multiprocessing as mp
from pathlib import Path
from transformers import XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel

BASE          = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
N_GPUS        = 4
BGEM3_FT_PATH = f"{BASE}/ft_bgem3_lora"
CE_MODEL_NAME = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_LORA_PATH  = f"{BASE}/ft_ce_lora"
CE_RESULTS    = f"{BASE}/ft_ce_results.json"
TEST_CSV      = f"{BASE}/test_public/test_public.csv"
OUTPUT_FILE   = f"{BASE}/test_predictions.csv"
W_FT          = 0.2
W_DENSE       = 0.9
W_SPARSE      = 0.1
MAX_LENGTH    = 512
TITLE_COLS    = [f"title_{i}" for i in range(1, 11)]


def get_titles(row):
    return [str(row.get(c, "") or "") for c in TITLE_COLS]


def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)


def predict_chunk(rank, chunk_path, temp_output, w_ce):
    """Worker: loads all models on cuda:{rank}, processes its chunk, writes temp CSV."""
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    print(f"[GPU {rank}] {torch.cuda.get_device_name(rank)}", flush=True)

    chunk_df = pd.read_csv(chunk_path)
    n = len(chunk_df)
    print(f"[GPU {rank}] {n} rows", flush=True)

    # ── Phase 1: CE scores ────────────────────────────────────────────────────
    test_ce = {}
    if Path(CE_LORA_PATH).exists() and w_ce > 0.0:
        print(f"[GPU {rank}] Loading CE...", flush=True)
        ce_tok   = XLMRobertaTokenizerFast.from_pretrained(CE_LORA_PATH)
        base     = XLMRobertaForSequenceClassification.from_pretrained(
                       CE_MODEL_NAME, num_labels=1)
        ce_model = PeftModel.from_pretrained(base, CE_LORA_PATH).to(device)
        ce_model.eval()

        for idx, (_, row) in enumerate(chunk_df.iterrows()):
            body   = str(row.get("article_body", "") or "")
            titles = get_titles(row)
            scores = []
            with torch.no_grad():
                for title in titles:
                    enc   = ce_tok(body, title, truncation="only_first",
                                   max_length=MAX_LENGTH, padding="max_length",
                                   return_tensors="pt")
                    logit = ce_model(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device)
                    ).logits.squeeze()
                    scores.append(torch.sigmoid(logit).cpu().item())
            test_ce[row["id"]] = np.array(scores)
            if (idx + 1) % 200 == 0:
                print(f"[GPU {rank}] CE {idx+1}/{n}", flush=True)

        del ce_model, base
        import gc; gc.collect()
        torch.cuda.empty_cache()

    # ── Phase 2: Bi-encoder ───────────────────────────────────────────────────
    print(f"[GPU {rank}] Loading bi-encoders...", flush=True)
    ft_model = SentenceTransformer(BGEM3_FT_PATH, device=device)
    orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=device)

    def ft_scores(body, titles):
        q = ft_model.encode([f"query: {body}"],                  normalize_embeddings=True)
        p = ft_model.encode([f"passage: {t}" for t in titles],   normalize_embeddings=True)
        return (q @ p.T)[0]

    def orig_scores(body, titles):
        out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
        q_d  = out["dense_vecs"][0:1];  p_d = out["dense_vecs"][1:]
        ds   = (q_d @ p_d.T)[0]
        sp_q = out["lexical_weights"][0]; sp_p = out["lexical_weights"][1:]
        def sp(qw, pw): return sum(qw[t] * pw[t] for t in qw if t in pw)
        ss   = np.array([sp(sp_q, pp) for pp in sp_p])
        return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

    # ── Phase 3: Generate predictions ─────────────────────────────────────────
    results = []
    for idx, (_, row) in enumerate(chunk_df.iterrows()):
        row_id  = row["id"]
        titles  = get_titles(row)
        body    = str(row.get("article_body", "") or "")

        ft_sc   = ft_scores(body, titles)
        orig_sc = orig_scores(body, titles)
        hybrid  = W_FT * minmax(ft_sc) + (1 - W_FT) * minmax(orig_sc)

        if test_ce and row_id in test_ce:
            final_sc = w_ce * minmax(test_ce[row_id]) + (1 - w_ce) * minmax(hybrid)
        else:
            final_sc = hybrid

        ranking = " ".join([f"t{i+1}" for i in np.argsort(-final_sc)])
        results.append({"id": row_id, "task_1": ranking, "task_2": ranking})

        if (idx + 1) % 200 == 0:
            print(f"[GPU {rank}] Processed {idx+1}/{n}", flush=True)

    pd.DataFrame(results).to_csv(temp_output, index=False)
    print(f"[GPU {rank}] Done — {len(results)} rows saved.", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    n_gpus = min(N_GPUS, torch.cuda.device_count())
    print(f"GPUs available: {torch.cuda.device_count()}  →  using {n_gpus}")

    # Determine CE weight
    w_ce = 0.0
    if Path(CE_LORA_PATH).exists() and Path(CE_RESULTS).exists():
        with open(CE_RESULTS) as f:
            ce_res = json.load(f)
        w_ce = ce_res["best"]["w_ce"]
        print(f"CE model: w_ce={w_ce}  (dev PA-nDCG={ce_res['best']['pa_ndcg']})")
    elif Path(CE_LORA_PATH).exists():
        w_ce = 0.2
        print(f"CE model found (no results file), using w_ce={w_ce}")
    else:
        print("No CE model — bi-encoder only (w_ce=0.0)")

    test_df = pd.read_csv(TEST_CSV)
    print(f"Test set: {len(test_df)} rows → splitting across {n_gpus} GPUs")

    # Write chunks to temp files
    chunks       = np.array_split(test_df, n_gpus)
    chunk_paths  = [f"{BASE}/tmp_chunk_{r}.csv"  for r in range(n_gpus)]
    temp_outputs = [f"{BASE}/tmp_pred_{r}.csv"   for r in range(n_gpus)]
    for r, chunk in enumerate(chunks):
        chunk.to_csv(chunk_paths[r], index=False)

    # Launch one worker per GPU
    procs = []
    for rank in range(n_gpus):
        p = mp.Process(target=predict_chunk,
                       args=(rank, chunk_paths[rank], temp_outputs[rank], w_ce))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    # Check all workers succeeded
    failed = [r for r, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"Workers {failed} failed — check logs")

    # Merge and restore original order
    all_results = pd.concat([pd.read_csv(t) for t in temp_outputs])
    id_order    = test_df["id"].tolist()
    all_results = all_results.set_index("id").loc[id_order].reset_index()
    all_results.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(all_results)} predictions → {OUTPUT_FILE}")
    print(f"Sample:\n{all_results.head()}")

    # Clean up temp files
    for path in chunk_paths + temp_outputs:
        Path(path).unlink(missing_ok=True)
