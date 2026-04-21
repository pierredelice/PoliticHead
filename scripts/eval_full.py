"""
eval_full.py  —  multi-GPU evaluation on test_public/train_public.csv (16 030 labeled examples)
Reports PA-nDCG for the current ensemble to measure the true gap vs leaderboard.
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import json, math, numpy as np, pandas as pd, torch, multiprocessing as mp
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
EVAL_CSV      = f"{BASE}/test_public/train_public.csv"
OUTPUT_FILE   = f"{BASE}/eval_full_results.json"
W_FT          = 0.2
W_DENSE       = 0.9
W_SPARSE      = 0.1
MAX_LENGTH    = 512
ALPHA         = 0.9
TITLE_COLS    = [f"title_{i}" for i in range(1, 11)]


def get_titles(row):
    return [str(row.get(c, "") or "") for c in TITLE_COLS]


def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)


def parse_rank(s):
    return [t.strip() for t in str(s).split() if t.strip()]


def unique_cols(toks):
    seen, out = set(), []
    for t in toks:
        if t not in seen:
            seen.add(t); out.append(t)
    return out


def ndcg(pred, ideal, k=10):
    if not ideal: return 0.0
    ir   = {c: i for i, c in enumerate(ideal)}
    g    = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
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


def eval_chunk(rank, chunk_path, temp_output, w_ce):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    print(f"[GPU {rank}] {torch.cuda.get_device_name(rank)}", flush=True)

    chunk_df = pd.read_csv(chunk_path)
    n = len(chunk_df)
    print(f"[GPU {rank}] {n} rows", flush=True)

    # Phase 1: CE scores
    test_ce = {}
    if Path(CE_LORA_PATH).exists() and w_ce > 0.0:
        print(f"[GPU {rank}] Loading CE...", flush=True)
        ce_tok   = XLMRobertaTokenizerFast.from_pretrained(CE_LORA_PATH)
        base     = XLMRobertaForSequenceClassification.from_pretrained(
                       CE_MODEL_NAME, num_labels=1)
        ce_model = PeftModel.from_pretrained(base, CE_LORA_PATH).to(device)
        ce_model.eval()
        for idx, (_, row) in enumerate(chunk_df.iterrows()):
            body, titles = str(row.get("article_body", "") or ""), get_titles(row)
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
            if (idx + 1) % 500 == 0:
                print(f"[GPU {rank}] CE {idx+1}/{n}", flush=True)
        del ce_model, base
        import gc; gc.collect(); torch.cuda.empty_cache()

    # Phase 2: Bi-encoders
    print(f"[GPU {rank}] Loading bi-encoders...", flush=True)
    ft_model = SentenceTransformer(BGEM3_FT_PATH, device=device)
    orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=device)

    def ft_scores(body, titles):
        q = ft_model.encode([f"query: {body}"],                 normalize_embeddings=True)
        p = ft_model.encode([f"passage: {t}" for t in titles],  normalize_embeddings=True)
        return (q @ p.T)[0]

    def orig_scores(body, titles):
        out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
        q_d  = out["dense_vecs"][0:1]; p_d = out["dense_vecs"][1:]
        ds   = (q_d @ p_d.T)[0]
        sp_q = out["lexical_weights"][0]; sp_p = out["lexical_weights"][1:]
        def sp(qw, pw): return sum(qw[t] * pw[t] for t in qw if t in pw)
        ss   = np.array([sp(sp_q, pp) for pp in sp_p])
        return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

    # Phase 3: Score and evaluate
    records = []
    for idx, (_, row) in enumerate(chunk_df.iterrows()):
        row_id = row["id"]
        titles = get_titles(row)
        body   = str(row.get("article_body", "") or "")

        ft_sc   = ft_scores(body, titles)
        orig_sc = orig_scores(body, titles)
        hybrid  = W_FT * minmax(ft_sc) + (1 - W_FT) * minmax(orig_sc)

        if test_ce and row_id in test_ce:
            final_sc = w_ce * minmax(test_ce[row_id]) + (1 - w_ce) * minmax(hybrid)
        else:
            final_sc = hybrid

        pred_rank   = [f"t{i+1}" for i in np.argsort(-final_sc)]
        true_rank   = parse_rank(row.get("y_true", ""))
        score       = pa_ndcg(pred_rank, true_rank)
        top1_correct = int(unique_cols(pred_rank)[0] == unique_cols(true_rank)[0]) if true_rank else 0

        records.append({"id": row_id, "pa_ndcg": score, "top1": top1_correct})

        if (idx + 1) % 500 == 0:
            so_far = [r["pa_ndcg"] for r in records]
            print(f"[GPU {rank}] {idx+1}/{n}  running PA-nDCG={np.mean(so_far):.4f}", flush=True)

    pd.DataFrame(records).to_csv(temp_output, index=False)
    print(f"[GPU {rank}] Done — mean PA-nDCG={np.mean([r['pa_ndcg'] for r in records]):.4f}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    n_gpus = min(N_GPUS, torch.cuda.device_count())
    print(f"GPUs: {n_gpus}  |  Eval CSV: {EVAL_CSV}")

    w_ce = 0.0
    if Path(CE_LORA_PATH).exists() and Path(CE_RESULTS).exists():
        with open(CE_RESULTS) as f:
            ce_res = json.load(f)
        w_ce = ce_res["best"]["w_ce"]
        print(f"CE: w_ce={w_ce}  (dev PA-nDCG={ce_res['best']['pa_ndcg']})")
    elif Path(CE_LORA_PATH).exists():
        w_ce = 0.2
    else:
        print("No CE model — bi-encoder only")

    eval_df = pd.read_csv(EVAL_CSV)
    print(f"Eval set: {len(eval_df)} rows")

    chunks       = np.array_split(eval_df, n_gpus)
    chunk_paths  = [f"{BASE}/tmp_eval_chunk_{r}.csv" for r in range(n_gpus)]
    temp_outputs = [f"{BASE}/tmp_eval_out_{r}.csv"   for r in range(n_gpus)]
    for r, chunk in enumerate(chunks):
        chunk.to_csv(chunk_paths[r], index=False)

    procs = []
    for rank in range(n_gpus):
        p = mp.Process(target=eval_chunk,
                       args=(rank, chunk_paths[rank], temp_outputs[rank], w_ce))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    failed = [r for r, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"Workers {failed} failed")

    all_records = pd.concat([pd.read_csv(t) for t in temp_outputs])
    pa  = all_records["pa_ndcg"].mean()
    t1  = all_records["top1"].mean()
    zero_pct = (all_records["pa_ndcg"] == 0).mean()

    print(f"\n{'='*50}")
    print(f"  PA-nDCG  : {pa:.4f}")
    print(f"  Top-1 acc: {t1:.1%}")
    print(f"  Zero score (wrong top-1): {zero_pct:.1%}")
    print(f"  N        : {len(all_records)}")
    print(f"{'='*50}")

    result = {"pa_ndcg": round(pa, 4), "top1": round(t1, 4),
              "zero_pct": round(zero_pct, 4), "n": len(all_records), "w_ce": w_ce}
    with open(OUTPUT_FILE, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {OUTPUT_FILE}")

    for path in chunk_paths + temp_outputs:
        Path(path).unlink(missing_ok=True)
