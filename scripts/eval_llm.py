"""
eval_llm.py  —  evaluate fine-tuned LLM+ensemble on val_large.csv
Computes PA-nDCG and macro F1 (top-1 headline classification).
Same blend as predict_llm.py  (W_LLM=0.6, W_FT=0.2, W_CE=0.2).

Output: eval_llm_results.json
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import json, re, math, numpy as np, pandas as pd, torch, multiprocessing as mp
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel
from sklearn.metrics import f1_score, classification_report

BASE           = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
N_GPUS         = 4
LLM_BASE       = "/zfs-home/202301034C/Iberlef2026/Grace/models/Qwen2.5-7B-Instruct"
LLM_LORA_PATH  = f"{BASE}/ft_qwen_lora"
BGEM3_FT_PATH  = f"{BASE}/ft_bgem3_lora_large"
CE_MODEL_NAME  = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_LORA_PATH   = f"{BASE}/ft_ce_lora_large"
CE_RESULTS     = f"{BASE}/ft_ce_results_large.json"
EVAL_CSV       = f"{BASE}/data/val_large.csv"
OUTPUT_FILE    = f"{BASE}/eval_llm_results.json"

W_LLM          = 0.6
W_FT           = 0.2
W_DENSE        = 0.9
W_SPARSE       = 0.1
MAX_LENGTH     = 512
MAX_ARTICLE    = 1800
MAX_NEW_TOKENS = 80
ALPHA          = 0.9
TITLE_COLS     = [f"title_{i}" for i in range(1, 11)]

SYSTEM = (
    "Eres un editor experto de noticias políticas españolas. "
    "Tu tarea es ordenar titulares del MÁS al MENOS adecuado para el artículo dado. "
    "Un buen titular debe reflejar fielmente el hecho principal, mencionar actores "
    "y acciones clave, y ser específico sin ser sensacionalista."
)

def get_titles(row):
    return [str(row.get(c, "") or "") for c in TITLE_COLS]

def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)

def parse_llm_ranking(text):
    tokens = re.findall(r'\bt(\d+)\b', text)
    seen, ranked = set(), []
    for t in tokens:
        key = f"t{t}"
        if key not in seen and 1 <= int(t) <= 10:
            seen.add(key); ranked.append(key)
    for i in range(1, 11):
        if f"t{i}" not in seen:
            ranked.append(f"t{i}")
    return ranked

def llm_ranking_to_scores(ranked):
    scores = np.zeros(10)
    for pos, tok in enumerate(ranked):
        idx = int(tok[1:]) - 1
        scores[idx] = (10 - pos) / 9.0
    return scores

def ndcg(pred, ideal, k=10):
    if not ideal: return 0.0
    ir  = {c: i for i, c in enumerate(ideal)}
    g   = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
    dcg  = sum(g(c) / math.log2(i + 2) for i, c in enumerate(pred[:k]))
    idcg = sum(g(c) / math.log2(i + 2) for i, c in enumerate(ideal[:k]))
    return max(0.0, min(1.0, dcg / idcg)) if idcg > 0 else 0.0

def pa_ndcg(pred_str, true_str):
    pred  = list(dict.fromkeys(pred_str.split()))
    ideal = list(dict.fromkeys(true_str.split()))
    if not ideal or not pred or pred[0] != ideal[0]: return 0.0
    p = [c for c in pred  if c != ideal[0]]
    i = [c for c in ideal if c != ideal[0]]
    return ALPHA + (1 - ALPHA) * ndcg(p, i)

def make_prompt(row, tokenizer):
    body   = str(row.get("article_body", "") or "")[:MAX_ARTICLE]
    titles = "\n".join(f"t{i}: {str(row.get(f'title_{i}','') or '')}"
                       for i in range(1, 11))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": (
            f"Artículo:\n{body}\n\n"
            f"Titulares candidatos:\n{titles}\n\n"
            f"Ordena los titulares del más al menos adecuado. "
            f"Responde SOLO con los identificadores separados por espacio (ej: t3 t1 t7 ...)."
        )},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)


def eval_chunk(rank, chunk_path, temp_output, w_ce):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    print(f"[GPU {rank}] {torch.cuda.get_device_name(rank)}", flush=True)

    chunk_df = pd.read_csv(chunk_path)
    n = len(chunk_df)
    print(f"[GPU {rank}] {n} rows", flush=True)

    # Load LLM
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(LLM_LORA_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    base_llm = AutoModelForCausalLM.from_pretrained(
        LLM_BASE, quantization_config=bnb_cfg,
        device_map={"": rank}, trust_remote_code=True)
    llm = PeftModel.from_pretrained(base_llm, LLM_LORA_PATH)
    llm.eval()
    print(f"[GPU {rank}] LLM loaded.", flush=True)

    # Load bi-encoders
    ft_model_path = BGEM3_FT_PATH if Path(BGEM3_FT_PATH).exists() else f"{BASE}/ft_bgem3_lora"
    ft_model = SentenceTransformer(ft_model_path, device=device)
    orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=device)

    # Load CE
    from transformers import XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification
    test_ce = {}
    ce_lora = CE_LORA_PATH if Path(CE_LORA_PATH).exists() else f"{BASE}/ft_ce_lora"
    if Path(ce_lora).exists() and w_ce > 0.0:
        ce_tok   = XLMRobertaTokenizerFast.from_pretrained(ce_lora)
        base_ce  = XLMRobertaForSequenceClassification.from_pretrained(CE_MODEL_NAME, num_labels=1)
        ce_model = PeftModel.from_pretrained(base_ce, ce_lora).to(device)
        ce_model.eval()
        for idx, (_, row) in enumerate(chunk_df.iterrows()):
            body, titles = str(row.get("article_body","") or ""), get_titles(row)
            scores = []
            with torch.no_grad():
                for title in titles:
                    enc = ce_tok(body, title, truncation="only_first",
                                 max_length=MAX_LENGTH, padding="max_length",
                                 return_tensors="pt")
                    logit = ce_model(input_ids=enc["input_ids"].to(device),
                                     attention_mask=enc["attention_mask"].to(device)
                                     ).logits.squeeze()
                    scores.append(torch.sigmoid(logit).cpu().item())
            test_ce[row["id"]] = np.array(scores)
            if (idx+1) % 500 == 0:
                print(f"[GPU {rank}] CE {idx+1}/{n}", flush=True)
        del ce_model, base_ce
        import gc; gc.collect(); torch.cuda.empty_cache()

    def ft_scores(body, titles):
        q = ft_model.encode([f"query: {body}"], normalize_embeddings=True)
        p = ft_model.encode([f"passage: {t}" for t in titles], normalize_embeddings=True)
        return (q @ p.T)[0]

    def orig_scores(body, titles):
        out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
        q_d  = out["dense_vecs"][0:1]; p_d = out["dense_vecs"][1:]
        ds   = (q_d @ p_d.T)[0]
        sp_q = out["lexical_weights"][0]; sp_p = out["lexical_weights"][1:]
        def sp(qw, pw): return sum(qw[t]*pw[t] for t in qw if t in pw)
        ss   = np.array([sp(sp_q, pp) for pp in sp_p])
        return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

    results = []
    running_pa = []
    for idx, (_, row) in enumerate(chunk_df.iterrows()):
        row_id = row["id"]
        titles = get_titles(row)
        body   = str(row.get("article_body","") or "")
        y_true = str(row.get("y_true","")).strip()

        # LLM ranking
        prompt   = make_prompt(row, tokenizer)
        inputs   = tokenizer(prompt, return_tensors="pt",
                             truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            out = llm.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                               do_sample=False, temperature=1.0,
                               pad_token_id=tokenizer.eos_token_id)
        gen_text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
        llm_ranked = parse_llm_ranking(gen_text)
        llm_sc     = llm_ranking_to_scores(llm_ranked)

        # Bi-encoder ensemble
        ft_sc   = ft_scores(body, titles)
        orig_sc = orig_scores(body, titles)
        hybrid  = W_FT * minmax(ft_sc) + (1 - W_FT) * minmax(orig_sc)

        if test_ce and row_id in test_ce:
            ensemble_sc = w_ce * minmax(test_ce[row_id]) + (1 - w_ce) * minmax(hybrid)
        else:
            ensemble_sc = hybrid

        final_sc = W_LLM * minmax(llm_sc) + (1 - W_LLM) * minmax(ensemble_sc)
        ranking  = " ".join([f"t{i+1}" for i in np.argsort(-final_sc)])

        score = pa_ndcg(ranking, y_true)
        running_pa.append(score)

        results.append({
            "id":     row_id,
            "pred":   ranking,
            "y_true": y_true,
            "pa_ndcg": score,
        })

        if (idx+1) % 100 == 0:
            print(f"[GPU {rank}] {idx+1}/{n}  running PA-nDCG={np.mean(running_pa):.4f}", flush=True)

    pd.DataFrame(results).to_csv(temp_output, index=False)
    print(f"[GPU {rank}] Done — mean PA-nDCG={np.mean(running_pa):.4f}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    n_gpus = min(N_GPUS, torch.cuda.device_count())
    print(f"GPUs: {n_gpus}")

    w_ce = 0.0
    ce_res_path  = CE_RESULTS if Path(CE_RESULTS).exists() else f"{BASE}/ft_ce_results.json"
    ce_lora_path = CE_LORA_PATH if Path(CE_LORA_PATH).exists() else f"{BASE}/ft_ce_lora"
    if Path(ce_lora_path).exists() and Path(ce_res_path).exists():
        with open(ce_res_path) as f:
            cr = json.load(f)
        w_ce = cr["best"]["w_ce"]
        print(f"CE w_ce={w_ce}")
    elif Path(ce_lora_path).exists():
        w_ce = 0.2

    eval_df = pd.read_csv(EVAL_CSV).dropna(subset=["y_true"])
    print(f"Eval set: {len(eval_df)} rows")

    chunks       = np.array_split(eval_df, n_gpus)
    chunk_paths  = [f"{BASE}/tmp_eval_chunk_{r}.csv" for r in range(n_gpus)]
    temp_outputs = [f"{BASE}/tmp_eval_pred_{r}.csv"  for r in range(n_gpus)]
    for r, chunk in enumerate(chunks):
        chunk.to_csv(chunk_paths[r], index=False)

    procs = [mp.Process(target=eval_chunk,
                        args=(r, chunk_paths[r], temp_outputs[r], w_ce))
             for r in range(n_gpus)]
    for p in procs: p.start()
    for p in procs: p.join()

    failed = [r for r, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"Workers {failed} failed")

    all_results = pd.concat([pd.read_csv(t) for t in temp_outputs])

    # ── Metrics ──────────────────────────────────────────────────────────────
    pa   = all_results["pa_ndcg"].mean()
    top1_true = all_results["y_true"].apply(lambda s: s.split()[0])
    top1_pred = all_results["pred"].apply(lambda s: s.split()[0])
    top1_acc  = (top1_true == top1_pred).mean()

    # Macro F1 on top-1 headline selection (10-class classification)
    labels = [f"t{i}" for i in range(1, 11)]
    macro_f1 = f1_score(top1_true, top1_pred, labels=labels, average="macro", zero_division=0)
    print(classification_report(top1_true, top1_pred, labels=labels, zero_division=0))

    print("=" * 50)
    print(f"  PA-nDCG   : {pa:.4f}")
    print(f"  Top-1 acc : {top1_acc:.4f}  ({top1_acc*100:.1f}%)")
    print(f"  Macro F1  : {macro_f1:.4f}  ({macro_f1*100:.1f}%)")
    print(f"  N         : {len(all_results)}")
    print("=" * 50)

    out = {
        "pa_ndcg":  round(pa, 4),
        "top1_acc": round(float(top1_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "n":        len(all_results),
        "w_ce":     w_ce,
        "w_llm":    W_LLM,
    }
    with open(OUTPUT_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved → {OUTPUT_FILE}")

    for path in chunk_paths + temp_outputs:
        Path(path).unlink(missing_ok=True)
