"""
predict_llm.py  —  multi-GPU LLM listwise ranker + BGE-M3 ensemble
Each GPU loads the fine-tuned Qwen2.5-7B-Instruct (4-bit) and processes its chunk.
LLM ranking is blended with the bi-encoder ensemble for robustness.

Output: test_predictions_llm.csv  (id, task_1, task_2)
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import json, re, numpy as np, pandas as pd, torch, multiprocessing as mp
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel

BASE            = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
N_GPUS          = 4
LLM_BASE        = "/zfs-home/202301034C/Iberlef2026/Grace/models/Qwen2.5-7B-Instruct"
LLM_LORA_PATH   = f"{BASE}/ft_qwen_lora"
BGEM3_FT_PATH   = f"{BASE}/ft_bgem3_lora_large"
CE_MODEL_NAME   = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_LORA_PATH    = f"{BASE}/ft_ce_lora_large"
CE_RESULTS      = f"{BASE}/ft_ce_results_large.json"
TEST_CSV        = f"{BASE}/test_public/test_public.csv"
OUTPUT_FILE     = f"{BASE}/test_predictions_llm.csv"
W_LLM           = 0.6   # blend weight for LLM ranking scores
W_FT            = 0.2
W_DENSE         = 0.9
W_SPARSE        = 0.1
MAX_LENGTH      = 512
MAX_ARTICLE     = 1800
MAX_NEW_TOKENS  = 80
TITLE_COLS      = [f"title_{i}" for i in range(1, 11)]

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
    """Extract t1-t10 tokens from LLM output in order."""
    tokens = re.findall(r'\bt(\d+)\b', text)
    seen, ranked = set(), []
    for t in tokens:
        key = f"t{t}"
        if key not in seen and 1 <= int(t) <= 10:
            seen.add(key); ranked.append(key)
    # fill any missing titles at the end
    for i in range(1, 11):
        if f"t{i}" not in seen:
            ranked.append(f"t{i}")
    return ranked

def llm_ranking_to_scores(ranked):
    """Convert ['t3','t1',...] to a score array indexed by t1..t10."""
    scores = np.zeros(10)
    for pos, tok in enumerate(ranked):
        idx = int(tok[1:]) - 1
        scores[idx] = (10 - pos) / 9.0
    return scores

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


def predict_chunk(rank, chunk_path, temp_output, w_ce):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    print(f"[GPU {rank}] {torch.cuda.get_device_name(rank)}", flush=True)

    chunk_df = pd.read_csv(chunk_path)
    n = len(chunk_df)
    print(f"[GPU {rank}] {n} rows", flush=True)

    # ── Load LLM (4-bit, on this GPU) ─────────────────────────────────────────
    print(f"[GPU {rank}] Loading Qwen2.5-7B (4-bit)…", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(LLM_LORA_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    base_llm  = AutoModelForCausalLM.from_pretrained(
        LLM_BASE, quantization_config=bnb_cfg,
        device_map={"": rank}, trust_remote_code=True)
    llm = PeftModel.from_pretrained(base_llm, LLM_LORA_PATH)
    llm.eval()
    print(f"[GPU {rank}] LLM loaded.", flush=True)

    # ── Load bi-encoder models ─────────────────────────────────────────────────
    ft_model_path = BGEM3_FT_PATH if Path(BGEM3_FT_PATH).exists() else f"{BASE}/ft_bgem3_lora"
    print(f"[GPU {rank}] Loading bi-encoders…", flush=True)
    ft_model = SentenceTransformer(ft_model_path, device=device)
    orig_bge  = BGEM3FlagModel("/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3", use_fp16=True, devices=device)

    # ── Load CE if available ───────────────────────────────────────────────────
    from transformers import XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification
    test_ce = {}
    ce_lora = CE_LORA_PATH if Path(CE_LORA_PATH).exists() else f"{BASE}/ft_ce_lora"
    if Path(ce_lora).exists() and w_ce > 0.0:
        print(f"[GPU {rank}] Loading CE…", flush=True)
        ce_tok   = XLMRobertaTokenizerFast.from_pretrained(ce_lora)
        base_ce  = XLMRobertaForSequenceClassification.from_pretrained(
                       CE_MODEL_NAME, num_labels=1)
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

    # ── Main loop ──────────────────────────────────────────────────────────────
    results = []
    for idx, (_, row) in enumerate(chunk_df.iterrows()):
        row_id = row["id"]
        titles = get_titles(row)
        body   = str(row.get("article_body","") or "")

        # --- LLM ranking ---
        prompt   = make_prompt(row, tokenizer)
        inputs   = tokenizer(prompt, return_tensors="pt",
                             truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            out  = llm.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                do_sample=False, temperature=1.0, pad_token_id=tokenizer.eos_token_id)
        gen_text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
        llm_ranked = parse_llm_ranking(gen_text)
        llm_sc     = llm_ranking_to_scores(llm_ranked)

        # --- Bi-encoder ensemble ---
        ft_sc   = ft_scores(body, titles)
        orig_sc = orig_scores(body, titles)
        hybrid  = W_FT * minmax(ft_sc) + (1 - W_FT) * minmax(orig_sc)

        if test_ce and row_id in test_ce:
            ensemble_sc = w_ce * minmax(test_ce[row_id]) + (1 - w_ce) * minmax(hybrid)
        else:
            ensemble_sc = hybrid

        # --- Blend LLM + ensemble ---
        final_sc = W_LLM * minmax(llm_sc) + (1 - W_LLM) * minmax(ensemble_sc)

        ranking = " ".join([f"t{i+1}" for i in np.argsort(-final_sc)])
        results.append({"id": row_id, "task_1": ranking, "task_2": ranking})

        if (idx+1) % 100 == 0:
            print(f"[GPU {rank}] {idx+1}/{n}", flush=True)

    pd.DataFrame(results).to_csv(temp_output, index=False)
    print(f"[GPU {rank}] Done.", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    n_gpus = min(N_GPUS, torch.cuda.device_count())
    print(f"GPUs: {n_gpus}")

    # CE weight
    w_ce = 0.0
    ce_res_path = CE_RESULTS if Path(CE_RESULTS).exists() else f"{BASE}/ft_ce_results.json"
    ce_lora_path = CE_LORA_PATH if Path(CE_LORA_PATH).exists() else f"{BASE}/ft_ce_lora"
    if Path(ce_lora_path).exists() and Path(ce_res_path).exists():
        with open(ce_res_path) as f:
            cr = json.load(f)
        w_ce = cr["best"]["w_ce"]
        print(f"CE w_ce={w_ce}")
    elif Path(ce_lora_path).exists():
        w_ce = 0.2

    test_df = pd.read_csv(TEST_CSV)
    print(f"Test: {len(test_df)} rows")

    chunks       = np.array_split(test_df, n_gpus)
    chunk_paths  = [f"{BASE}/tmp_llm_chunk_{r}.csv" for r in range(n_gpus)]
    temp_outputs = [f"{BASE}/tmp_llm_pred_{r}.csv"  for r in range(n_gpus)]
    for r, chunk in enumerate(chunks):
        chunk.to_csv(chunk_paths[r], index=False)

    procs = [mp.Process(target=predict_chunk,
                        args=(r, chunk_paths[r], temp_outputs[r], w_ce))
             for r in range(n_gpus)]
    for p in procs: p.start()
    for p in procs: p.join()

    failed = [r for r, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"Workers {failed} failed")

    all_results = pd.concat([pd.read_csv(t) for t in temp_outputs])
    id_order    = test_df["id"].tolist()
    all_results = all_results.set_index("id").loc[id_order].reset_index()
    all_results.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(all_results)} predictions → {OUTPUT_FILE}")
    print(f"Sample:\n{all_results.head()}")

    for path in chunk_paths + temp_outputs:
        Path(path).unlink(missing_ok=True)
