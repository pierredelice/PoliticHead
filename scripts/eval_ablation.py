"""
eval_ablation.py
================
Runs all model variants on data/val_large.csv (3,206 examples) and
reports PA-nDCG for each, building the ablation table for the paper.

Model ladder (in ascending order of complexity):
  1.  TF-IDF baseline                          (CPU, sklearn)
  2.  BGE-M3 original — dense only             (GPU 0)
  3.  BGE-M3 original — dense+sparse hybrid    (GPU 0)
  4.  BGE-M3 fine-tuned bi-encoder             (GPU 0, ft_bgem3_lora)
  5.  Cross-encoder fine-tuned only            (GPU 0, ft_ce_lora, batched)
  6.  BGE-M3 FT + CE re-ranking                (GPU 0, blend 4+5)
  7.  Qwen2.5-7B QLoRA — LLM only              (all GPUs, ft_qwen_lora)
  8.  Full system  LLM + CE + bi               (blend 7+6)

GPU strategy:
  - Models 1-6 run sequentially on cuda:0 (fast enough)
  - Model 7 (LLM) is split across all N available GPUs via mp.spawn:
      GPU k handles rows k, k+N, k+2N, ...  (stride/interleaved split)
  - Results are merged by row index, then Model 8 blends everything

Output: experiments/eval_ablation_results.json
        prints a markdown table to stdout
"""

import os, re, math, json, time, sys, tempfile
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import pandas as pd
import torch
import gc
from pathlib import Path

BASE       = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
EVAL_CSV   = f"{BASE}/data/val_large.csv"
OUT_JSON   = f"{BASE}/experiments/eval_ablation_results.json"
MAX_CHARS  = 1800
ALPHA      = 0.9

BGE_ORIG      = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-m3"
BGE_FT        = f"{BASE}/ft_bgem3_lora"
CE_MODEL_NAME = "/zfs-home/202301034C/Iberlef2026/Grace/models/baai-bge-reranker"
CE_LORA       = f"{BASE}/ft_ce_listwise_lora"   # ft_ce_lora no longer exists

# All fine-tuned LLMs to evaluate in model-7 section
LLM_SPECS = [
    {"name": "qwen",     "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/Qwen2.5-7B-Instruct",          "lora": f"{BASE}/ft_qwen_lora",         "max_new_tokens": 80},
    {"name": "deepseek", "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/deepseek-r1-distill-qwen-7b",  "lora": f"{BASE}/ft_deepseek_r1_lora",  "max_new_tokens": 512},
    {"name": "llama",    "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/llama-3.1-8b-instruct",        "lora": f"{BASE}/ft_llama3_1_lora",     "max_new_tokens": 80},
    {"name": "glm",      "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/glm-4-9b-chat-hf",             "lora": f"{BASE}/ft_glm4_9b_lora",      "max_new_tokens": 80},
    {"name": "mistral",  "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/mistral-7b-instruct-v0.3",      "lora": f"{BASE}/ft_mistral7b_lora",    "max_new_tokens": 80},
    {"name": "salamandra", "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/salamandra-7b-instruct",     "lora": f"{BASE}/ft_salamandra7b_lora", "max_new_tokens": 80},
    {"name": "teuken",   "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/teuken-7b-instruct-commercial-v0.4", "lora": f"{BASE}/ft_teuken7b_lora", "max_new_tokens": 80},
    {"name": "eurollm",  "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/eurollm-9b-instruct",          "lora": f"{BASE}/ft_eurollm9b_lora",    "max_new_tokens": 80},
    {"name": "nemo",     "base": "/zfs-home/202301034C/Iberlef2026/Grace/models/mistral-nemo-instruct-2407",    "lora": f"{BASE}/ft_mistral_nemo_lora", "max_new_tokens": 80},
]

W_LLM, W_CE, W_FT = 0.6, 0.2, 0.2
W_DENSE, W_SPARSE  = 0.9, 0.1

SYSTEM = (
    "Eres un editor experto de noticias políticas españolas. "
    "Tu tarea es ordenar titulares del MÁS al MENOS adecuado para el artículo dado. "
    "Un buen titular debe reflejar fielmente el hecho principal, mencionar actores "
    "y acciones clave, y ser específico sin ser sensacionalista."
)

# ── Metric helpers ─────────────────────────────────────────────────────────────

def ndcg(pred, ideal, k=10):
    if not ideal: return 0.0
    ir   = {c: i for i, c in enumerate(ideal)}
    g    = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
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

def scores_to_ranking(scores):
    return " ".join(f"t{i+1}" for i in np.argsort(-scores))

def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ── LLM helpers (used by both main and worker) ─────────────────────────────────

ANSWER_SENTINEL = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10"

def make_llm_messages(row):
    body   = str(row.get("article_body", "") or "")[:MAX_CHARS]
    titles = "\n".join(f"t{i}: {str(row.get(f'title_{i}', '') or '')}"
                       for i in range(1, 11))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": (
            f"Artículo:\n{body}\n\nTitulares candidatos:\n{titles}\n\n"
            "Ordena los titulares del más al menos adecuado. "
            "Responde SOLO con los identificadores separados por espacio (ej: t3 t1 t7 ...)."
        )}
    ]

def render_chat(tok, messages, add_generation_prompt: bool = False) -> str:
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

    if getattr(tok, "chat_template", None):
        for candidate in (messages, _without_system(messages), _strict_alternating(messages)):
            try:
                return tok.apply_chat_template(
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

def make_llm_prompt(row, tok):
    msgs = make_llm_messages(row)
    # Derive the inference prefix from the same full chat template used during
    # supervised fine-tuning. This avoids model-specific generation prompt
    # additions such as DeepSeek-R1's <think> block.
    full = render_chat(tok, msgs + [{"role": "assistant", "content": ANSWER_SENTINEL}],
                       add_generation_prompt=False)
    answer_start = full.rfind(ANSWER_SENTINEL)
    if answer_start < 0:
        return render_chat(tok, msgs, add_generation_prompt=True)
    return full[:answer_start]

def parse_llm(text, titles=None):
    raw = str(text).lower()

    def _build(tokens):
        seen, ranked = set(), []
        for t in tokens:
            try:
                idx = int(t)
            except ValueError:
                continue
            k = f"t{idx}"
            if k not in seen and 1 <= idx <= 10:
                seen.add(k); ranked.append(k)
        return ranked

    def _complete(ranked):
        for i in range(1, 11):
            k = f"t{i}"
            if k not in ranked:
                ranked.append(k)
        return ranked

    def _norm(s):
        s = str(s).lower()
        s = re.sub(r"[^\w\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def _from_title_text():
        if not titles:
            return []
        norm_raw = _norm(raw)
        if not norm_raw:
            return []

        hits = []
        for i, title in enumerate(titles, start=1):
            norm_title = _norm(title)
            if not norm_title:
                continue
            words = norm_title.split()
            key = " ".join(words[:8]) if len(words) >= 5 else norm_title
            if len(key) < 18:
                continue
            pos = norm_raw.find(key)
            if pos >= 0:
                hits.append((pos, f"t{i}"))

        ranked, seen = [], set()
        for _, tok in sorted(hits, key=lambda x: x[0]):
            if tok not in seen:
                seen.add(tok)
                ranked.append(tok)
        return ranked

    def _mixed_tokens(segment):
        # Accept both "t7" and bare "7" inside a ranking-like segment.  This
        # repairs outputs such as "t3, t10, ..., t8, 7, 5, 9" without letting
        # arbitrary years or counts dominate the whole response.
        return re.findall(r'(?<![a-z0-9_])(?:t\s*)?(10|[1-9])(?![a-z0-9_])',
                          segment)

    # 1. After </think> (DeepSeek-R1 clean answer)
    if "</think>" in raw:
        after = raw.split("</think>", 1)[1].strip()
        toks = _mixed_tokens(after[:500])
        if len({t for t in toks if 1 <= int(t) <= 10}) >= 3:
            return _complete(_build(toks))

    # 2. First ranking-like segment with ≥8 unique valid titles.
    for segment in re.split(r'[\n\r]+|(?<=[.!?])\s+', raw[:1200]):
        toks = _mixed_tokens(segment)
        if len({t for t in toks if 1 <= int(t) <= 10}) >= 8:
            return _complete(_build(toks))

    # 3. All explicit t-tokens in order
    toks = re.findall(r'\bt(\d+)\b', raw)
    ranked = _build(toks)
    if len(ranked) >= 3:
        return _complete(ranked)

    # 4. Headline-text fallback (models that output full titles instead of tX ids)
    ranked = _from_title_text()
    if len(ranked) >= 3:
        return _complete(ranked)

    # 5. Bare-number fallback
    return _complete(_build(re.findall(r'\b(\d+)\b', raw)))

def llm_to_scores(ranked):
    s = np.zeros(10)
    for pos, tok in enumerate(ranked):
        s[int(tok[1:]) - 1] = (10 - pos) / 9.0
    return s

# ── LLM worker (spawned per GPU) ───────────────────────────────────────────────

def _llm_worker(rank, n_gpus, eval_csv, llm_base_path, llm_lora_path, max_new_tokens, tmp_dir):
    """
    Runs on GPU `rank`. Processes rows: rank, rank+n_gpus, rank+2*n_gpus, ...
    Saves {str(row_idx): [10 floats]} to tmp_dir/llm_rank{rank}.json
    """
    import os, re, json, math, gc
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    os.environ["HF_HUB_OFFLINE"]      = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_TF"]               = "0"
    os.environ["USE_FLAX"]             = "0"

    device = f"cuda:{rank}"
    print(f"  [GPU {rank}] starting on {device}", flush=True)

    df = pd.read_csv(eval_csv).dropna(subset=["y_true"]).reset_index(drop=True)
    indices = list(range(rank, len(df), n_gpus))

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    tok = AutoTokenizer.from_pretrained(llm_base_path, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        llm_base_path, quantization_config=bnb,
        device_map={"": rank}, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, llm_lora_path)
    model.eval()
    print(f"  [GPU {rank}] model loaded — {len(indices)} rows to process", flush=True)

    out = {}
    for step, idx in enumerate(indices):
        row    = df.iloc[idx]
        prompt = make_llm_prompt(row, tok)
        inp    = tok(prompt, return_tensors="pt", truncation=True,
                     max_length=2048).to(device)
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][inp["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        titles = [str(row.get(f"title_{i}", "") or "") for i in range(1, 11)]
        out[str(idx)] = llm_to_scores(parse_llm(text, titles)).tolist()
        if (step + 1) % 200 == 0:
            print(f"  [GPU {rank}] {step+1}/{len(indices)} rows done", flush=True)

    out_path = os.path.join(tmp_dir, f"llm_rank{rank}.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"  [GPU {rank}] saved → {out_path}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    N_GPUS  = torch.cuda.device_count() or 1
    DEVICE  = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading eval data: {EVAL_CSV}")
    df = pd.read_csv(EVAL_CSV).dropna(subset=["y_true"]).reset_index(drop=True)
    print(f"  {len(df)} examples  |  available GPUs: {N_GPUS}\n")

    results = {}

    # ── 1. TF-IDF BASELINE ───────────────────────────────────────────────────
    print("=" * 60)
    print("Model 1: TF-IDF baseline")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    t0 = time.time()
    tfidf_all = []
    for _, row in df.iterrows():
        body   = str(row.get("article_body", "") or "")[:MAX_CHARS]
        titles = [str(row.get(f"title_{i}", "") or "") for i in range(1, 11)]
        try:
            vec   = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                    max_features=50_000, sublinear_tf=True)
            tfidf = vec.fit_transform([body] + titles)
            sims  = cos_sim(tfidf[0:1], tfidf[1:]).flatten()
        except Exception:
            sims = np.zeros(10)
        tfidf_all.append(sims)

    tfidf_pa   = [pa_ndcg(scores_to_ranking(s), str(df.iloc[i]["y_true"]).strip())
                  for i, s in enumerate(tfidf_all)]
    mean_tfidf = float(np.mean(tfidf_pa))
    top1_tfidf = float(np.mean([s >= ALPHA for s in tfidf_pa]))
    print(f"  [TF-IDF] PA-nDCG={mean_tfidf:.4f}  top-1={top1_tfidf:.4f}  "
          f"({time.time()-t0:.1f}s)", flush=True)
    results["tfidf"] = {"pa_ndcg": round(mean_tfidf, 4), "top1_acc": round(top1_tfidf, 4),
                        "label": "TF-IDF baseline"}

    # ── 2 & 3. BGE-M3 ORIGINAL (dense / hybrid) ──────────────────────────────
    print("\n" + "=" * 60)
    print("Models 2 & 3: BGE-M3 original (dense / hybrid)")
    from FlagEmbedding import BGEM3FlagModel

    bge_orig = BGEM3FlagModel(BGE_ORIG, use_fp16=True, devices=DEVICE)
    dense_scores_all, hybrid_scores_all = [], []

    for idx, (_, row) in enumerate(df.iterrows()):
        body   = str(row.get("article_body", "") or "")[:MAX_CHARS]
        titles = [str(row.get(f"title_{i}", "") or "") for i in range(1, 11)]
        enc    = bge_orig.encode([body] + titles, return_dense=True, return_sparse=True)
        q_d, p_d = enc["dense_vecs"][0:1], enc["dense_vecs"][1:]
        ds       = (q_d @ p_d.T)[0]
        sp_q, sp_p = enc["lexical_weights"][0], enc["lexical_weights"][1:]
        sp = np.array([sum(sp_q[t] * sp_p[j][t] for t in sp_q if t in sp_p[j])
                       for j in range(10)])
        dense_scores_all.append(ds.copy())
        hybrid_scores_all.append(W_DENSE * minmax(ds) + W_SPARSE * minmax(sp))
        if (idx + 1) % 500 == 0:
            print(f"  [BGE-M3 orig] {idx+1}/{len(df)}", flush=True)

    dense_pa  = [pa_ndcg(scores_to_ranking(s), str(df.iloc[i]["y_true"]).strip())
                 for i, s in enumerate(dense_scores_all)]
    hybrid_pa = [pa_ndcg(scores_to_ranking(s), str(df.iloc[i]["y_true"]).strip())
                 for i, s in enumerate(hybrid_scores_all)]
    mean_dense,  top1_dense  = float(np.mean(dense_pa)),  float(np.mean([s >= ALPHA for s in dense_pa]))
    mean_hybrid, top1_hybrid = float(np.mean(hybrid_pa)), float(np.mean([s >= ALPHA for s in hybrid_pa]))
    print(f"  [BGE-M3 dense]  PA-nDCG={mean_dense:.4f}  top-1={top1_dense:.4f}", flush=True)
    print(f"  [BGE-M3 hybrid] PA-nDCG={mean_hybrid:.4f}  top-1={top1_hybrid:.4f}", flush=True)
    results["bgem3_dense"]  = {"pa_ndcg": round(mean_dense, 4),  "top1_acc": round(top1_dense, 4),
                                "label": "BGE-M3 original (dense)"}
    results["bgem3_hybrid"] = {"pa_ndcg": round(mean_hybrid, 4), "top1_acc": round(top1_hybrid, 4),
                                "label": "BGE-M3 original (dense+sparse hybrid)"}
    del bge_orig; free_gpu()

    # ── 4. BGE-M3 FINE-TUNED bi-encoder ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("Model 4: BGE-M3 fine-tuned bi-encoder")
    from sentence_transformers import SentenceTransformer

    ft_bge = SentenceTransformer(BGE_FT, device=DEVICE)
    bge_ft_scores_all = []
    t0 = time.time()

    for idx, (_, row) in enumerate(df.iterrows()):
        body   = str(row.get("article_body", "") or "")[:MAX_CHARS]
        titles = [str(row.get(f"title_{i}", "") or "") for i in range(1, 11)]
        q = ft_bge.encode([f"query: {body}"], normalize_embeddings=True)
        p = ft_bge.encode([f"passage: {t}" for t in titles], normalize_embeddings=True)
        bge_ft_scores_all.append((q @ p.T)[0])
        if (idx + 1) % 500 == 0:
            print(f"  [BGE-M3 FT] {idx+1}/{len(df)}", flush=True)

    ft_pa  = [pa_ndcg(scores_to_ranking(s), str(df.iloc[i]["y_true"]).strip())
              for i, s in enumerate(bge_ft_scores_all)]
    mean_ft_bge = float(np.mean(ft_pa))
    top1_ft_bge = float(np.mean([s >= ALPHA for s in ft_pa]))
    print(f"  [BGE-M3 FT] PA-nDCG={mean_ft_bge:.4f}  top-1={top1_ft_bge:.4f}  "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    results["bgem3_ft"] = {"pa_ndcg": round(mean_ft_bge, 4), "top1_acc": round(top1_ft_bge, 4),
                           "label": "BGE-M3 fine-tuned bi-encoder"}
    del ft_bge; free_gpu()

    # ── 5. CROSS-ENCODER fine-tuned (batched: 10 titles per forward pass) ─────
    print("\n" + "=" * 60)
    print("Model 5: Cross-encoder fine-tuned (ft_ce_lora) — batched")
    from transformers import XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification
    from peft import PeftModel

    ce_tok   = XLMRobertaTokenizerFast.from_pretrained(CE_LORA)
    base_ce  = XLMRobertaForSequenceClassification.from_pretrained(CE_MODEL_NAME, num_labels=1)
    ce_model = PeftModel.from_pretrained(base_ce, CE_LORA).to(DEVICE)
    ce_model.eval()

    ce_scores_all = []
    t0 = time.time()
    for idx, (_, row) in enumerate(df.iterrows()):
        body   = str(row.get("article_body", "") or "")[:MAX_CHARS]
        titles = [str(row.get(f"title_{i}", "") or "") for i in range(1, 11)]
        # Batch all 10 (body, title) pairs in a single forward pass
        enc = ce_tok(
            [body] * 10, titles,
            truncation="only_first", max_length=512,
            padding=True, return_tensors="pt"
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = ce_model(**enc).logits.squeeze(-1)   # (10,)
        ce_scores_all.append(torch.sigmoid(logits).cpu().numpy())
        if (idx + 1) % 500 == 0:
            pa_so_far = [pa_ndcg(scores_to_ranking(ce_scores_all[j]),
                                 str(df.iloc[j]["y_true"]).strip())
                         for j in range(len(ce_scores_all))]
            print(f"  [CE] {idx+1}/{len(df)}  "
                  f"running PA-nDCG={np.mean(pa_so_far):.4f}", flush=True)

    del ce_model, base_ce; free_gpu()

    ce_pa    = [pa_ndcg(scores_to_ranking(s), str(df.iloc[i]["y_true"]).strip())
                for i, s in enumerate(ce_scores_all)]
    mean_ce  = float(np.mean(ce_pa))
    top1_ce  = float(np.mean([s >= ALPHA for s in ce_pa]))
    print(f"  [CE only] PA-nDCG={mean_ce:.4f}  top-1={top1_ce:.4f}  "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    results["ce_only"] = {"pa_ndcg": round(mean_ce, 4), "top1_acc": round(top1_ce, 4),
                          "label": "Cross-encoder fine-tuned only"}

    # ── 6. BGE-M3 FT + CE blend (no LLM) ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("Model 6: BGE-M3 FT + CE re-ranking blend (no LLM)")

    blend6_pa = []
    for i in range(len(df)):
        orig   = minmax(hybrid_scores_all[i])
        ft_b   = minmax(bge_ft_scores_all[i])
        hybrid = W_FT * ft_b + (1 - W_FT) * orig
        final  = W_CE * minmax(ce_scores_all[i]) + (1 - W_CE) * minmax(hybrid)
        blend6_pa.append(pa_ndcg(scores_to_ranking(final),
                                  str(df.iloc[i]["y_true"]).strip()))

    mean_blend6 = float(np.mean(blend6_pa))
    top1_blend6 = float(np.mean([s >= ALPHA for s in blend6_pa]))
    print(f"  [BGE-M3 FT + CE] PA-nDCG={mean_blend6:.4f}  top-1={top1_blend6:.4f}", flush=True)
    results["bgem3ft_ce"] = {"pa_ndcg": round(mean_blend6, 4), "top1_acc": round(top1_blend6, 4),
                             "label": "BGE-M3 FT + CE re-ranking (no LLM)"}

    # ── 7. LLM only — one model at a time, split across all GPUs ─────────────
    # Each LLM runs sequentially; within each, rows are striped across N GPUs.
    best_llm_name   = None
    best_llm_scores = None

    for spec in LLM_SPECS:
        llm_name       = spec["name"]
        llm_base_path  = spec["base"]
        llm_lora_path  = spec["lora"]
        max_new_tokens = spec["max_new_tokens"]

        if not Path(llm_base_path).exists():
            print(f"\n  [SKIP] {llm_name} — base not found: {llm_base_path}", flush=True)
            continue

        if not Path(llm_lora_path).exists():
            print(f"\n  [SKIP] {llm_name} — lora not found: {llm_lora_path}", flush=True)
            continue

        print("\n" + "=" * 60, flush=True)
        print(f"Model 7 ({llm_name}): LLM only — {N_GPUS} GPU(s)  "
              f"max_new_tokens={max_new_tokens}", flush=True)

        tmp_dir = tempfile.mkdtemp(prefix=f"ablation_{llm_name}_")
        mp.spawn(
            _llm_worker,
            args=(N_GPUS, EVAL_CSV, llm_base_path, llm_lora_path,
                  max_new_tokens, tmp_dir),
            nprocs=N_GPUS,
            join=True,
        )

        llm_scores = [None] * len(df)
        for rank in range(N_GPUS):
            with open(os.path.join(tmp_dir, f"llm_rank{rank}.json")) as f:
                for idx_str, sc in json.load(f).items():
                    llm_scores[int(idx_str)] = np.array(sc)

        llm_pa   = [pa_ndcg(scores_to_ranking(llm_scores[i]),
                             str(df.iloc[i]["y_true"]).strip())
                    for i in range(len(df))]
        mean_llm = float(np.mean(llm_pa))
        top1_llm = float(np.mean([s >= ALPHA for s in llm_pa]))
        print(f"  [{llm_name} only] PA-nDCG={mean_llm:.4f}  top-1={top1_llm:.4f}", flush=True)
        results[f"llm_{llm_name}"] = {
            "pa_ndcg":  round(mean_llm, 4),
            "top1_acc": round(top1_llm, 4),
            "label":    f"{llm_name.capitalize()} QLoRA (LLM only)",
        }

        # ── Full system for this LLM ──────────────────────────────────────────
        full_pa = []
        for i in range(len(df)):
            orig   = minmax(hybrid_scores_all[i])
            ft_b   = minmax(bge_ft_scores_all[i])
            hybrid_i = W_FT * ft_b + (1 - W_FT) * orig
            ens    = W_CE * minmax(ce_scores_all[i]) + (1 - W_CE) * minmax(hybrid_i)
            final  = W_LLM * minmax(llm_scores[i]) + (1 - W_LLM) * minmax(ens)
            full_pa.append(pa_ndcg(scores_to_ranking(final),
                                   str(df.iloc[i]["y_true"]).strip()))

        mean_full = float(np.mean(full_pa))
        top1_full = float(np.mean([s >= ALPHA for s in full_pa]))
        print(f"  [{llm_name} + ensemble] PA-nDCG={mean_full:.4f}  top-1={top1_full:.4f}", flush=True)
        results[f"full_{llm_name}"] = {
            "pa_ndcg":  round(mean_full, 4),
            "top1_acc": round(top1_full, 4),
            "label":    f"{llm_name.capitalize()} + CE + BGE-M3 FT (full system)",
        }

        if best_llm_scores is None or mean_llm > results.get(f"llm_{best_llm_name}", {}).get("pa_ndcg", -1):
            best_llm_name   = llm_name
            best_llm_scores = llm_scores

    # ── SUMMARY TABLE ─────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(f"{'Model':<43} {'PA-nDCG':>8} {'Top-1':>7}")
    print("-" * 68)
    # Fixed rows first
    for k in ["tfidf", "bgem3_dense", "bgem3_hybrid", "bgem3_ft", "ce_only", "bgem3ft_ce"]:
        if k in results:
            r = results[k]
            print(f"  {r['label']:<41} {r['pa_ndcg']:>8.4f} {r['top1_acc']:>7.4f}")
    # One row per LLM (solo + ensemble)
    for spec in LLM_SPECS:
        name = spec["name"]
        for suffix in [f"llm_{name}", f"full_{name}"]:
            if suffix in results:
                r = results[suffix]
                print(f"  {r['label']:<41} {r['pa_ndcg']:>8.4f} {r['top1_acc']:>7.4f}")
    print("=" * 68)

    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({"n": len(df), "n_gpus": N_GPUS, "models": results}, f, indent=2)
    print(f"\nSaved → {OUT_JSON}")
