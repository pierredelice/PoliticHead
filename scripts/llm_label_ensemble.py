"""
llm_label_ensemble.py
=====================
Generates pseudo-labels for test_public using 3 LLMs + Borda-count aggregation.

Architecture
------------
  Model A  →  ranking_A  ─┐
  Model B  →  ranking_B  ──→  Borda count  →  consensus ranking
  Model C  →  ranking_C  ─┘

Borda count: position i (0-indexed) in a ranking gets score (9-i).
Sum across models → sort descending → consensus ranking.
Top-1 tie-break: majority vote on first position.

Three model backends supported
-------------------------------
  "ollama"  – Ollama REST API  (gpt-oss:120b-cloud, deepseek-r1, llama3.2, …)
  "local"   – local Qwen2.5-7B-Instruct via transformers + 4-bit QLoRA

Outputs
-------
  llm_ensemble_cache.json          incremental progress (resume on restart)
  pseudo_labels_test.csv           id, task_1, task_2  (4 912 rows)
  pseudo_labels_train_eval.csv     id, y_true, pred_A, pred_B, pred_C, borda
                                   (on labeled train set, for quality audit)
"""

import os, re, json, time, math, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np, pandas as pd, requests, torch
from typing import List, Dict, Optional

# ── Config ─────────────────────────────────────────────────────────────────────
BASE         = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
OLLAMA_URL   = "http://localhost:11434"
TITLE_COLS   = [f"title_{i}" for i in range(1, 11)]
MAX_ARTICLE  = 1500    # chars sent to each LLM
MAX_RETRIES  = 2
ALPHA        = 0.9

# ── CLI args ───────────────────────────────────────────────────────────────────
_p = argparse.ArgumentParser()
_p.add_argument("--test_csv",    default=f"{BASE}/test_public/test_public.csv")
_p.add_argument("--train_csv",   default=f"{BASE}/data/train_large.csv",
                help="labeled set for quality audit (optional)")
_p.add_argument("--output_test", default=f"{BASE}/pseudo_labels_test.csv")
_p.add_argument("--output_eval", default=f"{BASE}/pseudo_labels_train_eval.csv")
_p.add_argument("--cache_file",  default=f"{BASE}/llm_ensemble_cache.json")
_p.add_argument("--ollama_url",  default=OLLAMA_URL)
_p.add_argument("--model_a",     default="gpt-oss:120b-cloud")
_p.add_argument("--model_b",     default="deepseek-r1:latest")
_p.add_argument("--model_c",     default="local:Qwen2.5-7B-Instruct",
                help="'local:<name>' uses Grace/models/<name>, else Ollama model name")
_p.add_argument("--workers",     type=int, default=4,
                help="parallel Ollama API threads")
_p.add_argument("--audit_n",     type=int, default=500,
                help="rows from train_csv to audit model quality (0=skip)")
args = _p.parse_args()

# ── Prompt ─────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Eres un editor experto de noticias políticas españolas. "
    "Tu tarea es ordenar titulares del MÁS al MENOS adecuado para el artículo dado."
)

RANK_TEMPLATE = """\
Lee el siguiente artículo y los 10 titulares candidatos.
Ordena los titulares del MÁS al MENOS adecuado.

Un buen titular debe:
- Reflejar fielmente el hecho principal del artículo
- Mencionar los actores políticos y acciones más importantes
- Ser específico, no genérico ni sensacionalista

ARTÍCULO:
{article}

TITULARES CANDIDATOS:
{headlines}

INSTRUCCIÓN ESTRICTA: Responde ÚNICAMENTE con esta línea (sin texto adicional):
RANKING: t? t? t? t? t? t? t? t? t? t?"""

def build_prompt(row) -> str:
    article  = str(row.get("article_body", "") or "").strip()[:MAX_ARTICLE]
    headlines = "\n".join(
        f"t{i}: {str(row.get(f'title_{i}', '') or '')}"
        for i in range(1, 11)
    )
    return RANK_TEMPLATE.format(article=article, headlines=headlines)

def parse_ranking(text: str) -> List[str]:
    """Extract t1-t10 tokens in order; fill missing at tail."""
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

# ── Borda count aggregation ────────────────────────────────────────────────────
def borda_aggregate(rankings: List[List[str]]) -> List[str]:
    """
    Aggregate multiple rankings via Borda count.
    Position i (0-indexed) gets score (9-i).
    Ties broken by majority-vote on top-1, then by model A preference.
    """
    scores: Dict[str, float] = {f"t{i}": 0.0 for i in range(1, 11)}
    for ranking in rankings:
        for pos, tok in enumerate(ranking[:10]):
            scores[tok] = scores.get(tok, 0.0) + (9 - pos)

    # Top-1 majority vote override
    top1_votes = [r[0] for r in rankings if r]
    majority_top1 = max(set(top1_votes), key=top1_votes.count)
    vote_count    = top1_votes.count(majority_top1)

    sorted_toks = sorted(scores, key=lambda t: -scores[t])

    if vote_count >= 2 and sorted_toks[0] != majority_top1:
        # Majority agreed on a different top-1 than Borda — honour the majority
        sorted_toks.remove(majority_top1)
        sorted_toks.insert(0, majority_top1)

    return sorted_toks

# ── PA-nDCG helper (for audit) ─────────────────────────────────────────────────
def ndcg(pred, ideal, k=10):
    if not ideal: return 0.0
    ir  = {c: i for i, c in enumerate(ideal)}
    g   = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
    dcg  = sum(g(c) / math.log2(i + 2) for i, c in enumerate(pred[:k]))
    idcg = sum(g(c) / math.log2(i + 2) for i, c in enumerate(ideal[:k]))
    return max(0.0, min(1.0, dcg / idcg)) if idcg > 0 else 0.0

def pa_ndcg(pred_str: str, true_str: str) -> float:
    pred  = list(dict.fromkeys(pred_str.split()))
    ideal = list(dict.fromkeys(true_str.split()))
    if not ideal or not pred or pred[0] != ideal[0]: return 0.0
    p = [c for c in pred  if c != ideal[0]]
    i = [c for c in ideal if c != ideal[0]]
    return ALPHA + (1 - ALPHA) * ndcg(p, i)

# ── Ollama backend ─────────────────────────────────────────────────────────────
def ollama_rank(row, model: str, base_url: str, retries: int = MAX_RETRIES) -> List[str]:
    prompt = build_prompt(row)
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system",  "content": SYSTEM_PROMPT},
                        {"role": "user",    "content": prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 4096,   # deepseek-r1 needs room for <think>
                },
                timeout=300,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            # Strip DeepSeek-R1 <think>…</think> reasoning block
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
            ranked = parse_ranking(text)
            if len(set(ranked)) == 10:
                return ranked
        except Exception as e:
            if attempt == retries:
                print(f"  [WARN] Ollama {model} failed after {retries+1} attempts: {e}")
    # fallback: identity order
    return [f"t{i}" for i in range(1, 11)]

# ── Local Qwen backend ─────────────────────────────────────────────────────────
_local_model  = None
_local_tok    = None
_local_device = "cuda" if torch.cuda.is_available() else "cpu"
_local_lock   = threading.Lock()

def _load_local_model(model_name: str):
    global _local_model, _local_tok
    if _local_model is not None:
        return
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    path = f"/zfs-home/202301034C/Iberlef2026/Grace/models/{model_name}"
    print(f"Loading local model from {path} …")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
    )
    _local_tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    _local_tok.pad_token = _local_tok.eos_token
    _local_model = AutoModelForCausalLM.from_pretrained(
        path, quantization_config=bnb, device_map="auto", trust_remote_code=True)
    _local_model.eval()
    print("Local model ready.")

def local_rank(row, model_name: str) -> List[str]:
    with _local_lock:
        _load_local_model(model_name)
    from transformers import AutoTokenizer
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": build_prompt(row)},
    ]
    prompt_text = _local_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = _local_tok(prompt_text, return_tensors="pt",
                        truncation=True, max_length=2048).to(_local_device)
    with torch.no_grad():
        out = _local_model.generate(
            **inputs, max_new_tokens=80, do_sample=False,
            pad_token_id=_local_tok.eos_token_id)
    text = _local_tok.decode(out[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True)
    return parse_ranking(text)

# ── Unified rank function ──────────────────────────────────────────────────────
def rank_row(row, model_spec: str) -> List[str]:
    if model_spec.startswith("local:"):
        return local_rank(row, model_spec[len("local:"):])
    else:
        return ollama_rank(row, model_spec, args.ollama_url)

# ── Process a single row (all 3 models) ───────────────────────────────────────
def process_row(row_dict) -> Dict:
    models = [args.model_a, args.model_b, args.model_c]
    row    = pd.Series(row_dict)
    ranks  = []
    per    = {}
    for m in models:
        r = rank_row(row, m)
        ranks.append(r)
        per[m] = " ".join(r)
    consensus = borda_aggregate(ranks)
    return {
        "id":      row_dict["id"],
        "model_a": per[args.model_a],
        "model_b": per[args.model_b],
        "model_c": per[args.model_c],
        "borda":   " ".join(consensus),
    }

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load cache (for resume)
    cache: Dict[str, Dict] = {}
    if Path(args.cache_file).exists():
        with open(args.cache_file) as f:
            cache = json.load(f)
        print(f"Resumed from cache: {len(cache)} rows already done.")
    cache_lock = threading.Lock()

    def save_cache():
        with cache_lock:
            with open(args.cache_file, "w") as f:
                json.dump(cache, f)

    # ── Optional: audit on labeled training data ───────────────────────────────
    if args.audit_n > 0 and Path(args.train_csv).exists():
        print(f"\n=== Quality audit on {args.audit_n} labeled training rows ===")
        train_df = pd.read_csv(args.train_csv).dropna(subset=["y_true"])
        audit_df = train_df.sample(min(args.audit_n, len(train_df)), random_state=42)

        audit_rows = []
        for _, row in audit_df.iterrows():
            rid = row["id"]
            if rid in cache:
                rec = cache[rid]
            else:
                rec = process_row(row.to_dict())
                with cache_lock: cache[rid] = rec
            rec["y_true"] = row["y_true"]
            audit_rows.append(rec)
            if len(audit_rows) % 50 == 0:
                save_cache()
                partial = pd.DataFrame(audit_rows)
                scores  = {
                    "model_a": partial.apply(lambda r: pa_ndcg(r["model_a"], r["y_true"]), axis=1).mean(),
                    "model_b": partial.apply(lambda r: pa_ndcg(r["model_b"], r["y_true"]), axis=1).mean(),
                    "model_c": partial.apply(lambda r: pa_ndcg(r["model_c"], r["y_true"]), axis=1).mean(),
                    "borda":   partial.apply(lambda r: pa_ndcg(r["borda"],   r["y_true"]), axis=1).mean(),
                }
                print(f"  [{len(audit_rows)}/{args.audit_n}]  "
                      f"A={scores['model_a']:.3f}  B={scores['model_b']:.3f}  "
                      f"C={scores['model_c']:.3f}  Borda={scores['borda']:.3f}")

        save_cache()
        audit_out = pd.DataFrame(audit_rows)
        audit_out.to_csv(args.output_eval, index=False)
        print(f"\nFinal audit scores:")
        for key in ["model_a", "model_b", "model_c", "borda"]:
            sc = audit_out.apply(lambda r: pa_ndcg(r[key], r["y_true"]), axis=1).mean()
            lbl = {"model_a": args.model_a, "model_b": args.model_b,
                   "model_c": args.model_c, "borda": "Borda consensus"}[key]
            print(f"  {lbl:35s}  PA-nDCG = {sc:.4f}")
        print(f"Saved → {args.output_eval}\n")

    # ── Generate pseudo-labels for test set ───────────────────────────────────
    test_df = pd.read_csv(args.test_csv)
    todo    = [row for _, row in test_df.iterrows() if row["id"] not in cache]
    done    = len(test_df) - len(todo)
    print(f"Test set: {len(test_df)} rows  |  already cached: {done}  |  to do: {len(todo)}")

    def worker(row):
        rec = process_row(row.to_dict())
        with cache_lock:
            cache[rec["id"]] = rec
        return rec

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, row): row["id"] for row in todo}
        for fut in as_completed(futures):
            completed += 1
            if completed % 100 == 0:
                save_cache()
                print(f"  {done + completed}/{len(test_df)} rows processed", flush=True)

    save_cache()

    # ── Write final prediction CSV ─────────────────────────────────────────────
    records = []
    for _, row in test_df.iterrows():
        rec     = cache[row["id"]]
        ranking = rec["borda"]
        records.append({"id": row["id"], "task_1": ranking, "task_2": ranking})

    out_df = pd.DataFrame(records)
    out_df.to_csv(args.output_test, index=False)
    print(f"\nSaved {len(out_df)} pseudo-labels → {args.output_test}")
    print(f"Sample:\n{out_df.head()}")
