"""
eval_llm_models.py — evaluate multiple fine-tuned LLMs inside the full ensemble.

Reproduces the exact same pipeline as eval_llm.py (LLM + BGE-M3 + CE blend)
but accepts any LLM via --models, so all models are tested under identical
conditions and results are directly comparable to the Qwen baseline (0.9455).

Usage:
  # All four models (one at a time, parallel across GPUs for each):
  python scripts/eval_llm_models.py

  # Specific models:
  python scripts/eval_llm_models.py --models qwen deepseek

  # Quick smoke-test:
  python scripts/eval_llm_models.py --models qwen --limit 50

Output:
  experiments/eval_llm_<model>_results.json   per-model metrics
  experiments/eval_llm_models_results.json    comparison table
"""

import os, argparse, gc, json, math, re
import multiprocessing as mp
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    XLMRobertaForSequenceClassification, XLMRobertaTokenizerFast,
)
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = Path("/zfs-home/202301034C/PoliticHead/PoliticsHead")
MODELS_DIR  = Path("/zfs-home/202301034C/Iberlef2026/Grace/models")
BGEM3_FT    = BASE / "ft_bgem3_lora"
BGEM3_ORIG  = MODELS_DIR / "baai-bge-m3"
CE_BASE     = MODELS_DIR / "baai-bge-reranker"
CE_LORA     = BASE / "ft_ce_listwise_lora"
CE_RESULTS  = BASE / "experiments" / "ft_ce_listwise_results.json"
EVAL_CSV    = BASE / "data" / "val_large.csv"

# ── Weights (identical to eval_llm.py / predict_llm.py) ───────────────────────
W_LLM      = 0.6
W_FT       = 0.2
W_DENSE    = 0.9
W_SPARSE   = 0.1
ALPHA      = 0.9
MAX_ARTICLE   = 1800
MAX_SEQ_LEN   = 2048
MAX_NEW_TOKENS = 80
MAX_NEW_TOKENS_DEEPSEEK = 512  # R1 needs room for <think>…</think>
MAX_CE_LEN    = 512
TITLE_COLS    = [f"title_{i}" for i in range(1, 11)]

SYSTEM = (
    "Eres un editor experto de noticias políticas españolas. "
    "Tu tarea es ordenar titulares del MÁS al MENOS adecuado para el artículo dado. "
    "Un buen titular debe reflejar fielmente el hecho principal, mencionar actores "
    "y acciones clave, y ser específico sin ser sensacionalista."
)
ANSWER_SENTINEL = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10"

# ── Model registry ─────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "qwen": {
        "base": MODELS_DIR / "Qwen2.5-7B-Instruct",
        "lora": BASE / "ft_qwen_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "deepseek": {
        "base": MODELS_DIR / "deepseek-r1-distill-qwen-7b",
        "lora": BASE / "ft_deepseek_r1_lora",
        "max_new_tokens": MAX_NEW_TOKENS_DEEPSEEK,
    },
    "llama": {
        "base": MODELS_DIR / "llama-3.1-8b-instruct",
        "lora": BASE / "ft_llama3_1_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "glm": {
        "base": MODELS_DIR / "glm-4-9b-chat-hf",
        "lora": BASE / "ft_glm4_9b_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "mistral": {
        "base": MODELS_DIR / "mistral-7b-instruct-v0.3",
        "lora": BASE / "ft_mistral7b_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "salamandra": {
        "base": MODELS_DIR / "salamandra-7b-instruct",
        "lora": BASE / "ft_salamandra7b_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "teuken": {
        "base": MODELS_DIR / "teuken-7b-instruct-commercial-v0.4",
        "lora": BASE / "ft_teuken7b_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "eurollm": {
        "base": MODELS_DIR / "eurollm-9b-instruct",
        "lora": BASE / "ft_eurollm9b_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
    "nemo": {
        "base": MODELS_DIR / "mistral-nemo-instruct-2407",
        "lora": BASE / "ft_mistral_nemo_lora",
        "max_new_tokens": MAX_NEW_TOKENS,
    },
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def minmax(x: np.ndarray) -> np.ndarray:
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)


def _build_ranking(tokens):
    seen, ranking = set(), []
    for t in tokens:
        try:
            idx = int(t)
        except ValueError:
            continue
        key = f"t{idx}"
        if 1 <= idx <= 10 and key not in seen:
            seen.add(key); ranking.append(key)
    for i in range(1, 11):
        key = f"t{i}"
        if key not in seen:
            ranking.append(key)
    return ranking


def parse_ranking(text: str, titles=None):
    """Extract ranking from model output, robust to DeepSeek-R1 CoT.

    Strategy (in priority order):
    1. Content after </think> — DeepSeek-R1 puts the clean answer there.
    2. First contiguous run with ≥8 unique valid t-tokens — DeepSeek's initial
       "the titles are t3, t10, t6..." IS the trained ranking, not just an echo.
    3. All t-tokens found in order (scattered mentions in reasoning).
    4. Bare-number fallback for models that drop the 't' prefix.
    """
    raw = str(text).lower()

    def _mixed_tokens(segment: str):
        return re.findall(r'(?<![a-z0-9_])(?:t\s*)?(10|[1-9])(?![a-z0-9_])',
                          segment)

    def _norm(s: str) -> str:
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

    # 1. After </think>
    if "</think>" in raw:
        after = raw.split("</think>", 1)[1].strip()
        tokens = _mixed_tokens(after[:500])
        unique = {t for t in tokens if 1 <= int(t) <= 10}
        if len(unique) >= 3:
            return _build_ranking(tokens)

    # 2. First segment with ≥8 unique valid titles (nearly complete ranking).
    # Allows mixed forms such as "t8, 7, 5, 9" in verbose DeepSeek outputs.
    for segment in re.split(r'[\n\r]+|(?<=[.!?])\s+', raw[:1200]):
        tokens = _mixed_tokens(segment)
        unique = {t for t in tokens if 1 <= int(t) <= 10}
        if len(unique) >= 8:
            return _build_ranking(tokens)

    # 3. All t-tokens in order
    tokens = re.findall(r'\bt(\d+)\b', raw)
    if len({t for t in tokens if 1 <= int(t) <= 10}) >= 3:
        return _build_ranking(tokens)

    # 4. Headline-text fallback
    ranked = _from_title_text()
    if len(ranked) >= 3:
        return _build_ranking([t[1:] for t in ranked])

    # 5. Bare-number fallback
    return _build_ranking(re.findall(r'\b(\d+)\b', raw))


def ranking_to_scores(ranked) -> np.ndarray:
    scores = np.zeros(10)
    for pos, tok in enumerate(ranked):
        scores[int(tok[1:]) - 1] = (10 - pos) / 9.0
    return scores


def ndcg(pred, ideal, k=10):
    if not ideal:
        return 0.0
    ir = {c: i for i, c in enumerate(ideal)}
    g  = lambda c: float(len(ideal) - ir[c]) if c in ir else 0.0
    dcg  = sum(g(c) / math.log2(i + 2) for i, c in enumerate(pred[:k]))
    idcg = sum(g(c) / math.log2(i + 2) for i, c in enumerate(ideal[:k]))
    return max(0.0, min(1.0, dcg / idcg)) if idcg > 0 else 0.0


def pa_ndcg(pred_str: str, true_str: str) -> float:
    pred  = list(dict.fromkeys(pred_str.split()))
    ideal = list(dict.fromkeys(true_str.split()))
    if not ideal or not pred or pred[0] != ideal[0]:
        return 0.0
    p = [c for c in pred  if c != ideal[0]]
    i = [c for c in ideal if c != ideal[0]]
    return ALPHA + (1 - ALPHA) * ndcg(p, i)


def make_messages(row):
    body   = str(row.get("article_body", "") or "")[:MAX_ARTICLE]
    titles = "\n".join(f"t{i}: {str(row.get(f'title_{i}', '') or '')}"
                       for i in range(1, 11))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": (
            f"Artículo:\n{body}\n\n"
            f"Titulares candidatos:\n{titles}\n\n"
            "Ordena los titulares del más al menos adecuado. "
            "Responde SOLO con los identificadores separados por espacio (ej: t3 t1 t7 ...)."
        )},
    ]


def render_chat(tokenizer, messages, add_generation_prompt: bool = False) -> str:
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

    if getattr(tokenizer, "chat_template", None):
        for candidate in (messages, _without_system(messages), _strict_alternating(messages)):
            try:
                return tokenizer.apply_chat_template(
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


def make_prompt(row, tokenizer) -> str:
    messages = make_messages(row)
    full = render_chat(
        tokenizer, messages + [{"role": "assistant", "content": ANSWER_SENTINEL}],
        add_generation_prompt=False)
    answer_start = full.rfind(ANSWER_SENTINEL)
    if answer_start < 0:
        return render_chat(tokenizer, messages, add_generation_prompt=True)
    return full[:answer_start]


# ── Per-GPU worker ─────────────────────────────────────────────────────────────

def eval_chunk(rank: int, chunk_path: str, out_path: str,
               llm_base: str, llm_lora: str,
               max_new_tokens: int, w_ce: float) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    print(f"[GPU {rank}] {torch.cuda.get_device_name(rank)}", flush=True)

    chunk_df = pd.read_csv(chunk_path)
    n = len(chunk_df)
    print(f"[GPU {rank}] {n} rows", flush=True)

    # ── LLM ──
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                             bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(llm_base, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        llm_base, quantization_config=bnb,
        device_map={"": rank}, trust_remote_code=True)
    llm = PeftModel.from_pretrained(base, llm_lora)
    llm.eval()
    print(f"[GPU {rank}] LLM loaded.", flush=True)

    # ── Retrieval: FT BGE-M3 ──
    bgem3_path = str(BGEM3_FT) if BGEM3_FT.exists() else str(BGEM3_ORIG)
    ft_model = SentenceTransformer(bgem3_path, device=device)
    orig_bge = BGEM3FlagModel(str(BGEM3_ORIG), use_fp16=True, devices=device)

    # ── Cross-encoder (optional) ──
    ce_model, ce_tok = None, None
    if w_ce > 0.0 and CE_LORA.exists():
        ce_tok   = XLMRobertaTokenizerFast.from_pretrained(str(CE_LORA))
        ce_base  = XLMRobertaForSequenceClassification.from_pretrained(
            str(CE_BASE), num_labels=1)
        ce_model = PeftModel.from_pretrained(ce_base, str(CE_LORA)).to(device)
        ce_model.eval()
        print(f"[GPU {rank}] CE loaded (w_ce={w_ce}).", flush=True)

    def ft_scores(body, titles):
        q = ft_model.encode([f"query: {body}"], normalize_embeddings=True)
        p = ft_model.encode([f"passage: {t}" for t in titles], normalize_embeddings=True)
        return (q @ p.T)[0]

    def orig_scores(body, titles):
        out  = orig_bge.encode([body] + titles, return_dense=True, return_sparse=True)
        q_d  = out["dense_vecs"][0:1]; p_d = out["dense_vecs"][1:]
        ds   = (q_d @ p_d.T)[0]
        sp_q = out["lexical_weights"][0]; sp_p = out["lexical_weights"][1:]
        sp   = lambda qw, pw: sum(qw[t] * pw[t] for t in qw if t in pw)
        ss   = np.array([sp(sp_q, pp) for pp in sp_p])
        return W_DENSE * minmax(ds) + W_SPARSE * minmax(ss)

    results, running_pa = [], []
    for idx, (_, row) in enumerate(chunk_df.iterrows()):
        titles = [str(row.get(c, "") or "") for c in TITLE_COLS]
        body   = str(row.get("article_body", "") or "")
        y_true = str(row.get("y_true", "")).strip()

        # LLM ranking
        prompt = make_prompt(row, tok)
        enc = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=MAX_SEQ_LEN).to(device)
        with torch.no_grad():
            out = llm.generate(**enc, max_new_tokens=max_new_tokens,
                               do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        llm_sc = ranking_to_scores(parse_ranking(gen, titles))

        # Retrieval ensemble
        hybrid = W_FT * minmax(ft_scores(body, titles)) + \
                 (1 - W_FT) * minmax(orig_scores(body, titles))

        if ce_model is not None:
            ce_scores = []
            with torch.no_grad():
                for title in titles:
                    enc_ce = ce_tok(body, title, truncation="only_first",
                                   max_length=MAX_CE_LEN, padding="max_length",
                                   return_tensors="pt")
                    logit = ce_model(
                        input_ids=enc_ce["input_ids"].to(device),
                        attention_mask=enc_ce["attention_mask"].to(device),
                    ).logits.squeeze()
                    ce_scores.append(torch.sigmoid(logit).cpu().item())
            retrieval = w_ce * minmax(np.array(ce_scores)) + (1 - w_ce) * minmax(hybrid)
        else:
            retrieval = hybrid

        final = W_LLM * minmax(llm_sc) + (1 - W_LLM) * minmax(retrieval)
        pred  = " ".join(f"t{i+1}" for i in np.argsort(-final))

        score = pa_ndcg(pred, y_true)
        running_pa.append(score)
        results.append({"id": row.get("id", idx), "pred": pred,
                         "y_true": y_true, "pa_ndcg": score, "llm_raw": gen.strip()})

        if (idx + 1) % 100 == 0:
            print(f"[GPU {rank}] {idx+1}/{n}  PA-nDCG={np.mean(running_pa):.4f}",
                  flush=True)

    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"[GPU {rank}] Done — mean PA-nDCG={np.mean(running_pa):.4f}", flush=True)


# ── Per-model evaluation ───────────────────────────────────────────────────────

def evaluate_model(model_name: str, eval_df: pd.DataFrame, n_gpus: int,
                   w_ce: float, output_dir: Path) -> dict:
    spec = MODEL_REGISTRY[model_name]
    llm_base = str(spec["base"])
    llm_lora = str(spec["lora"])
    max_new_tokens = spec["max_new_tokens"]

    print(f"\n{'='*60}", flush=True)
    print(f"  Model: {model_name}  ({llm_lora})", flush=True)
    print(f"  n_gpus={n_gpus}  w_ce={w_ce}  max_new_tokens={max_new_tokens}", flush=True)
    print(f"{'='*60}", flush=True)

    chunks = np.array_split(eval_df, n_gpus)
    chunk_paths = [str(BASE / f"_tmp_eval_chunk_{r}.csv") for r in range(n_gpus)]
    out_paths   = [str(BASE / f"_tmp_eval_pred_{r}.csv")  for r in range(n_gpus)]
    for r, chunk in enumerate(chunks):
        chunk.to_csv(chunk_paths[r], index=False)

    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=eval_chunk,
                    args=(r, chunk_paths[r], out_paths[r],
                          llm_base, llm_lora, max_new_tokens, w_ce))
        for r in range(n_gpus)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()

    failed = [r for r, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"[{model_name}] Workers {failed} failed")

    all_preds = pd.concat([pd.read_csv(p) for p in out_paths])

    pa      = float(all_preds["pa_ndcg"].mean())
    top1_ok = (all_preds["y_true"].str.split().str[0] ==
               all_preds["pred"].str.split().str[0]).mean()

    metrics = {
        "model":    model_name,
        "lora":     llm_lora,
        "pa_ndcg":  round(pa, 4),
        "top1_acc": round(float(top1_ok), 4),
        "n":        int(len(all_preds)),
        "w_ce":     w_ce,
        "w_llm":    W_LLM,
    }

    out_json = output_dir / f"eval_llm_{model_name}_results.json"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)

    pred_csv = output_dir / f"eval_llm_{model_name}_predictions.csv"
    all_preds.to_csv(pred_csv, index=False)

    for p in chunk_paths + out_paths:
        Path(p).unlink(missing_ok=True)

    print(f"[{model_name}] PA-nDCG={pa:.4f}  top1={top1_ok:.4f}", flush=True)
    return metrics


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=list(MODEL_REGISTRY.keys()),
                        choices=list(MODEL_REGISTRY.keys()),
                        help="Models to evaluate (default: all).")
    parser.add_argument("--eval_csv", type=Path, default=EVAL_CSV)
    parser.add_argument("--limit",    type=int,  default=None)
    parser.add_argument("--n_gpus",   type=int,  default=None,
                        help="GPUs to use per model (default: all visible).")
    parser.add_argument("--output_dir", type=Path,
                        default=BASE / "experiments")
    parser.add_argument("--lora_suffix", default="",
                        help="Append suffix to adapter paths, e.g. '_full' "
                             "to evaluate ft_qwen_lora_full/ etc.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    n_gpus = args.n_gpus or torch.cuda.device_count()
    print(f"GPUs: {n_gpus}", flush=True)

    # Apply lora_suffix to all registry adapter paths
    if args.lora_suffix:
        for spec in MODEL_REGISTRY.values():
            spec["lora"] = Path(str(spec["lora"]) + args.lora_suffix)
        print(f"lora_suffix='{args.lora_suffix}' applied to all adapter paths", flush=True)

    # ft_ce_listwise sweep shows best w_ce=0.0 — CE hurts, skip it for all models.
    w_ce = 0.0
    print(f"w_ce={w_ce} (CE disabled: listwise CE sweep best is 0.0)", flush=True)

    eval_df = pd.read_csv(args.eval_csv).dropna(subset=["y_true"])
    if args.limit:
        eval_df = eval_df.head(args.limit)
    print(f"Eval set: {len(eval_df)} rows", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    for name in args.models:
        spec = MODEL_REGISTRY[name]
        if not Path(spec["base"]).exists():
            print(f"[SKIP] {name}: base model not found: {spec['base']}", flush=True)
            continue
        if not Path(spec["lora"]).exists():
            print(f"[SKIP] {name}: LoRA adapter not found: {spec['lora']}", flush=True)
            continue
        m = evaluate_model(name, eval_df, n_gpus, w_ce, args.output_dir)
        all_metrics.append(m)

    if not all_metrics:
        raise RuntimeError("No models were evaluated. Check base model and LoRA adapter paths.")

    # Comparison table
    print(f"\n{'Model':<12} {'PA-nDCG':>10} {'Top-1':>8}", flush=True)
    print("-" * 32, flush=True)
    for m in sorted(all_metrics, key=lambda x: -x["pa_ndcg"]):
        print(f"{m['model']:<12} {m['pa_ndcg']:>10.4f} {m['top1_acc']:>8.4f}", flush=True)

    summary = {
        "models": {m["model"]: m for m in all_metrics},
        "best_model": max(all_metrics, key=lambda x: x["pa_ndcg"])["model"],
        "best_pa_ndcg": max(all_metrics, key=lambda x: x["pa_ndcg"])["pa_ndcg"],
    }
    out = args.output_dir / "eval_llm_models_results.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved → {out}", flush=True)


if __name__ == "__main__":
    main()
