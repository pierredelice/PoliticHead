"""
analysis_review.py — post-hoc analysis for the camera-ready revision.

Addresses reviewer requests:
  (1) Statistical robustness: bootstrap 95% CIs on PA-nDCG / Top-1 for each
      listwise LLM, plus paired bootstrap + approximate randomization tests
      between the main model (Qwen) and every other LLM that has a per-instance
      prediction file.
  (2) Systematic error analysis: join the main model's predictions with the
      validation texts and quantify top-1 error categories with concrete
      examples.

Reads ONLY the per-instance prediction CSVs + data/val_large.csv (already on
disk). No GPU, no model loading. Run inside a Slurm allocation per CLAUDE.md.

Outputs:
  experiments/review_significance.json
  experiments/review_error_analysis.json
"""

import json, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/zfs-home/202301034C/PoliticHead/PoliticsHead")
EXP  = BASE / "experiments"
VAL  = BASE / "data" / "val_large.csv"
N_BOOT = 10000
SEED   = 20260629

PRED_FILES = {
    "Qwen2.5-7B":   EXP / "eval_llm_qwen_predictions.csv",
    "Mistral-7B":   EXP / "eval_llm_mistral_predictions.csv",
    "Teuken-7B":    EXP / "eval_llm_teuken_predictions.csv",
    "DeepSeek-R1-7B": EXP / "eval_llm_deepseek_predictions.csv",
    "Llama-3.1-8B": EXP / "eval_llm_llama_predictions.csv",
}
MAIN = "Qwen2.5-7B"

# ----------------------------------------------------------------------------
def toks(s):
    """Ranking string -> list of t-ids in order."""
    return re.findall(r"t\d+", str(s))

def top1(pred, gold):
    p, g = toks(pred), toks(gold)
    return int(bool(p) and bool(g) and p[0] == g[0])

def load_pred(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset="id", keep="first")
    df["pa_ndcg"] = pd.to_numeric(df["pa_ndcg"], errors="coerce")
    df = df.dropna(subset=["pa_ndcg"])
    df["t1_ok"] = [top1(p, g) for p, g in zip(df["pred"], df["y_true"])]
    return df[["id", "pred", "y_true", "pa_ndcg", "t1_ok"]].set_index("id")

def boot_ci(x, rng, n=N_BOOT):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

# ----------------------------------------------------------------------------
def significance():
    rng = np.random.default_rng(SEED)
    data = {name: load_pred(p) for name, p in PRED_FILES.items() if p.exists()}
    out = {"n_boot": N_BOOT, "seed": SEED, "per_model": {}, "pairwise_vs_main": {}}

    for name, df in data.items():
        pa_m, pa_lo, pa_hi = boot_ci(df["pa_ndcg"].values, rng)
        t1_m, t1_lo, t1_hi = boot_ci(df["t1_ok"].values, rng)
        out["per_model"][name] = {
            "n": int(len(df)),
            "pa_ndcg": round(pa_m, 4), "pa_ndcg_ci": [round(pa_lo, 4), round(pa_hi, 4)],
            "top1": round(t1_m, 4),    "top1_ci": [round(t1_lo, 4), round(t1_hi, 4)],
        }

    main = data[MAIN]
    for name, df in data.items():
        if name == MAIN:
            continue
        common = main.index.intersection(df.index)
        a = main.loc[common, "pa_ndcg"].values
        b = df.loc[common, "pa_ndcg"].values
        diff = a - b
        obs = float(diff.mean())
        # paired bootstrap CI of the difference
        idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
        bmeans = diff[idx].mean(axis=1)
        ci = [round(float(np.percentile(bmeans, 2.5)), 4),
              round(float(np.percentile(bmeans, 97.5)), 4)]
        # approximate randomization (sign-flip) test, two-sided
        signs = rng.choice([-1.0, 1.0], size=(N_BOOT, len(diff)))
        perm = (signs * np.abs(diff)).mean(axis=1)
        p_ar = float((np.abs(perm) >= abs(obs)).mean())
        out["pairwise_vs_main"][f"{MAIN} - {name}"] = {
            "n_common": int(len(common)),
            "mean_diff_pa_ndcg": round(obs, 4),
            "diff_ci95": ci,
            "p_approx_randomization": round(p_ar, 4),
            "significant_0.05": bool(p_ar < 0.05),
        }
    return out

# ----------------------------------------------------------------------------
def _norm(s):
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", s)

NUM_RE  = re.compile(r"\d+")
# crude Spanish capitalized-entity proxy on the ORIGINAL text
def caps_entities(text):
    return set(re.findall(r"\b[A-ZÁÉÍÓÚÑ][\wáéíóúñ]+\b", str(text)))

ATTR_CUES = ["según", "asegura", "afirma", "denuncia", "acusa", "niega",
             "podría", "preve", "promete", "pedir", "exige", "advierte"]

def categorize(gold_h, pred_h):
    """Heuristic top-1 error category from gold-best vs predicted-best headline."""
    gn, pn = _norm(gold_h), _norm(pred_h)
    gw, pw = set(gn.split()), set(pn.split())
    jac = len(gw & pw) / max(1, len(gw | pw))
    g_ents, p_ents = caps_entities(gold_h), caps_entities(pred_h)
    g_nums, p_nums = set(NUM_RE.findall(str(gold_h))), set(NUM_RE.findall(str(pred_h)))
    attr = any(c in gn or c in pn for c in ATTR_CUES)

    if jac >= 0.6 and (g_ents ^ p_ents):
        return "entity_substitution"
    if g_nums ^ p_nums:
        return "numeric_temporal"
    if attr:
        return "attribution_modality"
    lw_g, lw_p = len(gn.split()), len(pn.split())
    if abs(lw_g - lw_p) >= 4:
        return "abstract_vs_specific"
    if jac < 0.3:
        return "low_overlap_semantic"
    return "fine_grained_other"

def headline_for(row, tid):
    return str(row.get(f"title_{int(tid[1:])}", "") or "")

def error_analysis():
    val = pd.read_csv(VAL).drop_duplicates(subset="id", keep="first").set_index("id")
    pred = load_pred(PRED_FILES[MAIN])
    common = pred.index.intersection(val.index)
    pred = pred.loc[common]

    cats, examples = {}, []
    n_err = 0
    for rid, r in pred.iterrows():
        p, g = toks(r["pred"]), toks(r["y_true"])
        if not p or not g or p[0] == g[0]:
            continue
        n_err += 1
        vrow = val.loc[rid]
        gold_h, pred_h = headline_for(vrow, g[0]), headline_for(vrow, p[0])
        c = categorize(gold_h, pred_h)
        cats[c] = cats.get(c, 0) + 1
        if len(examples) < 60:
            examples.append({"id": rid, "category": c,
                             "gold_best": gold_h, "model_best": pred_h,
                             "pa_ndcg": round(float(r["pa_ndcg"]), 4)})
    total = len(pred)
    return {
        "model": MAIN, "n_eval": int(total),
        "n_top1_errors": int(n_err),
        "top1_error_rate": round(n_err / total, 4),
        "category_counts": dict(sorted(cats.items(), key=lambda kv: -kv[1])),
        "category_proportions_of_errors": {
            k: round(v / max(1, n_err), 4)
            for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
        "examples": examples,
    }

# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("== Significance ==")
    sig = significance()
    print(json.dumps(sig, indent=2, ensure_ascii=False))
    (EXP / "review_significance.json").write_text(
        json.dumps(sig, indent=2, ensure_ascii=False))

    print("\n== Error analysis ==")
    err = error_analysis()
    err_print = {k: v for k, v in err.items() if k != "examples"}
    print(json.dumps(err_print, indent=2, ensure_ascii=False))
    print(f"(saved {len(err['examples'])} examples)")
    (EXP / "review_error_analysis.json").write_text(
        json.dumps(err, indent=2, ensure_ascii=False))
    print("\nDONE")
