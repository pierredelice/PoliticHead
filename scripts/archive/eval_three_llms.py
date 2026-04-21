"""
Evaluate DeepSeek, Llama, and GLM LoRA rankers with PA-nDCG.

This script compares the LLM rankers directly: each model generates a ranking
for every row in val_large.csv, and the generated ranking is scored against
y_true. It does not blend with BGE-M3 or the cross-encoder.

Sequential (1 GPU):
  python scripts/eval_three_llms.py --limit 25
  python scripts/eval_three_llms.py

Parallel (3 GPUs, ~3x faster):
  python scripts/eval_three_llms.py --parallel
  python scripts/eval_three_llms.py --parallel --limit 25
"""

import argparse
import gc
import json
import math
import multiprocessing as _mp
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


BASE = Path("/zfs-home/202301034C/PoliticHead/PoliticsHead")
MODELS_DIR = Path("/zfs-home/202301034C/Iberlef2026/Grace/models")
TITLE_COLS = [f"title_{i}" for i in range(1, 11)]
ALPHA = 0.9
MAX_ARTICLE = 1800
MAX_SEQ_LEN = 2048
MAX_NEW_TOKENS = 80
# DeepSeek-R1 emits <think>…</think> before its answer; 80 tokens is too short.
MAX_NEW_TOKENS_DEEPSEEK = 512

# Exact system prompt used during fine-tuning (ft_llm_ranker.py) — must match.
SYSTEM = (
    "Eres un editor experto de noticias políticas españolas. "
    "Tu tarea es ordenar titulares del MÁS al MENOS adecuado para el artículo dado. "
    "Un buen titular debe reflejar fielmente el hecho principal, mencionar actores "
    "y acciones clave, y ser específico sin ser sensacionalista."
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    base_model: Path
    lora_path: Path
    max_new_tokens: int = MAX_NEW_TOKENS  # override per model where needed


DEFAULT_MODELS = (
    ModelSpec(
        name="qwen",
        base_model=MODELS_DIR / "Qwen2.5-7B-Instruct",
        lora_path=BASE / "ft_qwen_lora",
    ),
    ModelSpec(
        name="deepseek",
        base_model=MODELS_DIR / "deepseek-r1-distill-qwen-7b",
        lora_path=BASE / "ft_deepseek_r1_lora",
        max_new_tokens=MAX_NEW_TOKENS_DEEPSEEK,
    ),
    ModelSpec(
        name="llama",
        base_model=MODELS_DIR / "llama-3.1-8b-instruct",
        lora_path=BASE / "ft_llama3_1_lora",
    ),
    ModelSpec(
        name="glm",
        base_model=MODELS_DIR / "glm-4-9b-chat-hf",
        lora_path=BASE / "ft_glm4_9b_lora",
    ),
)


def parse_ranking(text: str) -> List[str]:
    """Extract a unique t1..t10 ranking, filling missing titles at the end.

    Handles both 't3 t1 t7...' and bare-number '3 1 7...' formats.
    Some models (e.g. Qwen without the format hint) emit bare numbers.
    """
    raw = str(text).lower()
    # Primary: t-prefixed tokens
    raw_tokens = re.findall(r"\bt(\d+)\b", raw)
    # Fallback: bare numbers only if no t-prefixed tokens found
    if not raw_tokens:
        raw_tokens = re.findall(r"\b(\d+)\b", raw)
    seen = set()
    ranking = []
    for token in raw_tokens:
        idx = int(token)
        key = f"t{idx}"
        if 1 <= idx <= 10 and key not in seen:
            seen.add(key)
            ranking.append(key)
    for idx in range(1, 11):
        key = f"t{idx}"
        if key not in seen:
            ranking.append(key)
    return ranking


def ndcg(pred: List[str], ideal: List[str], k: int = 10) -> float:
    if not ideal:
        return 0.0
    ideal_rank = {token: idx for idx, token in enumerate(ideal)}

    def gain(token: str) -> float:
        return float(len(ideal) - ideal_rank[token]) if token in ideal_rank else 0.0

    dcg = sum(gain(token) / math.log2(idx + 2) for idx, token in enumerate(pred[:k]))
    idcg = sum(gain(token) / math.log2(idx + 2) for idx, token in enumerate(ideal[:k]))
    if idcg <= 0:
        return 0.0
    return max(0.0, min(1.0, dcg / idcg))


def pa_ndcg(pred_tokens: Iterable[str], true_tokens: Iterable[str], alpha: float = ALPHA) -> float:
    pred = list(dict.fromkeys(pred_tokens))
    ideal = list(dict.fromkeys(true_tokens))
    if not ideal or not pred or pred[0] != ideal[0]:
        return 0.0
    pred_tail = [token for token in pred if token != ideal[0]]
    ideal_tail = [token for token in ideal if token != ideal[0]]
    return alpha + (1.0 - alpha) * ndcg(pred_tail, ideal_tail)


def make_prompt(row: pd.Series, tokenizer) -> str:
    body = str(row.get("article_body", "") or "")[:MAX_ARTICLE]
    titles = "\n".join(
        f"t{idx}: {str(row.get(f'title_{idx}', '') or '')}"
        for idx in range(1, 11)
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"Artículo:\n{body}\n\n"
                f"Titulares candidatos:\n{titles}\n\n"
                "Ordena los titulares del más al menos adecuado. "
                "Responde SOLO con los identificadores separados por espacio (ej: t3 t1 t7 ...)."
            ),
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _check_model_files(spec: ModelSpec) -> None:
    missing = []
    if not (spec.base_model / "config.json").exists():
        missing.append(str(spec.base_model / "config.json"))
    if not (spec.lora_path / "adapter_config.json").exists():
        missing.append(str(spec.lora_path / "adapter_config.json"))
    if missing:
        raise FileNotFoundError(f"{spec.name} is missing required files: {missing}")


def load_lora_model(spec: ModelSpec, device_index: int = 0):
    _check_model_files(spec)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.lora_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        spec.base_model,
        quantization_config=bnb_cfg,
        device_map={"": device_index},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, spec.lora_path)
    model.eval()
    return tokenizer, model


def evaluate_model(
    spec: ModelSpec,
    eval_df: pd.DataFrame,
    device_index: int = 0,
    max_new_tokens: int = MAX_NEW_TOKENS,
    save_predictions: Optional[Path] = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    tokenizer, model = load_lora_model(spec, device_index=device_index)
    device = torch.device(f"cuda:{device_index}")

    rows = []
    scores = []
    top1_hits = []

    for row_idx, row in eval_df.iterrows():
        prompt = make_prompt(row, tokenizer)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        pred_tokens = parse_ranking(generated)
        true_tokens = str(row["y_true"]).strip().split()
        score = pa_ndcg(pred_tokens, true_tokens)

        scores.append(score)
        top1_hits.append(bool(true_tokens and pred_tokens[0] == true_tokens[0]))
        rows.append(
            {
                "id": row.get("id", row_idx),
                "pred": " ".join(pred_tokens),
                "y_true": " ".join(true_tokens),
                "pa_ndcg": score,
                "raw_generation": generated.strip(),
            }
        )

        done = len(rows)
        if done % 100 == 0:
            print(
                f"[{spec.name}] {done}/{len(eval_df)} "
                f"running PA-nDCG={np.mean(scores):.4f}",
                flush=True,
            )

    pred_df = pd.DataFrame(rows)
    if save_predictions is not None:
        save_predictions.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(save_predictions, index=False)

    metrics = {
        "pa_ndcg": round(float(np.mean(scores)), 4),
        "top1_acc": round(float(np.mean(top1_hits)), 4),
        "n": int(len(eval_df)),
    }

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return metrics, pred_df


# ---------------------------------------------------------------------------
# Parallel worker — must be a top-level function for multiprocessing (spawn).
# Each process owns one GPU and writes its result to a temp JSON file.
# ---------------------------------------------------------------------------

def _parallel_worker(
    spec: ModelSpec,
    eval_csv: Path,
    device_index: int,
    limit: Optional[int],
    max_new_tokens: int,
    result_path: Path,
    save_predictions: bool,
) -> None:
    # Re-apply env vars inside the child process (spawn starts fresh).
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"

    print(f"[{spec.name}] Worker started on GPU {device_index}", flush=True)

    eval_df = pd.read_csv(eval_csv).dropna(subset=["y_true"]).reset_index(drop=True)
    if limit is not None:
        eval_df = eval_df.head(limit)

    pred_path = None
    if save_predictions:
        pred_path = BASE / "experiments" / f"eval_{spec.name}_predictions.csv"

    metrics, _ = evaluate_model(
        spec,
        eval_df,
        device_index=device_index,
        max_new_tokens=spec.max_new_tokens,
        save_predictions=pred_path,
    )

    payload = {
        "base_model": str(spec.base_model),
        "lora_path": str(spec.lora_path),
        **metrics,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(payload, f)

    print(f"[{spec.name}] Worker done. PA-nDCG={metrics['pa_ndcg']:.4f}", flush=True)


def evaluate_three_models(
    eval_csv: Path = BASE / "data" / "val_large.csv",
    models: Iterable[ModelSpec] = DEFAULT_MODELS,
    device_index: int = 0,
    limit: Optional[int] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    output_json: Optional[Path] = BASE / "experiments" / "eval_three_llms_results.json",
    save_predictions: bool = False,
    parallel: bool = False,
) -> Dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("This evaluator expects a CUDA GPU because it loads 4-bit models.")

    model_list = list(models)
    results: Dict[str, object] = {"models": {}}

    if parallel:
        n_gpus = torch.cuda.device_count()
        if n_gpus < len(model_list):
            raise RuntimeError(
                f"Parallel mode needs {len(model_list)} GPUs but only {n_gpus} are visible."
            )

        tmp_dir = BASE / "experiments" / "_tmp_parallel_eval"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        result_paths = {
            spec.name: tmp_dir / f"{spec.name}_metrics.json"
            for spec in model_list
        }

        # Use spawn context — required for CUDA multiprocessing.
        ctx = _mp.get_context("spawn")
        processes = []
        for device_idx, spec in enumerate(model_list):
            p = ctx.Process(
                target=_parallel_worker,
                args=(
                    spec,
                    eval_csv,
                    device_idx,
                    limit,
                    max_new_tokens,
                    result_paths[spec.name],
                    save_predictions,
                ),
            )
            p.start()
            print(f"Spawned {spec.name} on GPU {device_idx} (pid={p.pid})", flush=True)
            processes.append((spec.name, p))

        # Wait for all workers.
        failed = []
        for name, p in processes:
            p.join()
            if p.exitcode != 0:
                failed.append(f"{name} (exit code {p.exitcode})")
        if failed:
            raise RuntimeError(f"Worker(s) failed: {', '.join(failed)}")

        # Collect results from temp files.
        for spec in model_list:
            rpath = result_paths[spec.name]
            with open(rpath) as f:
                results["models"][spec.name] = json.load(f)
            rpath.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    else:
        eval_df = pd.read_csv(eval_csv).dropna(subset=["y_true"]).reset_index(drop=True)
        if limit is not None:
            eval_df = eval_df.head(limit)

        for spec in model_list:
            print(f"\n=== Evaluating {spec.name} ===", flush=True)
            pred_path = None
            if save_predictions:
                pred_path = BASE / "experiments" / f"eval_{spec.name}_predictions.csv"
            metrics, _ = evaluate_model(
                spec,
                eval_df,
                device_index=device_index,
                max_new_tokens=spec.max_new_tokens,
                save_predictions=pred_path,
            )
            results["models"][spec.name] = {
                "base_model": str(spec.base_model),
                "lora_path": str(spec.lora_path),
                **metrics,
            }
            print(f"[{spec.name}] PA-nDCG={metrics['pa_ndcg']:.4f}", flush=True)

    best_name = max(
        results["models"],
        key=lambda name: results["models"][name]["pa_ndcg"],
    )
    results["best_model"] = best_name
    results["best_pa_ndcg"] = results["models"][best_name]["pa_ndcg"]

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved -> {output_json}", flush=True)

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_csv", type=Path, default=BASE / "data" / "val_large.csv")
    parser.add_argument("--device", type=int, default=0,
                        help="GPU index for sequential mode (ignored in --parallel mode).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument(
        "--output_json",
        type=Path,
        default=BASE / "experiments" / "eval_three_llms_results.json",
    )
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument(
        "--parallel", action="store_true",
        help="Run each model on its own GPU in parallel (requires 3 GPUs).",
    )
    args = parser.parse_args()

    results = evaluate_three_models(
        eval_csv=args.eval_csv,
        device_index=args.device,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        output_json=args.output_json,
        save_predictions=args.save_predictions,
        parallel=args.parallel,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
