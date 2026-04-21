# PoliticHeadlines 2026 — Training & Evaluation Pipeline

## Data layout

| File | Rows | Role |
|---|---|---|
| `test_public/train_public.csv` | 16,030 | Source of truth (labeled) |
| `data/train_large.csv` | 12,824 | Training split (80%) |
| `data/val_large.csv` | 3,206 | Evaluation split (20%) |
| `data/train_full.csv` | 16,030 | Final submission training (all labeled data) |
| `test_public/test_public.csv` | — | Competition test set (no labels, submission only) |
| `ft_bgem3_triplets_large.json` | ~65k | Triplets from train_large for BGE-M3 |

All splits come from `test_public/train_public.csv` via `scripts/gen_triplets_large.py` (seed=42).

---

## Adapters — current state

| Adapter | Trained on | Status |
|---|---|---|
| `ft_qwen_lora/` | train_large | ✅ **Competition leader** |
| `ft_deepseek_r1_lora/` | train_large | ✅ ready |
| `ft_llama3_1_lora/` | train_large | ✅ ready |
| `ft_glm4_9b_lora/` | train_large | ✅ ready |
| `ft_bgem3_lora/` | — | ❌ must train (Step 1) |
| `ft_ce_listwise_lora/` | — | ❌ must train (Step 2) |

---

## Step-by-step pipeline (paper ablation)

### Step 0 — Data (already done, skip)

```bash
python scripts/gen_triplets_large.py
```

### Step 1 — Train BGE-M3 bi-encoder on train_large

```bash
BGEM3_JOB=$(sbatch scripts/sbatch/train_bgem3.sbatch | awk '{print $NF}')
echo "BGE-M3 job: $BGEM3_JOB"
```

- Input:  `data/train_large.csv`, `ft_bgem3_triplets_large.json`
- Output: `ft_bgem3_lora/`
- Time:   ~2 h on 1 GPU

### Step 2 — Train Cross-Encoder (listwise) on train_large

```bash
CE_JOB=$(sbatch --dependency=afterok:$BGEM3_JOB scripts/sbatch/train_ce.sbatch | awk '{print $NF}')
echo "CE job: $CE_JOB"
```

- Input:  `data/train_large.csv`, `data/val_large.csv`, `ft_bgem3_lora/`
- Output: `ft_ce_listwise_lora/`, `experiments/ft_ce_listwise_results.json`
- Time:   ~3 h on 1 GPU

### Step 3 — Train LLMs on train_large (skip if adapters already exist)

All four adapters are already trained on `train_large.csv`.
Run only if you need to retrain one:

```bash
sbatch scripts/sbatch/llm_train.sbatch            # Qwen2.5-7B  → ft_qwen_lora/
sbatch scripts/sbatch/llm_train_deepseek.sbatch   # DeepSeek-R1 → ft_deepseek_r1_lora/
sbatch scripts/sbatch/llm_train_llama.sbatch      # Llama-3.1-8B → ft_llama3_1_lora/
sbatch scripts/sbatch/llm_train_glm.sbatch        # GLM-4-9B    → ft_glm4_9b_lora/
```

### Step 4 — Run full ablation eval on val_large

```bash
sbatch --dependency=afterok:$CE_JOB scripts/sbatch/eval_ablation.sbatch
```

- Output: `experiments/eval_ablation_results.json`
- Covers: TF-IDF → BGE-M3 (dense / hybrid / FT) → CE → all 4 LLMs solo → full ensemble
- Time:   ~4 h on 4 GPUs

---

## Submission pipeline (after ablation is complete)

Retrain ALL models on the full 16,030-row dataset (no validation split), then predict.

```bash
# Retrain all 4 LLMs on train_full.csv
bash scripts/submit_train_all.sh

# After all _full jobs finish, run prediction
sbatch scripts/sbatch/predict_llm.sbatch
```

---

## Active scripts

| Script | Purpose |
|---|---|
| `scripts/gen_triplets_large.py` | Split 16k → train_large/val_large + build BGE-M3 triplets |
| `scripts/ft_bgem3_train.py` | Train BGE-M3 LoRA bi-encoder |
| `scripts/ft_ce_listwise_train.py` | Train CE LoRA (listwise, ListNet loss) |
| `scripts/ft_llm_ranker.py` | Train any LLM with QLoRA (Qwen/DeepSeek/Llama/GLM) |
| `scripts/eval_ablation.py` | Full ablation ladder on val_large → paper table |
| `scripts/eval_llm_models.py` | Compare LLM models (used by submit_train_all.sh) |
| `scripts/predict_llm.py` | Generate submission file from test_public.csv |
| `scripts/predict_test_public.py` | Non-LLM submission (BGE-M3 + CE only) |
| `scripts/submit_train_all.sh` | Retrain all 4 LLMs on full data + trigger eval |

Obsolete scripts are in `scripts/archive/`.

---

## Metric

**PA-nDCG** with α=0.9:
- If predicted top-1 ≠ true top-1 → score = 0.0
- Otherwise → score = 0.9 + 0.1 × nDCG(positions 2–10)
