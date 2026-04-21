#!/bin/bash
# ============================================================
# llm_train_comparison.sbatch - train one comparison LLM
#
# Usage:
#   sbatch --export=MODEL=mistral    scripts/sbatch/llm_train_comparison.sbatch
#   sbatch --export=MODEL=salamandra scripts/sbatch/llm_train_comparison.sbatch
#   sbatch --export=MODEL=teuken     scripts/sbatch/llm_train_comparison.sbatch
#   sbatch --export=MODEL=eurollm    scripts/sbatch/llm_train_comparison.sbatch
#   sbatch --export=MODEL=nemo       scripts/sbatch/llm_train_comparison.sbatch
#
# These jobs train on data/train_large.csv and validate on data/val_large.csv,
# so their results are valid for the paper ablation table.
# ============================================================
#SBATCH --job-name=ph_train_cmp_${MODEL:-mistral}
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_cmp_${MODEL:-mistral}_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_cmp_${MODEL:-mistral}_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16

CONDA_BASE=/zfs-home/202301034C/anaconda3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate semeval-qa311
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
MODELS=/zfs-home/202301034C/Iberlef2026/Grace/models
cd "$PH"
mkdir -p logs experiments

MODEL=${MODEL:-mistral}

case "$MODEL" in
  mistral)
    MODEL_ID="$MODELS/mistral-7b-instruct-v0.3"
    OUT_DIR="$PH/ft_mistral7b_lora"
    ;;
  salamandra)
    MODEL_ID="$MODELS/salamandra-7b-instruct"
    OUT_DIR="$PH/ft_salamandra7b_lora"
    ;;
  teuken)
    MODEL_ID="$MODELS/teuken-7b-instruct-commercial-v0.4"
    OUT_DIR="$PH/ft_teuken7b_lora"
    ;;
  eurollm)
    MODEL_ID="$MODELS/eurollm-9b-instruct"
    OUT_DIR="$PH/ft_eurollm9b_lora"
    ;;
  nemo)
    MODEL_ID="$MODELS/mistral-nemo-instruct-2407"
    OUT_DIR="$PH/ft_mistral_nemo_lora"
    ;;
  *)
    echo "ERROR: unknown MODEL=$MODEL. Must be mistral|salamandra|teuken|eurollm|nemo" >&2
    exit 1
    ;;
esac

# Model-specific schedule: conservative settings for the unstable families.
EPOCHS=3
LR=2e-4
GRAD_ACCUM=16
LORA_R=64
LORA_ALPHA=128
case "$MODEL" in
  mistral)
    EPOCHS=2
    LR=5e-5
    ;;
  salamandra)
    EPOCHS=2
    LR=1e-4
    ;;
  teuken|eurollm|nemo)
    EPOCHS=2
    LR=5e-5
    ;;
esac

if [[ ! -f "$MODEL_ID/config.json" ]]; then
    echo "ERROR: model checkpoint not found: $MODEL_ID" >&2
    echo "Run: bash scripts/download_comparison_models.sh $MODEL" >&2
    exit 1
fi

echo "=== Fine-tuning $MODEL with QLoRA (listwise) ==="
echo "Model   : $MODEL_ID"
echo "Output  : $OUT_DIR"
echo "GPU     : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "HP      : epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUM lora_r=$LORA_R lora_alpha=$LORA_ALPHA"
date

python scripts/ft_llm_ranker.py \
  --model_id    "$MODEL_ID" \
  --train_csv   "$PH/data/train_large.csv" \
  --val_csv     "$PH/data/val_large.csv" \
  --output_dir  "$OUT_DIR" \
  --epochs      "$EPOCHS" \
  --lr          "$LR" \
  --batch_size  1 \
  --grad_accum  "$GRAD_ACCUM" \
  --lora_r      "$LORA_R" \
  --lora_alpha  "$LORA_ALPHA"

echo "Done at $(date)"
