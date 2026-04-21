#!/bin/bash
# ============================================================
# llm_train_full.sbatch — train ONE LLM on all 16 030 examples
#
# Usage (submit 4 times, once per model):
#   sbatch --export=MODEL=qwen      scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=deepseek  scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=llama     scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=glm       scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=mistral   scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=salamandra scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=teuken    scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=eurollm   scripts/sbatch/llm_train_full.sbatch
#   sbatch --export=MODEL=nemo      scripts/sbatch/llm_train_full.sbatch
#
# Or just run:  bash scripts/submit_train_all.sh
# ============================================================
#SBATCH --job-name=ph_train_${MODEL:-qwen}_full
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_full_${MODEL:-qwen}_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_full_${MODEL:-qwen}_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --nodelist=ampere02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
MODELS=/zfs-home/202301034C/Iberlef2026/Grace/models
cd $PH
mkdir -p logs

MODEL=${MODEL:-qwen}

case "$MODEL" in
  qwen)
    MODEL_ID="$MODELS/Qwen2.5-7B-Instruct"
    OUT_DIR="$PH/ft_qwen_lora_full"
    ;;
  deepseek)
    MODEL_ID="$MODELS/deepseek-r1-distill-qwen-7b"
    OUT_DIR="$PH/ft_deepseek_r1_lora_full"
    ;;
  llama)
    MODEL_ID="$MODELS/llama-3.1-8b-instruct"
    OUT_DIR="$PH/ft_llama3_1_lora_full"
    ;;
  glm)
    MODEL_ID="$MODELS/glm-4-9b-chat-hf"
    OUT_DIR="$PH/ft_glm4_9b_lora_full"
    ;;
  mistral)
    MODEL_ID="$MODELS/mistral-7b-instruct-v0.3"
    OUT_DIR="$PH/ft_mistral7b_lora_full"
    ;;
  salamandra)
    MODEL_ID="$MODELS/salamandra-7b-instruct"
    OUT_DIR="$PH/ft_salamandra7b_lora_full"
    ;;
  teuken)
    MODEL_ID="$MODELS/teuken-7b-instruct-commercial-v0.4"
    OUT_DIR="$PH/ft_teuken7b_lora_full"
    ;;
  eurollm)
    MODEL_ID="$MODELS/eurollm-9b-instruct"
    OUT_DIR="$PH/ft_eurollm9b_lora_full"
    ;;
  nemo)
    MODEL_ID="$MODELS/mistral-nemo-instruct-2407"
    OUT_DIR="$PH/ft_mistral_nemo_lora_full"
    ;;
  *)
    echo "ERROR: unknown MODEL=$MODEL. Must be qwen|deepseek|llama|glm|mistral|salamandra|teuken|eurollm|nemo" >&2
    exit 1
    ;;
esac

# Model-specific schedule for full-data training (no held-out validation).
EPOCHS=3
LR=2e-4
GRAD_ACCUM=16
case "$MODEL" in
  llama|glm|mistral|teuken|eurollm|nemo)
    EPOCHS=2
    LR=5e-5
    ;;
esac

if [[ ! -f "$MODEL_ID/config.json" ]]; then
    echo "ERROR: model checkpoint not found: $MODEL_ID" >&2
    echo "Run: bash scripts/download_comparison_models.sh $MODEL" >&2
    exit 1
fi

echo "=== Training $MODEL on full 16030-row dataset ==="
echo "Model   : $MODEL_ID"
echo "Output  : $OUT_DIR"
echo "GPU     : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "HP      : epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUM"
date

python scripts/ft_llm_ranker.py \
  --model_id    "$MODEL_ID"   \
  --train_csv   "$PH/data/train_full.csv" \
  --val_csv     none          \
  --output_dir  "$OUT_DIR"    \
  --epochs      "$EPOCHS"     \
  --lr          "$LR"         \
  --batch_size  1             \
  --grad_accum  "$GRAD_ACCUM"

echo "Done at $(date)"
