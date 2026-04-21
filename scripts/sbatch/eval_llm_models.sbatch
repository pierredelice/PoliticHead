#!/bin/bash
#SBATCH --job-name=ph_eval_llm_models
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_llm_models_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_llm_models_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --nodelist=ampere02
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32

CONDA_BASE=/zfs-home/202301034C/anaconda3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate semeval-qa311
echo "Using Python: $(which python)"
python --version

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd "$PH"
mkdir -p logs experiments

echo "=== Evaluating all LLMs with full ensemble (LLM + BGE-M3 + CE) ==="
echo "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd', ')"
date

# Use _full adapters if they exist, unless LORA_SUFFIX is explicitly provided.
if [[ -n "${LORA_SUFFIX+x}" ]]; then
    SUFFIX="$LORA_SUFFIX"
    echo "Using explicit LORA_SUFFIX='$SUFFIX'"
elif [ -d "$PH/ft_qwen_lora_full" ]; then
    SUFFIX="_full"
    echo "Using full-dataset adapters (ft_*_lora_full/)"
else
    SUFFIX=""
    echo "Using train_large adapters (ft_*_lora/)"
fi

MODEL_ARGS=()
if [[ -n "${EVAL_MODELS:-}" ]]; then
    # Accept colon/comma/space-delimited model lists.
    MODEL_LIST_STR="${EVAL_MODELS//,/ }"
    MODEL_LIST_STR="${MODEL_LIST_STR//:/ }"
    read -r -a MODEL_LIST <<< "$MODEL_LIST_STR"
    MODEL_ARGS=(--models "${MODEL_LIST[@]}")
    echo "Evaluating selected models: ${MODEL_LIST[*]}"
else
    echo "Evaluating all registered models with available adapters."
fi

python scripts/eval_llm_models.py \
    "${MODEL_ARGS[@]}"              \
    --eval_csv    "$PH/data/val_large.csv" \
    --output_dir  "$PH/experiments"        \
    --n_gpus      4                        \
    --lora_suffix "$SUFFIX"

echo "Done at $(date)"
