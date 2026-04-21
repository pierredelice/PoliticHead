#!/bin/bash
#SBATCH --job-name=ph_eval_three_llms
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_three_llms_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_three_llms_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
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

echo "=== Evaluating Qwen / DeepSeek / Llama / GLM LoRA rankers on val_large.csv (parallel) ==="
echo "GPUs available: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd', ')"
date

python scripts/eval_three_llms.py \
    --eval_csv    "$PH/data/val_large.csv" \
    --output_json "$PH/experiments/eval_three_llms_results.json" \
    --save_predictions \
    --parallel

echo "Done at $(date)"
