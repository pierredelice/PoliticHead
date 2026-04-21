#!/bin/bash
#SBATCH --job-name=ph_train_bgem3
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_bgem3_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_bgem3_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=28


source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0
export CUDA_VISIBLE_DEVICES=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH
mkdir -p logs data experiments

set -e

# ── Step 1: generate train/val split + triplets (CPU, ~2 min) ─────────────────
if [ ! -f "$PH/ft_bgem3_triplets_large.json" ]; then
    echo "=== Generating triplets from train_public.csv ==="
    date
    python scripts/gen_triplets_large.py
    echo "Triplets generated at $(date)"
else
    echo "Triplets already exist, skipping generation."
fi

# ── Step 2: train BGE-M3 LoRA bi-encoder ──────────────────────────────────────
# Remove old model so ft_bgem3_train.py does not skip training
if [ -d "$PH/ft_bgem3_lora" ]; then
    echo "Removing existing ft_bgem3_lora before retraining..."
    rm -rf "$PH/ft_bgem3_lora"
fi

echo ""
echo "=== Training BGE-M3 LoRA bi-encoder ==="
date
python scripts/ft_bgem3_train.py \
    --train_csv  "$PH/data/train_large.csv" \
    --dev_csv    "$PH/data/val_large.csv" \
    --triplets   "$PH/ft_bgem3_triplets_large.json" \
    --model_out  "$PH/ft_bgem3_lora" \
    --eval_file  "$PH/experiments/ft_bgem3_results.json"

echo "BGE-M3 training done at $(date)"
