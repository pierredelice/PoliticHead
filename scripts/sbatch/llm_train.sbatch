#!/bin/bash
#SBATCH --job-name=ph_train_llm
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/llm_train_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/llm_train_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=108:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH
mkdir -p logs experiments

set -e

# Generate train/val split if not yet done (CPU, ~2 min)
if [ ! -f "$PH/data/train_large.csv" ]; then
    echo "=== Generating train/val split ==="
    date
    python scripts/gen_triplets_large.py
fi

echo "=== Fine-tuning Qwen2.5-7B-Instruct with QLoRA (listwise) ==="
date
python scripts/ft_llm_ranker.py \
    --train_csv  "$PH/data/train_large.csv" \
    --val_csv    "$PH/data/val_large.csv" \
    --output_dir "$PH/ft_qwen_lora" \
    --epochs     3 \
    --lr         2e-4 \
    --batch_size 1 \
    --grad_accum 16

echo "LLM training done at $(date)"
