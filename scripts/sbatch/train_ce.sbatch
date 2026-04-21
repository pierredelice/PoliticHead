#!/bin/bash
#SBATCH --job-name=ph_train_ce
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_ce_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/train_ce_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28

CONDA_BASE=/zfs-home/202301034C/anaconda3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH
mkdir -p logs experiments

# Guard: BGE-M3 fine-tuned adapter must exist first
if [ ! -d "$PH/ft_bgem3_lora" ]; then
    echo "ERROR: ft_bgem3_lora not found. Run train_bgem3.sbatch first."
    exit 1
fi

if [ -d "$PH/ft_ce_listwise_lora" ]; then
    echo "Removing existing ft_ce_listwise_lora before retraining..."
    rm -rf "$PH/ft_ce_listwise_lora"
fi

echo "=== Training Cross-Encoder LoRA (listwise, bge-reranker-v2-m3) ==="
date
python scripts/ft_ce_listwise_train.py \
    --train_csv  "$PH/data/train_large.csv" \
    --dev_csv    "$PH/data/val_large.csv" \
    --model_out  "$PH/ft_ce_listwise_lora" \
    --bgem3_path "$PH/ft_bgem3_lora" \
    --results    "$PH/experiments/ft_ce_listwise_results.json"

echo "CE training done at $(date)"
