#!/bin/bash
#SBATCH --job-name=politichead_ablation
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_ablation_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_ablation_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --nodelist=ampere01
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH

mkdir -p logs experiments

echo "=== Ablation evaluation on val_large.csv ==="
date
python scripts/eval_ablation.py
echo "Done at $(date)"
