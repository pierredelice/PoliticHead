#!/bin/bash
#SBATCH --job-name=politichead_predict
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/predict_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/predict_%j.err
#SBATCH --partition=gpu2            # adjust to your cluster's GPU partition
#SBATCH --account=gpu
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00

# ── Environment ────────────────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

# ── Environment fixes for broken base-env packages ────────────────────────────
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

# ── Run ────────────────────────────────────────────────────────────────────────
cd /zfs-home/202301034C/PoliticHead/PoliticsHead
echo "Starting prediction at $(date)"
python predict_test_public.py
echo "Done at $(date)"
