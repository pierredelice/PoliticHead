#!/bin/bash
#SBATCH --job-name=politichead_eval_llm
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_llm_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_llm_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:3
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --time=120:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH

echo "=== LLM eval on val_large.csv ==="
date
python eval_llm.py
echo "Done at $(date)"
