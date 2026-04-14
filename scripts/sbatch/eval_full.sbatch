#!/bin/bash
#SBATCH --job-name=politichead_eval
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/eval_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

cd /zfs-home/202301034C/PoliticHead/PoliticsHead
echo "Evaluating current ensemble on 16 030 labeled examples at $(date)"
python eval_full.py
echo "Done at $(date)"
