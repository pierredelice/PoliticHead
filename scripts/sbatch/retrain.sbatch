#!/bin/bash
#SBATCH --job-name=politichead_retrain
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/retrain_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/retrain_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH

set -e   # abort on first error

echo "=== [1/4] Generate triplets from 16 030 labeled examples ==="
date
python gen_triplets_large.py

echo ""
echo "=== [2/4] Retrain BGE-M3 LoRA ==="
date
python ft_bgem3_train.py \
    --train_csv  $PH/data/train_large.csv \
    --dev_csv    $PH/data/val_large.csv \
    --triplets   $PH/ft_bgem3_triplets_large.json \
    --model_out  $PH/ft_bgem3_lora_large \
    --eval_file  $PH/ft_bgem3_results_large.json

echo ""
echo "=== [3/4] Retrain Cross-Encoder LoRA ==="
date
python ft_ce_train.py \
    --train_csv  $PH/data/train_large.csv \
    --dev_csv    $PH/data/val_large.csv \
    --model_out  $PH/ft_ce_lora_large \
    --bgem3_path $PH/ft_bgem3_lora_large \
    --results    $PH/ft_ce_results_large.json

echo ""
echo "=== [4/4] Update predict script to use new models, then evaluate ==="
date
# Temporarily update the model paths in predict_test_public.py
sed -i "s|ft_bgem3_lora\b|ft_bgem3_lora_large|g; \
        s|ft_ce_lora\b|ft_ce_lora_large|g; \
        s|ft_ce_results\.json|ft_ce_results_large.json|g" \
    $PH/predict_test_public.py

echo "Done at $(date)"
echo "Now submit: sbatch predict_test_public.sbatch"
