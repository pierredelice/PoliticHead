#!/bin/bash
#SBATCH --job-name=politichead_llm_ensemble
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/llm_ensemble_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/llm_ensemble_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --gres=gpu:1          # 1 GPU for local Qwen2.5-7B-Instruct (4-bit ~5GB)
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --time=120:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
cd $PH

# Ollama runs on the login node (LNSHEAD). Compute nodes reach it via its hostname.
# If Ollama is on localhost (you're running interactively), set OLLAMA_URL=http://localhost:11434
OLLAMA_URL="http://LNSHEAD:11434"

echo "=== Step 1: Quality audit on 500 labeled examples ==="
date
python llm_label_ensemble.py \
    --ollama_url  $OLLAMA_URL \
    --model_a     "gpt-oss:120b-cloud" \
    --model_b     "deepseek-r1:latest" \
    --model_c     "local:Qwen2.5-7B-Instruct" \
    --train_csv   $PH/data/train_large.csv \
    --test_csv    $PH/test_public/test_public.csv \
    --output_test $PH/pseudo_labels_test.csv \
    --output_eval $PH/pseudo_labels_train_eval.csv \
    --cache_file  $PH/llm_ensemble_cache.json \
    --audit_n     500 \
    --workers     4

echo "Done at $(date)"

echo ""
echo "=== Step 2: Fine-tune Qwen on real labels + pseudo-labels ==="
date
python ft_llm_ranker_augmented.py
echo "Done at $(date)"
