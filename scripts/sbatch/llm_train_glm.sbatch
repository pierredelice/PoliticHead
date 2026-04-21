#!/bin/bash
#SBATCH --job-name=ph_train_glm
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/glm_train_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/glm_train_%j.err
#SBATCH --partition=gpu2
#SBATCH --exclude=ampere01,ampere04
#SBATCH --account=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8

CONDA_BASE=/zfs-home/202301034C/anaconda3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate semeval-qa311

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
MODEL=/zfs-home/202301034C/Iberlef2026/Grace/models/glm-4-9b-chat-hf
if [[ ! -f "$MODEL/config.json" ]]; then
    echo "ERROR: MODEL does not point to a local Hugging Face checkpoint: $MODEL" >&2
    exit 1
fi
cd $PH
mkdir -p logs experiments

# Architecture: ChatGLMForCausalLM — LoRA targets auto-detected from "glm-4" in model name:
#   query_key_value, dense, dense_h_to_4h, dense_4h_to_h
# GLM-4-9B is slightly larger (9B vs 7B), hence 64G RAM request.
echo "=== Fine-tuning GLM-4-9B-Chat with QLoRA (listwise) ==="
date
python scripts/ft_llm_ranker.py \
    --model_id   "$MODEL" \
    --train_csv  "$PH/data/train_large.csv" \
    --val_csv    "$PH/data/val_large.csv" \
    --output_dir "$PH/ft_glm4_9b_lora" \
    --epochs     3 \
    --lr         2e-4 \
    --batch_size 1 \
    --grad_accum 16 \
    --lora_r     64 \
    --lora_alpha 128

echo "GLM training done at $(date)"
