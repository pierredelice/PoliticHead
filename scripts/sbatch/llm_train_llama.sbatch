#!/bin/bash
#SBATCH --job-name=ph_train_llama
#SBATCH --output=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/llama_train_%j.out
#SBATCH --error=/zfs-home/202301034C/PoliticHead/PoliticsHead/logs/llama_train_%j.err
#SBATCH --partition=gpu2
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16

CONDA_BASE=/zfs-home/202301034C/anaconda3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate semeval-qa311
echo "Using Python: $(which python)"
python --version

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_TF=0
export USE_FLAX=0

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
MODEL=/zfs-home/202301034C/Iberlef2026/Grace/models/llama-3.1-8b-instruct
if [[ ! -f "$MODEL/config.json" ]]; then
    echo "ERROR: MODEL does not point to a local Hugging Face checkpoint: $MODEL" >&2
    echo "The Llama directory exists but appears incomplete. Download the gated model files before submitting this job." >&2
    exit 1
fi
cd "$PH"
mkdir -p logs experiments

# Architecture: LlamaForCausalLM — same LoRA targets as Qwen2, auto-detected
echo "=== Fine-tuning Llama-3.1-8B-Instruct with QLoRA (listwise) ==="
date
python scripts/ft_llm_ranker.py \
    --model_id   "$MODEL" \
    --train_csv  "$PH/data/train_large.csv" \
    --val_csv    "$PH/data/val_large.csv" \
    --output_dir "$PH/ft_llama3_1_lora" \
    --epochs     3 \
    --lr         2e-4 \
    --batch_size 1 \
    --grad_accum 16 \
    --lora_r     64 \
    --lora_alpha 128

echo "LLaMA training done at $(date)"
