#!/bin/bash
# ============================================================
# submit_train_all.sh — retrain all 4 LLMs on full 16k dataset
#                       then evaluate with eval_llm_models.py
#
# Usage:
#   bash scripts/submit_train_all.sh            # all 4 models
#   bash scripts/submit_train_all.sh qwen       # single model
#   bash scripts/submit_train_all.sh qwen llama # two models
# ============================================================

set -e
PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
SBATCH=$PH/scripts/sbatch

# Which models to train (default: all four)
MODELS=("${@:-qwen deepseek llama glm}")
if [ $# -eq 0 ]; then
    MODELS=(qwen deepseek llama glm)
else
    MODELS=("$@")
fi

echo "=== PoliticHeadlines 2026 — full retrain pipeline ==="
echo "Models : ${MODELS[*]}"
echo "Data   : $PH/data/train_full.csv  (16 030 rows)"
echo ""

# Verify data file exists
if [ ! -f "$PH/data/train_full.csv" ]; then
    echo "ERROR: data/train_full.csv not found."
    echo "Run:  python3 -c \""
    echo "  import pandas as pd"
    echo "  tr = pd.read_csv('data/train_large.csv')"
    echo "  vl = pd.read_csv('data/val_large.csv')"
    echo "  pd.concat([tr,vl]).to_csv('data/train_full.csv', index=False)\""
    exit 1
fi

TRAIN_JIDS=()
for MODEL in "${MODELS[@]}"; do
    JID=$(sbatch --export=MODEL=$MODEL $SBATCH/llm_train_full.sbatch | awk '{print $NF}')
    echo "Submitted train $MODEL → job $JID"
    TRAIN_JIDS+=("$JID")
done

# Build SLURM dependency string: all training jobs must finish before eval
DEP=$(IFS=:; echo "afterok:${TRAIN_JIDS[*]}")

# Submit evaluation job that runs after ALL training jobs complete
EVAL_JID=$(sbatch --dependency=$DEP $SBATCH/eval_llm_models.sbatch | awk '{print $NF}')
echo ""
echo "Submitted eval_llm_models (all 4 models) → job $EVAL_JID"
echo "  Depends on: ${TRAIN_JIDS[*]}"
echo ""
echo "Track progress:"
echo "  squeue -u \$USER"
echo "  tail -f $PH/logs/train_full_<model>_<jobid>.out"
echo "  tail -f $PH/logs/eval_llm_models_${EVAL_JID}.out"
