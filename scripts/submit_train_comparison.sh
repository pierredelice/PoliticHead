#!/bin/bash
# Submit paper-valid train/validation jobs for comparison LLMs.
#
# Usage:
#   bash scripts/submit_train_comparison.sh
#   bash scripts/submit_train_comparison.sh mistral salamandra teuken
#
# The evaluation job runs after all selected training jobs finish successfully.

set -euo pipefail

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
SBATCH=$PH/scripts/sbatch

if [ "$#" -eq 0 ]; then
    MODELS=(mistral salamandra teuken eurollm)
else
    MODELS=("$@")
fi

echo "=== PoliticHeadlines 2026 comparison LLM pipeline ==="
echo "Models : ${MODELS[*]}"
echo "Data   : $PH/data/train_large.csv -> $PH/data/val_large.csv"
echo ""

TRAIN_JIDS=()
for MODEL in "${MODELS[@]}"; do
    JID=$(sbatch --parsable \
        --job-name="ph_train_cmp_${MODEL}" \
        --output="$PH/logs/train_cmp_${MODEL}_%j.out" \
        --error="$PH/logs/train_cmp_${MODEL}_%j.err" \
        --export=MODEL="$MODEL" \
        "$SBATCH/llm_train_comparison.sbatch")
    JID=${JID%%;*}
    if [[ -z "$JID" ]]; then
        echo "ERROR: failed to submit training job for model '$MODEL'" >&2
        exit 1
    fi
    echo "Submitted train $MODEL -> job $JID"
    TRAIN_JIDS+=("$JID")
done

DEP=$(IFS=:; echo "afterok:${TRAIN_JIDS[*]}")
# Do not use commas inside --export values (comma is sbatch's var separator).
EVAL_MODELS=$(IFS=:; echo "${MODELS[*]}")
EXPORTS="ALL,EVAL_MODELS=${EVAL_MODELS},LORA_SUFFIX="
EVAL_JID=$(sbatch --parsable --dependency="$DEP" --export="$EXPORTS" "$SBATCH/eval_llm_models.sbatch")
EVAL_JID=${EVAL_JID%%;*}
if [[ -z "$EVAL_JID" ]]; then
    echo "ERROR: failed to submit eval_llm_models job" >&2
    exit 1
fi

echo ""
echo "Submitted eval_llm_models -> job $EVAL_JID"
echo "Depends on: ${TRAIN_JIDS[*]}"
echo ""
echo "Track progress:"
echo "  squeue -u \$USER"
echo "  tail -f $PH/logs/train_cmp_<model>_<jobid>.out"
echo "  tail -f $PH/logs/eval_llm_models_${EVAL_JID}.out"
