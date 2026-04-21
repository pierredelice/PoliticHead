#!/bin/bash
# Submit comparison LLM training jobs, then run the full eval_ablation only after
# both existing LLM training jobs and comparison training jobs finish successfully.
#
# Usage:
#   bash scripts/submit_eval_ablation_with_comparisons.sh 20297 20280 20284
#
# If the comparison jobs were already submitted, reuse them instead of submitting
# duplicates:
#   COMPARISON_JOB_IDS="20336 20337 20338" \
#     bash scripts/submit_eval_ablation_with_comparisons.sh 20297 20280 20284
#
# Optional:
#   COMPARISON_MODELS="mistral salamandra teuken" bash scripts/submit_eval_ablation_with_comparisons.sh ...

set -euo pipefail

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead
SBATCH=$PH/scripts/sbatch

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 EXISTING_JOB_ID [EXISTING_JOB_ID ...]" >&2
    echo "Example: $0 20297 20280 20284" >&2
    exit 2
fi

EXISTING_JOB_IDS=("$@")

if [[ -n "${COMPARISON_JOB_IDS:-}" ]]; then
    read -r -a TRAIN_JIDS <<< "$COMPARISON_JOB_IDS"
    echo "Using existing comparison training jobs: ${TRAIN_JIDS[*]}"
else
    COMPARISON_MODELS=${COMPARISON_MODELS:-"mistral salamandra teuken"}
    read -r -a MODELS <<< "$COMPARISON_MODELS"

    TRAIN_JIDS=()
    for MODEL in "${MODELS[@]}"; do
        JID=$(sbatch \
            --parsable \
            --job-name="ph_train_cmp_${MODEL}" \
            --output="$PH/logs/train_cmp_${MODEL}_%j.out" \
            --error="$PH/logs/train_cmp_${MODEL}_%j.err" \
            --export=MODEL="$MODEL" \
            "$SBATCH/llm_train_comparison.sbatch")
        JID=${JID%%;*}
        echo "Submitted train $MODEL -> job $JID"
        TRAIN_JIDS+=("$JID")
    done
fi

ALL_JIDS=("${EXISTING_JOB_IDS[@]}" "${TRAIN_JIDS[@]}")
DEP=$(IFS=:; echo "afterok:${ALL_JIDS[*]}")

EVAL_JID=$(sbatch --parsable --dependency="$DEP" "$SBATCH/eval_ablation.sbatch")
EVAL_JID=${EVAL_JID%%;*}

echo ""
echo "Submitted eval_ablation -> job $EVAL_JID"
echo "Dependency: $DEP"
echo ""
echo "Track progress:"
echo "  squeue -u \$USER"
echo "  tail -f $PH/logs/eval_ablation_${EVAL_JID}.out"
