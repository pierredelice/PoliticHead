#!/bin/bash
# submit_pipeline.sh
# Submits the full train → eval pipeline with SLURM job dependencies.
#
# Dependency graph:
#
#   train_bgem3  ──┐
#                  ├── train_ce ──┐
#   train_llm    ──┘              ├── eval_ablation
#                                 ┘
#
# BGE-M3 and LLM train in parallel.
# CE starts only after BGE-M3 finishes (needs ft_bgem3_lora for hard-case scan).
# Ablation eval starts after both CE and LLM are done.
#
# Usage:
#   bash scripts/submit_pipeline.sh              # train everything
#   bash scripts/submit_pipeline.sh --skip-llm   # skip LLM (already trained)
#   bash scripts/submit_pipeline.sh --skip-bgem3 --skip-ce --skip-llm  # eval only

set -e

PH=/zfs-home/202301034C/PoliticHead/PoliticsHead

SKIP_BGE=0; SKIP_CE=0; SKIP_LLM=0
for arg in "$@"; do
    case $arg in
        --skip-bgem3) SKIP_BGE=1 ;;
        --skip-ce)    SKIP_CE=1  ;;
        --skip-llm)   SKIP_LLM=1 ;;
    esac
done

echo "=== PoliticHead pipeline submission ==="
echo "PH = $PH"
echo ""

# ── Step 1: BGE-M3 training ───────────────────────────────────────────────────
# Only skip if --skip-bgem3 is explicitly passed.
# The sbatch itself removes any existing ft_bgem3_lora before retraining.
if [ $SKIP_BGE -eq 1 ]; then
    echo "[SKIP] BGE-M3 training (--skip-bgem3 passed)"
    JID_BGE=""
else
    JID_BGE=$(sbatch --parsable "$PH/scripts/sbatch/train_bgem3.sbatch")
    echo "[SUBMITTED] train_bgem3  → job $JID_BGE"
fi

# ── Step 2a: LLM training (independent) ──────────────────────────────────────
# Only skip if --skip-llm is explicitly passed.
if [ $SKIP_LLM -eq 1 ]; then
    echo "[SKIP] LLM training (--skip-llm passed)"
    JID_LLM=""
else
    JID_LLM=$(sbatch --parsable "$PH/scripts/sbatch/llm_train.sbatch")
    echo "[SUBMITTED] train_llm    → job $JID_LLM"
fi

# ── Step 2b: CE training (after BGE-M3) ──────────────────────────────────────
# Only skip if --skip-ce is explicitly passed.
# The sbatch itself removes any existing ft_ce_lora before retraining.
if [ $SKIP_CE -eq 1 ]; then
    echo "[SKIP] CE training (--skip-ce passed)"
    JID_CE=""
else
    if [ -n "$JID_BGE" ]; then
        DEP_CE="--dependency=afterok:$JID_BGE"
    else
        DEP_CE=""
    fi
    JID_CE=$(sbatch --parsable $DEP_CE "$PH/scripts/sbatch/train_ce.sbatch")
    echo "[SUBMITTED] train_ce     → job $JID_CE  (depends on: ${JID_BGE:-none})"
fi

# ── Step 3: Ablation evaluation (after all training) ─────────────────────────
DEPS=""
for jid in "$JID_BGE" "$JID_CE" "$JID_LLM"; do
    if [ -n "$jid" ]; then
        DEPS="${DEPS:+$DEPS:}$jid"
    fi
done

if [ -n "$DEPS" ]; then
    DEP_EVAL="--dependency=afterok:$DEPS"
else
    DEP_EVAL=""
fi

JID_EVAL=$(sbatch --parsable $DEP_EVAL "$PH/scripts/sbatch/eval_ablation.sbatch")
echo "[SUBMITTED] eval_ablation → job $JID_EVAL  (depends on: ${DEPS:-none})"

echo ""
echo "=== Pipeline submitted ==="
echo "  BGE-M3 training:  ${JID_BGE:-skipped}"
echo "  LLM training:     ${JID_LLM:-skipped}"
echo "  CE training:      ${JID_CE:-skipped}"
echo "  Ablation eval:    $JID_EVAL"
echo ""
echo "Monitor with: squeue -u \$USER"
echo "Results will appear in: $PH/experiments/eval_ablation_results.json"
