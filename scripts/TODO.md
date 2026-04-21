# What's missing:
  - ft_bgem3_lora/ was trained on only 100-article triplets. It needs retraining on train_large.csv (12,824 rows) —
  ft_bgem3_triplets_large.json (384k lines) is already ready.
  - All 4 LLM adapters exist (trained on train_large). The full ablation eval (eval_ablation.py) just hasn't run to
  completion yet.

  Two commands to submit (with SLURM dependency):

  # Step 1: retrain BGE-M3 on large triplets (uses train_bgem3.sbatch which already has the right args)
  BGEM3_JOB=$(sbatch scripts/sbatch/train_bgem3.sbatch | awk '{print $NF}')
  echo "Submitted BGE-M3 training: job $BGEM3_JOB"

  # Step 2: run full ablation (TF-IDF → BGE-M3 → CE → Qwen/DeepSeek/Llama/GLM) after BGE-M3 finishes
  sbatch --dependency=afterok:$BGEM3_JOB scripts/sbatch/eval_ablation.sbatch

  This will produce experiments/eval_ablation_results.json with all the "pending" values in your ablation table:
  - TF-IDF on val_large
  - BGE-M3 dense / hybrid
  - BGE-M3 FT (retrained on 12k)
  - CE only
  - BGE-M3 FT + CE blend
  - All 4 LLMs solo + full ensemble

  One note: the CE (ft_ce_listwise_lora/) was trained on 100 articles only, but since w_ce=0.0 is already optimal in your
  sweep, it won't affect the blend results — no need to retrain it.

✻ Brewed for 5m 56s

※ recap: Retraining BGE-M3 on the 12k dataset and running a full ablation eval on val_large to fill in the pending table
  values. Next: submit the two sbatch commands shown above. (disable recaps in /config)