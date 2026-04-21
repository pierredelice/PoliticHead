# Scripts Map — PoliticHeadlines 2026

## Approach evolution (old → new)

### OLD: Retrieval-based (TF-IDF / dense retrieval / reranking)
| Script | What it does | Adapter |
|---|---|---|
| `ft_train.py` | Early bi-encoder training (superseded by ft_bgem3_train) | — |
| `ft_bgem3_train.py` | BGE-M3 contrastive fine-tuning | `ft_bgem3_lora/` |
| `ft_ce_train.py` | Pointwise CE reranker training (v2) | `ft_ce_lora/` (deleted) |
| `ft_ce_train_v1.py` | Pointwise CE reranker (v1) | — |
| `ft_ce_listwise_train.py` | **Listwise** CE reranker — final CE model | `ft_ce_listwise_lora/` |

### NEW: Generative listwise LLM ranking
| Script | What it does | Adapter(s) |
|---|---|---|
| `ft_llm_ranker.py` | QLoRA training for any LLM family | `ft_{model}_lora/` |
| `ft_llm_ranker_augmented.py` | Same + data augmentation variant | `ft_{model}_lora/` |

---

## Training SLURM scripts (`sbatch/`)
| File | Model | → Adapter |
|---|---|---|
| `train_bgem3.sbatch` | BGE-M3 | `ft_bgem3_lora/` |
| `train_ce.sbatch` | CE listwise | `ft_ce_listwise_lora/` |
| `llm_train.sbatch` | Qwen 2.5-7B | `ft_qwen_lora/` |
| `llm_train_deepseek.sbatch` | DeepSeek-R1-7B | `ft_deepseek_r1_lora/` |
| `llm_train_llama.sbatch` | Llama-3.1-8B | `ft_llama3_1_lora/` |
| `llm_train_glm.sbatch` | GLM-4-9B | `ft_glm4_9b_lora/` |

---

## Evaluation scripts
| Script | Dataset | Purpose |
|---|---|---|
| `eval_full.py` | train_public (16 030) | BGE-M3+CE retrieval pipeline |
| `ft_bgem3_predict.py` | train_public | BGE-M3 weight sweep |
| `eval_llm.py` | val_large (3 206) | Qwen ensemble, 1-GPU |
| **`eval_llm_models.py`** | val_large | **Any LLM, 4-GPU, fair comparison** |
| `eval_three_llms.py` | val_large | LLM-only (no retrieval), diagnostic |
| **`eval_ablation.py`** | val_large | **Full paper ladder: TF-IDF → all LLMs** |

---

## Trained adapters on disk
```
ft_bgem3_lora/          ← BGE-M3 bi-encoder FT
ft_ce_listwise_lora/    ← CE listwise reranker
ft_qwen_lora/           ← Qwen 2.5-7B QLoRA   (PA-nDCG: 0.9455†)
ft_deepseek_r1_lora/    ← DeepSeek-R1-7B QLoRA (PA-nDCG: 0.6543†*)
ft_llama3_1_lora/       ← Llama 3.1-8B QLoRA   (PA-nDCG: 0.3738†*)
ft_glm4_9b_lora/        ← GLM-4-9B QLoRA        (pending)
```
† val_large.csv, w_ce=0.2, w_llm=0.6  
\* preliminary — CE inconsistency in job 19870; clean rerun pending

---

## Next steps
1. `sbatch scripts/sbatch/eval_llm_models.sbatch` — rerun all 4 LLMs with w_ce=0.0, fixed parse_ranking
2. `sbatch scripts/sbatch/eval_ablation.sbatch` — full TF-IDF → all LLMs table for paper
