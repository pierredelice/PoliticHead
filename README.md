# PoliticHeadlinES 2026 -- Hybrid Retrieval + Cross-Encoder Reranking

**IberLEF 2026 Shared Task** (co-located with SEPLN 2026)
**Task:** Given a Spanish political news article and 10 candidate headlines, rank them by faithfulness.
**Metric:** PA-nDCG@10 (alpha=0.9, hard constraint on top-1 accuracy).
**Dataset:** 100 training + 50 development articles.

---

## Results Summary

| # | System | PA-nDCG | Top-1 | Delta | Key Insight |
|---|--------|---------|-------|-------|-------------|
| 1 | TF-IDF baseline | 0.8258 | 83% | -- | Lexical overlap only |
| 2 | E5 + E5i + TF-IDF ensemble | 0.9366 | 94% | +0.1108 | Semantic understanding beats lexical |
| 3 | **BGE-M3** dense+sparse hybrid | 0.9562 | 96% | +0.0196 | 8,192-token context captures full articles |
| 4 | BGE-M3 + LoRA fine-tuning | 0.9563 | 96% | +0.0001 | Marginal; pre-trained already strong |
| 5 | **BGE-M3 + Cross-Encoder reranking** | **0.9764** | **98%** | **+0.0201** | Full attention over (article, title) pairs |

**Final system:** 3-way blend of cross-encoder, fine-tuned BGE-M3, and original BGE-M3.

---

## System Architecture

```
                      article_body + title_k
                              |
              +---------------+---------------+
              |               |               |
         Original         LoRA FT        Cross-Encoder
         BGE-M3           BGE-M3         (bge-reranker-v2-m3
      (dense+sparse)    (dense only)       + LoRA r=8)
              |               |               |
         minmax(s)       minmax(s)       sigmoid(logit)
              |               |               |
              +---w_ft=0.2----+               |
              |  hybrid_bgem3 |               |
              +-------w_ce=0.5----------------+
                              |
                      final_score(k)
                              |
                         argsort -> ranking
```

**Blend formula:**
```
hybrid_bgem3 = 0.2 * ft_score + 0.8 * orig_score
final        = 0.5 * CE_score + 0.5 * hybrid_bgem3
```

---

## Why Each Step Matters (Paper Justification)

### Step 1 -> 2: Lexical to Semantic (+0.1108)

TF-IDF matches surface tokens but fails when headlines paraphrase the article
(e.g., "dimite" vs "presenta su renuncia"). Multilingual E5 embeddings capture
these semantic equivalences. The 3-signal ensemble (E5 + E5-Instruct + TF-IDF)
reaches 94% top-1.

### Step 2 -> 3: Context Window Breakthrough (+0.0196)

E5 truncates input at 512 tokens (~300 words). Spanish political articles
average 800+ words, so entity names and key actions beyond paragraph 1 are lost.
BGE-M3 processes **8,192 tokens** -- the full article -- capturing entities
mentioned deep in the text. Additionally, its hybrid dense+sparse scoring
provides complementary lexical-exact and semantic signals.

**Ablation (from `run_experiments.sh` Step 5):**
- Dense only:                 0.9562 PA-nDCG, 96% top-1
- Sparse only:                0.5280 PA-nDCG, 40% top-1
- Dense(0.9) + Sparse(0.1):  0.9562 PA-nDCG, 96% top-1

### Step 3 -> 4: LoRA Fine-Tuning (marginal +0.0001)

LoRA (r=4, alpha=8) trained on 6,126 augmented triplets from the 100-article
train set. The minimal gain confirms that pre-trained BGE-M3 already
generalizes well to Spanish political text. Fine-tuning on 100 examples
risks overfitting more than it helps. We keep it at w_ft=0.2 as a
conservative blend.

### Step 4 -> 5: Cross-Encoder Reranking (+0.0201)

The bi-encoder encodes article and title **independently**, so it cannot model
token-level interactions between them. The cross-encoder (`bge-reranker-v2-m3`)
applies **full self-attention over the concatenated (article, title) pair**,
enabling it to verify:
- Entity consistency (does the headline name match the article's protagonist?)
- Action accuracy (does the verb match the event described?)
- Tone and framing alignment

Fine-tuned with LoRA (r=8, alpha=16) on 1,000 graded pairs from train set,
using MSE loss on sigmoid scores. This fixed **1 of 2 remaining hard cases**
(from 96% to 98% top-1).

---

## File Index

### Core Scripts (run these to reproduce)

| File | Purpose |
|------|---------|
| `run_experiments.sh` | Full reproducible pipeline -- runs all steps sequentially |
| `ft_bgem3_train.py` | LoRA fine-tuning of BGE-M3 bi-encoder + weight sweep |
| `ft_ce_train.py` | LoRA fine-tuning of cross-encoder + 3-way blend sweep |
| `ft_bgem3_predict.py` | Final inference: 3-way blend -> `results.csv` |
| `ft_train.py` | LoRA fine-tuning of E5 (Stage 2 ablation, superseded by BGE-M3) |

### Notebooks (exploration & ablation -- narrative order)

| Notebook | Stage | Description |
|----------|-------|-------------|
| `PoliticHeadlinES_2026_Baseline.ipynb` | 1 | TF-IDF + CLIP baseline (0.8258) |
| `PoliticHeadlinES_2026_E5_BLIP.ipynb` | 2 | E5 semantic matching + BLIP image captions |
| `PoliticHeadlinES_2026_Step3_LLM_Ranker.ipynb` | 2b | LLM ensemble experiment (negative result) |
| `PoliticHeadlinES_2026_Final_System.ipynb` | 3-5 | BGE-M3, ablations, LoRA, cross-encoder |

### Trained Models (LoRA adapters)

| Directory | Base Model | Params | Size |
|-----------|-----------|--------|------|
| `ft_bgem3_lora/` | BAAI/bge-m3 | r=4, alpha=8 | 1.6 MB |
| `ft_ce_lora/` | BAAI/bge-reranker-v2-m3 | r=8, alpha=16 | 7.4 MB |
| `ft_e5_lora/` | intfloat/multilingual-e5-large | r=8, alpha=16 | 3.2 MB |

### Results & Metrics

| File | Content |
|------|---------|
| `results.metrics.json` | TF-IDF baseline: 0.8258 mean PA-nDCG |
| `ft_eval_results.json` | E5 + LoRA weight sweep: best 0.9367 |
| `ft_bgem3_results.json` | BGE-M3 + LoRA weight sweep: best 0.9563 |
| `ft_ce_results.json` | Cross-encoder weight sweep: **best 0.9764** |
| `results.csv` | Final submission predictions (50 rows) |
| `results.zip` | Submission archive for Codabench |

### Training Data

| File | Content |
|------|---------|
| `train_public.csv` | 100 articles with ground-truth rankings |
| `dev_public.csv` | 50 articles with ground-truth rankings |
| `ft_bgem3_triplets_augmented.json` | 6,126 triplets for BGE-M3 LoRA |
| `ft_bgem3_triplets.json` | 3,312 base triplets (before augmentation) |
| `ft_triplets.json` | 4,500 triplets for E5 LoRA |

### Archive (intermediate experiments, not part of final system)

| File | Notes |
|------|-------|
| `results_final.csv` | Previous best (E5 ensemble) |
| `results_final_bgem3.csv` | BGE-M3 standalone submission |
| `results_final_llm.csv` | LLM ensemble submission |
| `results_e5_blip.csv` | E5 + BLIP submission |
| `results_llm_ensemble.csv` | E5 + LLM triple ensemble |
| `llm_round2_results.csv` | LLM iteration |
| `llm_preds_fixed.json` | LLM ranking predictions |
| `llm_preds_faithful.json` | LLM ranking predictions (v2) |
| `llm_train_preds.json` | LLM predictions on train set |
| `anchors.json` | Anchor headlines for LLM prompting |
| `e5_finetuned_politicheadlines/` | Full E5 model (2.2 GB, superseded) |

---

## Reproduction

### Prerequisites

```bash
# Apple Silicon Mac with MPS (or change DEVICE in scripts)
conda activate base
pip install torch sentence-transformers transformers FlagEmbedding peft datasets scikit-learn
```

### Quick: Run the full pipeline

```bash
bash run_experiments.sh
```

### Step-by-step

```bash
# Step 1-6: Baselines + BGE-M3 + LoRA (see run_experiments.sh)

# Step 7: Cross-encoder fine-tuning (the key contribution)
python ft_ce_train.py

# Step 8: Generate final submission with 3-way blend
python ft_bgem3_predict.py
zip -j results.zip results.csv
```

---

## Key Negative Results (for paper discussion)

1. **LLM ranking (DeepSeek-R1 120B) hurts.** PA-nDCG = 0.1371 standalone.
   Structured reasoning doesn't help when the task is fine-grained semantic
   matching rather than comprehension.

2. **LoRA fine-tuning on 100 examples gives minimal ROI.** BGE-M3 zero-shot
   (0.9562) vs fine-tuned (0.9563). The pre-trained model already encodes
   the relevant linguistic knowledge for Spanish political text.

3. **CLIP multimodal fails on domain-specific text.** CLIP's cross-modal
   alignment is unreliable for out-of-distribution Spanish political imagery.
   BLIP captioning (image-to-text) is more robust.

---

## Citation

See `bibliography.md` for the full bibliography (BibTeX) covering BGE-M3,
LoRA, cross-encoders, E5, BLIP, and the shared task.
