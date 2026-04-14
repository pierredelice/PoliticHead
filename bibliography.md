# Bibliography — PoliticHeadlinES 2026 System Paper

---

## 1. Shared Task

```bibtex
@misc{politicheadlines2026,
  title         = {{PoliticHeadlinES}: Multimodal Headline Ranking in Spanish
                   Political News --- {IberLEF} 2026 Shared Task},
  author        = {Bernal-Beltr{\'a}n, Tom{\'a}s and Pan, Ronghao and
                   Garc{\'i}a-S{\'a}nchez, Francisco and
                   Garc{\'i}a-D{\'i}az, Jos{\'e} Antonio and
                   G{\'o}mez Naval{\'o}n, Jorge and
                   Valencia-Garc{\'i}a, Rafael},
  year          = {2026},
  note          = {IberLEF 2026, co-located with SEPLN 2026.
                   \url{https://www.codabench.org/competitions/13546/}}
}
```

> Task overview. Introduces the PA-nDCG@10 metric (α=0.9), the dataset of 100 training and 50 development Spanish political news articles, each paired with 10 candidate headlines, and the multimodal (text + image) ranking challenge.

---

## 2. Primary Model — BGE-M3

```bibtex
@inproceedings{chen2024bge,
  title     = {{BGE} {M3-Embedding}: Multi-Lingual, Multi-Functionality,
               Multi-Granularity Text Embeddings Through Self-Knowledge
               Distillation},
  author    = {Chen, Jianlyu and Xiao, Shitao and Zhang, Peitian and
               Luo, Kun and Lian, Defu and Liu, Zheng},
  booktitle = {Findings of the Association for Computational Linguistics:
               {ACL} 2024},
  pages     = {2318--2335},
  year      = {2024},
  address   = {Bangkok, Thailand},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2024.findings-acl.137},
  url       = {https://aclanthology.org/2024.findings-acl.137}
}
```

arXiv: `2402.03216`

> **Central contribution of our system.** Proposes a single XLM-RoBERTa-large encoder (~568M parameters, 8,192-token context) that simultaneously produces three retrieval signals — dense (CLS vector), sparse (SPLADE-style lexical weights), and multi-vector ColBERT late interaction — jointly trained via self-knowledge distillation. The extended context window is the critical factor enabling BGE-M3 to process full Spanish political articles without truncation, which we show is decisive for entity-completeness ranking.

---

## 3. BGE Family & FlagEmbedding Library

```bibtex
@misc{xiao2023cpack,
  title         = {{C-Pack}: Packaged Resources To Advance General
                   Chinese Embedding},
  author        = {Xiao, Shitao and Liu, Zheng and Zhang, Peitian and
                   Muennighoff, Niklas},
  year          = {2023},
  eprint        = {2309.07597},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2309.07597}
}

@software{flagembedding2024,
  author = {{FlagOpen Team, BAAI}},
  title  = {{FlagEmbedding}: Retrieval and Retrieval-Augmented {LLMs}},
  year   = {2024},
  url    = {https://github.com/FlagOpen/FlagEmbedding}
}
```

> Establishes the BGE model family with contrastive fine-tuning recipes and the FlagEmbedding library. Canonical citation for the library (`pip install FlagEmbedding`) and the `BGEM3FlagModel` API used in our implementation.

---

## 4. Baseline Dense Retrievers (E5)

```bibtex
@misc{wang2022e5,
  title         = {Text Embeddings by Weakly-Supervised Contrastive
                   Pre-training},
  author        = {Wang, Liang and Yang, Nan and Huang, Xiaolong and
                   Jiao, Binxing and Yang, Linjun and Jiang, Daxin and
                   Majumder, Rangan and Wei, Furu},
  year          = {2022},
  eprint        = {2212.03533},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2212.03533}
}

@misc{wang2024me5,
  title         = {Multilingual {E5} Text Embeddings: A Technical Report},
  author        = {Wang, Liang and Yang, Nan and Huang, Xiaolong and
                   Yang, Linjun and Majumder, Rangan and Wei, Furu},
  year          = {2024},
  eprint        = {2402.05672},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2402.05672}
}

@inproceedings{wang2024e5instruct,
  title     = {Improving Text Embeddings with Large Language Models},
  author    = {Wang, Liang and Yang, Nan and Huang, Xiaolong and
               Yang, Linjun and Majumder, Rangan and Wei, Furu},
  booktitle = {Proceedings of the 62nd Annual Meeting of the
               Association for Computational Linguistics},
  pages     = {11897--11916},
  year      = {2024},
  url       = {https://aclanthology.org/2024.acl-long.642}
}
```

arXiv for E5-Instruct: `2401.00368`

> **`multilingual-e5-large`** (wang2024me5): 560M-parameter multilingual bi-encoder with 512-token context. Used as Signal 2 in our retrieval ensemble; achieves 94% top-1 accuracy on the dev set but is limited by context truncation.
>
> **`multilingual-e5-large-instruct`** (wang2024e5instruct): Instruction-tuned variant trained on LLM-synthesised data. Used as Signal 3; allows task-specific query formulation via the `Instruct: ... \nQuery: ...` prefix.

---

## 5. BGE-M3 Architecture: Foundational Papers

### 5.1 RetroMAE — Pre-training backbone

```bibtex
@inproceedings{xiao2022retromae,
  title     = {{RetroMAE}: Pre-Training Retrieval-oriented Language Models
               via Masked Auto-Encoder},
  author    = {Xiao, Shitao and Liu, Zheng and Shao, Yingxia and Cao, Zhao},
  booktitle = {Proceedings of the 2022 Conference on Empirical Methods
               in Natural Language Processing},
  pages     = {538--548},
  year      = {2022},
  address   = {Abu Dhabi, UAE},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2022.emnlp-main.35}
}
```

arXiv: `2205.12035`

> The asymmetric masked auto-encoder pre-training used to extend XLM-RoBERTa to 8,192 tokens. Forces the `[CLS]` token to encode full document semantics, which is critical for dense retrieval quality on long inputs.

### 5.2 ColBERT — Multi-vector late interaction

```bibtex
@inproceedings{khattab2020colbert,
  title     = {{ColBERT}: Efficient and Effective Passage Search via
               Contextualized Late Interaction over {BERT}},
  author    = {Khattab, Omar and Zaharia, Matei},
  booktitle = {Proceedings of the 43rd International {ACM} {SIGIR}
               Conference on Research and Development in Information
               Retrieval},
  pages     = {39--48},
  year      = {2020},
  address   = {Virtual Event, China},
  publisher = {ACM},
  doi       = {10.1145/3397271.3401075},
  url       = {https://arxiv.org/abs/2004.12832}
}

@inproceedings{santhanam2022colbertv2,
  title     = {{ColBERTv2}: Effective and Efficient Retrieval via
               Lightweight Late Interaction},
  author    = {Santhanam, Keshav and Khattab, Omar and Saad-Falcon, Jon and
               Potts, Christopher and Zaharia, Matei},
  booktitle = {Proceedings of the 2022 Conference of the North American
               Chapter of the Association for Computational Linguistics:
               Human Language Technologies},
  pages     = {3715--3734},
  year      = {2022},
  address   = {Seattle, WA, USA},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2022.naacl-main.272},
  url       = {https://aclanthology.org/2022.naacl-main.272}
}
```

arXiv ColBERT: `2004.12832` · ColBERTv2: `2112.01488`

> BGE-M3's multi-vector head directly implements ColBERT's MaxSim operator: for each query token, the maximum dot-product over all document token vectors is summed. Cite when describing the colbert retrieval mode in the Methods section.

### 5.3 SPLADE — Sparse lexical weights

```bibtex
@inproceedings{formal2021splade,
  title     = {{SPLADE}: Sparse Lexical and Expansion Model for First
               Stage Ranking},
  author    = {Formal, Thibault and Piwowarski, Benjamin and
               Clinchant, St{\'e}phane},
  booktitle = {Proceedings of the 44th International {ACM} {SIGIR}
               Conference on Research and Development in Information
               Retrieval},
  pages     = {2288--2292},
  year      = {2021},
  address   = {Virtual Event, Canada},
  publisher = {ACM},
  doi       = {10.1145/3404835.3463098},
  url       = {https://arxiv.org/abs/2107.05720}
}

@misc{formal2021spladev2,
  title         = {{SPLADE} v2: Sparse Lexical and Expansion Model for
                   Information Retrieval},
  author        = {Formal, Thibault and Lassance, Carlos and Piwowarski,
                   Benjamin and Clinchant, St{\'e}phane},
  year          = {2021},
  eprint        = {2109.10086},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2109.10086}
}
```

> BGE-M3's sparse head applies a log-saturation activation (ReLU + log1p) to projected token representations, producing a vocabulary-space sparse weight vector — the same principle as SPLADE. Cite when explaining the `return_sparse` / `lexical_weights` output.

---

## 6. Rank Fusion

```bibtex
@inproceedings{cormack2009rrf,
  title     = {Reciprocal Rank Fusion Outperforms Condorcet and Individual
               Rank Learning Methods},
  author    = {Cormack, Gordon V. and Clarke, Charles L. A. and
               B{\"u}ttcher, Stefan},
  booktitle = {Proceedings of the 32nd International {ACM} {SIGIR}
               Conference on Research and Development in Information
               Retrieval},
  pages     = {758--759},
  year      = {2009},
  address   = {Boston, MA, USA},
  publisher = {ACM},
  doi       = {10.1145/1571941.1572114}
}
```

> Score-free rank fusion: `score(d) = Σ 1/(k + rank_i(d))` where k=60. Tested as an alternative ensemble method to weighted score fusion in our ablation study; BGE-M3 dense alone outperformed all fusion strategies.

---

## 7. Evaluation Benchmarks

```bibtex
@inproceedings{thakur2021beir,
  title     = {{BEIR}: A Heterogeneous Benchmark for Zero-Shot Evaluation
               of Information Retrieval Models},
  author    = {Thakur, Nandan and Reimers, Nils and R{\"u}ckl{\'e}, Andreas
               and Srivastava, Abhishek and Gurevych, Iryna},
  booktitle = {Thirty-fifth Conference on Neural Information Processing
               Systems Datasets and Benchmarks Track (Round 2)},
  year      = {2021},
  url       = {https://openreview.net/forum?id=wCu6T5xFjeJ}
}

@article{zhang2023miracl,
  title   = {{MIRACL}: A Multilingual Retrieval Dataset Covering 18
             Diverse Languages},
  author  = {Zhang, Xinyu and Thakur, Nandan and Ogundepo, Odunayo and
             Kamalloo, Ehsan and Alfonso-Hermelo, David and Li, Xiaoguang
             and Liu, Qun and Rezagholizadeh, Mehdi and Lin, Jimmy},
  journal = {Transactions of the Association for Computational Linguistics},
  volume  = {11},
  pages   = {1114--1131},
  year    = {2023},
  doi     = {10.1162/tacl_a_00595},
  url     = {https://aclanthology.org/2023.tacl-1.63}
}
```

arXiv BEIR: `2104.08663` · MIRACL: `2210.09984`

> BEIR (18 heterogeneous IR tasks, English) and MIRACL (18 languages) are the benchmarks on which BGE-M3 reports state-of-the-art results. Useful for situating our model choice in the broader IR literature.

---

## 8. Additional Methods

### 8.1 LLM-Embedder

```bibtex
@misc{zhang2023llmembedder,
  title         = {Retrieve Anything To Augment Large Language Models},
  author        = {Zhang, Peitian and Xiao, Shitao and Liu, Zheng and
                   Dou, Zhicheng and Nie, Jian-Yun},
  year          = {2023},
  eprint        = {2310.07554},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2310.07554}
}
```

> Multi-task instruction-tuned retrieval for RAG; a precursor to BGE-M3's unified multi-functionality design.

### 8.2 Making Text Embedders Few-Shot Learners (BGE reranker v2.5)

```bibtex
@misc{li2024fewshotembedders,
  title         = {Making Text Embedders Few-Shot Learners},
  author        = {Li, Chaofan and Qin, MingHao and Xiao, Shitao and
                   Chen, Jianlyu and Luo, Kun and Shao, Yingxia and
                   Lian, Defu and Liu, Zheng},
  year          = {2024},
  eprint        = {2409.15700},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2409.15700}
}
```

> Covers `bge-reranker-v2-m3` and `bge-reranker-v2.5-gemma2-lightweight`. Cite when mentioning the cross-encoder ablation (Section 18 of the notebook).

---

## 9. Quick Reference: arXiv IDs

| Model / Paper | arXiv |
|---|---|
| BGE-M3 | `2402.03216` |
| C-Pack / BGE original | `2309.07597` |
| LLM-Embedder | `2310.07554` |
| BGE few-shot / reranker v2.5 | `2409.15700` |
| E5 (original) | `2212.03533` |
| Multilingual E5 | `2402.05672` |
| E5-Instruct | `2401.00368` |
| RetroMAE | `2205.12035` |
| ColBERT | `2004.12832` |
| ColBERTv2 | `2112.01488` |
| SPLADE | `2107.05720` |
| SPLADE v2 | `2109.10086` |
| BEIR | `2104.08663` |
| MIRACL | `2210.09984` |

---

## 10. Methods Section Snippets

### BGE-M3 description

> We use **BGE-M3** (Chen et al., 2024), a unified multilingual encoder (~568M parameters) built on XLM-RoBERTa-large and pre-trained with RetroMAE (Xiao et al., 2022) to support input sequences of up to **8,192 tokens**. BGE-M3 simultaneously produces three retrieval signals from a single forward pass: (1) a **dense vector** from the `[CLS]` token for global semantic similarity; (2) **sparse lexical weights** over the vocabulary following a SPLADE-style log-saturation activation (Formal et al., 2021), enabling precise term matching; and (3) **multi-vector ColBERT representations** (Khattab and Zaharia, 2020) using token-level late interaction. The three heads are jointly trained via **self-knowledge distillation**, where their combined score serves as a soft teacher signal (Chen et al., 2024).

### Context window motivation

> Standard bi-encoder models such as `multilingual-e5-large` (Wang et al., 2024) operate with a 512-token context limit, which silently truncates long Spanish political news articles. BGE-M3's 8,192-token window allows it to process the full article body in a single pass — a critical advantage when key named entities appear beyond the first paragraph, as we demonstrate in our error analysis (Section 4).

### Hybrid score fusion

> Following the BGE-M3 paper, we combine the dense and sparse signals with weights (w_dense=0.9, w_sparse=0.1), yielding PA-nDCG=0.9562 on the 50-row development set — an improvement of +0.0196 over our initial E5+E5i+TF-IDF ensemble (0.9366) and above the best-reported leaderboard result at submission time (0.955).
