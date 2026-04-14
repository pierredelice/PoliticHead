"""
gen_triplets_large.py
Splits test_public/train_public.csv (16 030 rows) into train/val and generates
BGE-M3 triplets {anchor, positive, negative} from the ranked labels.

Triplet strategy (per article):
  positive  = title at rank 1 (y_true[0])
  hard neg  = titles at rank 2, 3, 4  (closest competitors)
  easy neg  = titles at rank 8, 9, 10 (clearly worse)
→ ~5 triplets per article = ~70 000 total (manageable for LoRA training)

Outputs:
  data/train_large.csv        (12 824 rows, ~80 %)
  data/val_large.csv          ( 3 206 rows, ~20 %)
  ft_bgem3_triplets_large.json
"""

import json, random, pandas as pd
from pathlib import Path

BASE       = "/zfs-home/202301034C/PoliticHead/PoliticsHead"
INPUT_CSV  = f"{BASE}/test_public/train_public.csv"
TRAIN_CSV  = f"{BASE}/data/train_large.csv"
VAL_CSV    = f"{BASE}/data/val_large.csv"
TRIPLET_OUT = f"{BASE}/ft_bgem3_triplets_large.json"
VAL_RATIO  = 0.20
SEED       = 42
TITLE_COLS = [f"title_{i}" for i in range(1, 11)]

# Hard negatives: ranks 2, 3, 4  (0-indexed: 1, 2, 3)
# Easy negatives: ranks 8, 9, 10 (0-indexed: 7, 8, 9)
HARD_NEG_RANKS = [1, 2, 3]
EASY_NEG_RANKS = [7, 8, 9]


def parse_rank(s):
    return [t.strip() for t in str(s).split() if t.strip()]


def title_map(row):
    return {f"t{i}": str(row.get(f"title_{i}", "") or "") for i in range(1, 11)}


def build_triplets(df):
    triplets = []
    for _, row in df.iterrows():
        body    = str(row.get("article_body", "") or "")[:1024]  # truncate for JSON size
        ranked  = parse_rank(row.get("y_true", ""))
        if len(ranked) < 4:
            continue
        tmap    = title_map(row)
        pos_key = ranked[0]
        positive = tmap.get(pos_key, "")
        if not positive:
            continue

        neg_ranks = HARD_NEG_RANKS + EASY_NEG_RANKS
        for neg_idx in neg_ranks:
            if neg_idx >= len(ranked):
                continue
            neg_key  = ranked[neg_idx]
            negative = tmap.get(neg_key, "")
            if negative and negative != positive:
                triplets.append({
                    "anchor":   body,
                    "positive": positive,
                    "negative": negative,
                })
    return triplets


if __name__ == "__main__":
    Path(f"{BASE}/data").mkdir(exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows from {INPUT_CSV}")

    # Shuffle and split
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_val   = int(len(df) * VAL_RATIO)
    val_df  = df.iloc[:n_val]
    train_df = df.iloc[n_val:]

    val_df.to_csv(VAL_CSV, index=False)
    train_df.to_csv(TRAIN_CSV, index=False)
    print(f"Train: {len(train_df)}  Val: {len(val_df)}")

    # Build triplets from training set only
    triplets = build_triplets(train_df)
    random.seed(SEED)
    random.shuffle(triplets)

    with open(TRIPLET_OUT, "w", encoding="utf-8") as f:
        json.dump(triplets, f, ensure_ascii=False, indent=1)

    print(f"Triplets: {len(triplets):,}  →  {TRIPLET_OUT}")
    print(f"  ~{len(triplets)/len(train_df):.1f} triplets/article")
