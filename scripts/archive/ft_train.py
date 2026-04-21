import json, random, math, numpy as np, pandas as pd, torch
from pathlib import Path
from datasets import Dataset as HFDataset
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.trainer import SentenceTransformerTrainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from peft import get_peft_model, LoraConfig, TaskType

DEVICE       = "mps"
MODEL_PATH   = "ft_e5_lora"
TRIPLET_FILE = "ft_triplets.json"
EVAL_FILE    = "ft_eval_results.json"
DEV_CSV      = "/Users/pierredelice/Library/CloudStorage/Dropbox/Mac/Documents/GitHub/PoliticsHead/dev_public.csv"
TRAIN_CSV    = "/Users/pierredelice/Library/CloudStorage/Dropbox/Mac/Documents/GitHub/PoliticsHead/train_public.csv"
MAX_CHARS    = 2000
TITLE_COLS   = [f"title_{i}" for i in range(1, 11)]
ALPHA, K     = 0.9, 10

print(f"Device: {DEVICE}")
if DEVICE == "mps":
    print(f"MPS start: {torch.mps.current_allocated_memory()/1e9:.2f} GB")

# ── helpers ────────────────────────────────────────────────────────────────
def get_titles(row):
    return [str(row.get(c,"") or "") for c in TITLE_COLS]

def minmax(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx-mn < 1e-12 else (x-mn)/(mx-mn)

def parse_rank(s):
    if not s or (isinstance(s,float) and np.isnan(s)): return []
    return [p.strip() for p in str(s).replace(","," ").split() if p.strip()]

def tok2col(t):
    try: return int(str(t)[1:])
    except: return None

def unique_cols(toks):
    out,seen=[],set()
    for t in toks:
        c=tok2col(t)
        if c and 1<=c<=10 and c not in seen: seen.add(c); out.append(c)
    return out

def ndcg(pred,ideal,k=10):
    if not ideal: return 0.0
    ir={c:i for i,c in enumerate(ideal)}
    gain=lambda c: float(len(ideal)-ir[c]) if c in ir else 0.0
    dcg =sum(gain(c)/math.log2(i+2) for i,c in enumerate(pred[:k]))
    idcg=sum(gain(c)/math.log2(i+2) for i,c in enumerate(ideal[:k]))
    return max(0.0,min(1.0,dcg/idcg)) if idcg>0 else 0.0

def pa_ndcg(pred_toks,true_toks):
    ideal=unique_cols(true_toks); pred=unique_cols(pred_toks)
    if not ideal or not pred or pred[0]!=ideal[0]: return 0.0
    p=[c for c in pred if c!=ideal[0]]; i=[c for c in ideal if c!=ideal[0]]
    return ALPHA+(1-ALPHA)*ndcg(p,i)

# ── load data ──────────────────────────────────────────────────────────────
train_df = pd.read_csv(TRAIN_CSV)
dev_df   = pd.read_csv(DEV_CSV)
print(f"Train: {len(train_df)} | Dev: {len(dev_df)}")

# ── fit TF-IDF ─────────────────────────────────────────────────────────────
corpus=[str(r.get("article_body","") or "") for _,r in train_df.iterrows()]
for _,r in train_df.iterrows(): corpus.extend(get_titles(r))
tfidf=TfidfVectorizer(max_features=50_000,ngram_range=(1,2),min_df=1)
tfidf.fit(corpus)
def tfidf_sc(body,titles):
    sv=tfidf.transform([str(body or "")]); tv=tfidf.transform(titles)
    return cosine_similarity(sv,tv)[0]

# ── train or load ──────────────────────────────────────────────────────────
if not Path(MODEL_PATH).exists():
    with open(TRIPLET_FILE) as f: data=json.load(f)
    random.seed(42); random.shuffle(data)
    print(f"Loaded {len(data)} triplets")

    model=SentenceTransformer("intfloat/multilingual-e5-large",device=DEVICE)
    lora_cfg=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,r=8,lora_alpha=16,
        target_modules=["query","value"],lora_dropout=0.05)
    model[0].auto_model=get_peft_model(model[0].auto_model,lora_cfg)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    total=sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,}/{total:,} ({100*trainable/total:.2f}%)")

    hf_ds=HFDataset.from_dict({"anchor":[d["anchor"] for d in data],
        "positive":[d["positive"] for d in data],
        "negative":[d["negative"] for d in data]})
    loss_fn=losses.TripletLoss(model=model,
        distance_metric=losses.TripletDistanceMetric.COSINE,triplet_margin=0.15)
    args=SentenceTransformerTrainingArguments(output_dir=MODEL_PATH,
        num_train_epochs=1,per_device_train_batch_size=4,
        gradient_accumulation_steps=4,warmup_ratio=0.1,
        fp16=False,bf16=False,learning_rate=2e-4,
        logging_steps=20,save_strategy="no",report_to="none")
    SentenceTransformerTrainer(model=model,args=args,
        train_dataset=hf_ds,loss=loss_fn).train()
    model.save_pretrained(MODEL_PATH)
    print(f"Saved: {MODEL_PATH}")
else:
    print(f"Loading existing model from {MODEL_PATH}...")
    model=SentenceTransformer(MODEL_PATH,device=DEVICE)
    print("Loaded.")

# ── load originals for comparison ──────────────────────────────────────────
print("Loading original E5 + E5i for comparison...")
e5  =SentenceTransformer("intfloat/multilingual-e5-large",         device=DEVICE)
e5i =SentenceTransformer("intfloat/multilingual-e5-large-instruct", device=DEVICE)
W_E5=W_E5I=0.375; W_TF=0.25

E5I_INST="Given a Spanish news article, retrieve the headline that most accurately and faithfully summarizes its content"

def enc(m,texts,prefix=""):
    return m.encode([f"{prefix}{t}" for t in texts],
                    normalize_embeddings=True,convert_to_numpy=True)

def score_ensemble(body,titles,w_ft):
    q  =f"query: {body[:MAX_CHARS]}"
    ft_s=minmax((enc(model,[q])[0:1]@enc(model,[f"passage: {t}" for t in titles]).T)[0])
    e5_s=minmax((enc(e5,[q])[0:1]@enc(e5,[f"passage: {t}" for t in titles]).T)[0])
    qi  =f"Instruct: {E5I_INST}\nQuery: {body[:MAX_CHARS]}"
    ei_s=minmax((enc(e5i,[qi])[0:1]@enc(e5i,titles).T)[0])
    tf_s=minmax(tfidf_sc(body,titles))
    w_r=(1-w_ft)/3
    return w_ft*ft_s + w_r*e5_s + w_r*ei_s + w_r*tf_s

# ── weight sweep on dev ────────────────────────────────────────────────────
print("\nWeight sweep w_ft in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]...")
df_e=dev_df.dropna(subset=["y_true"])
sweep_results=[]
for w_ft in [0.0,0.1,0.2,0.3,0.4,0.5]:
    scores,hits=[],0
    for _,row in df_e.iterrows():
        titles=get_titles(row); body=str(row.get("article_body","") or "")
        sc=score_ensemble(body,titles,w_ft)
        pred=[f"t{i+1}" for i in np.argsort(-sc)]
        y=parse_rank(row["y_true"])
        s=pa_ndcg(pred,y); scores.append(s)
        if pred and y and pred[0]==y[0]: hits+=1
    mn=float(np.mean(scores))
    sweep_results.append({"w_ft":w_ft,"pa_ndcg":round(mn,4),
                           "top1":round(hits/len(df_e),4)})
    print(f"  w_ft={w_ft:.2f}  PA-nDCG={mn:.4f}  top1={hits/len(df_e):.1%}")

best=max(sweep_results,key=lambda x:x["pa_ndcg"])
print(f"\nBest: w_ft={best['w_ft']}  PA-nDCG={best['pa_ndcg']:.4f}  top1={best['top1']:.1%}")

# ── save results ───────────────────────────────────────────────────────────
results={"sweep":sweep_results,"best":best}
with open(EVAL_FILE,"w") as f: json.dump(results,f,indent=2)
print(f"Saved: {EVAL_FILE}")
