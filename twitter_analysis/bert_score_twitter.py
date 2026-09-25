#!/usr/bin/env python3
# Paper guide: Study 4; Table 9; Appendix H.5
# Purpose: Exclude annotated training tweets, score eligible corpus tweets for benchmark authors, aggregate own stance.
# Inputs / outputs: Requires encoder, checkpoint, restricted annotations and corpus cache; writes raw and structural predictions.

"""
bert_score_twitter.py
======================
BERT (supervised stance baseline) for Example 3.

Reuses the ALREADY-TRAINED multi-task Polish RoBERTa checkpoint (topic +
own/third-party stance heads, trained on the same 18-annotator gold pool this
project's human benchmark comes from -- training code+methodology in
bert_training/, App H of the writeup). No retraining. The checkpoint itself and
the base encoder weights are NOT bundled in this package (too large) -- set
MODEL_PATH / CKPT_PATH below to your own copies (see README).

Leakage handling (manuscript App. H.5)
-------------------------------
The checkpoint was trained on an 80/10/10 split of the 100k annotated tweets,
split deterministically by MD5(text) % 100 < 80 = train (prepare_dataset.py).
Only tweets NOT in that training fraction are safe to score:
  - tweets outside the 100k annotated pool entirely (never touched in training) -> always safe
  - tweets inside the annotated pool but in its val/test slice (hash >= 80)    -> safe
  - tweets inside the annotated pool's train slice (hash < 80)                -> EXCLUDED

Per the same-author-population requirement (manuscript App. H.5), scoring
is run over ALL of each gold-benchmark author's tweets in the full 354k corpus
(corpus_cache.csv), not just their 15,901 gold-annotated tweets -- this stays
leakage-free (corpus tweets outside the annotated pool were never seen in
training) and gives a much richer per-author signal than the annotated subset
alone.

Own-stance mapping (mirrors R_01_gold_standard.R's own_stance(), which is what
gold_stance_long.csv encodes): third-party ("inni_...") classes are ignored;
only the topic's own-negative / own-positive classes are used.
  KLIMAT -> PE:  neguje (own-)   / uznaje (own+)
  IMIGRACJA -> AM: przeciwny (own-) / popiera (own+)
  SZCZEPIONKI -> TV: nie_ufa (own-) / ufa (own+)

Outputs
-------
  twitter_analysis/twitter_bert_scores_raw.csv   full per-tweet detail (audit trail)
  twitter_analysis/twitter_bert.csv               user_id,construct,stance,source=bert
  study5_twitter/data/twitter_bert.csv            (copy)
"""
import os
import sys
import glob
import hashlib
import csv

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)   # replication_package_new root

# BERT training CODE is bundled at bert_training/scripts/ (this package). Only the base
# encoder weights and the trained checkpoint are NOT bundled (too large) -- see README.
BERT_TRAINING = os.path.join(ROOT, "bert_training")
sys.path.insert(0, BERT_TRAINING)
from scripts.model import TweetModel, TOPICS, STANCE_TOPICS, STANCE_CLASSES  # noqa: E402

MODEL_PATH = os.environ.get("SEMWE_BERT_MODEL", "")                              # base encoder weights, NOT bundled -- see README
CKPT_PATH  = os.environ.get("SEMWE_BERT_CHECKPOINT", "")       # trained checkpoint, NOT bundled -- see README
MAX_LEN    = 128
BATCH_SIZE = 256
TOPIC_THRESH  = 0.5
STANCE_THRESH = 0.5
EXCLUDE_ANNOTATORS = {"12", "18"}   # matches prepare_dataset.py

CORPUS_CACHE  = os.path.join(HERE, "corpus_cache.csv")    # NOT bundled (~76MB) -- see README
GOLD_HUMAN    = os.path.join(HERE, "twitter_human.csv")
ANNOTATED_DIR = os.environ.get("SEMWE_ANNOTATED_DIR", "")           # raw annotator CSVs, NOT bundled (~30MB) -- see README

RAW_OUT   = os.path.join(HERE, "twitter_bert_scores_raw.csv")
FINAL_OUT = os.path.join(HERE, "twitter_bert.csv")
PKG_OUT   = os.path.join(ROOT, "study5_twitter", "data", "twitter_bert.csv")

# construct -> (bert topic key, own-negative class, own-positive class, structural code)
CON_MAP = {
    "KLIMAT":      ("KLIMAT",      "neguje",    "uznaje", "PE"),
    "IMIGRACJA":   ("IMIGRACJA",   "przeciwny", "popiera", "AM"),
    "SZCZEPIONKI": ("SZCZEPIONKI", "nie_ufa",   "ufa",     "TV"),
}


def tweet_split_train(text, train_pct=0.80):
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 100
    return h < train_pct * 100


def build_train_hash_exclusion_set():
    """Unique tweet texts from the 100k annotated pool (excl. 12 & 18) that fell in the
    BERT model's TRAIN split -> must be excluded from scoring (leakage)."""
    texts = set()
    for ann_dir in sorted(glob.glob(os.path.join(ANNOTATED_DIR, "annotator_*"))):
        ann_id = os.path.basename(ann_dir).split("_")[1]
        if ann_id in EXCLUDE_ANNOTATORS:
            continue
        for csv_path in glob.glob(os.path.join(ann_dir, "*.csv")):
            with open(csv_path, encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    t = row["tweets"].strip()
                    if t:
                        texts.add(t)
    train_texts = {t for t in texts if tweet_split_train(t)}
    print(f"  annotated pool: {len(texts):,} unique tweets; "
          f"{len(train_texts):,} in BERT's train split (excluded from scoring)")
    return train_texts


class InferDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=MAX_LEN):
        enc = tokenizer(texts, padding="max_length", max_length=max_len,
                         truncation=True, return_tensors="pt")
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx]}


def _require(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} not found at {path!r} -- not bundled in this package (too large; see README). "
            "Set the corresponding SEMWE_* environment variable to your own copy, "
            "or use the already-computed twitter_bert.csv / twitter_bert_scores_raw.csv sub-products "
            "instead of re-running this script.")


def main():
    _require(CORPUS_CACHE, "CORPUS_CACHE")
    _require(ANNOTATED_DIR, "ANNOTATED_DIR")
    _require(MODEL_PATH, "MODEL_PATH (base encoder weights)")
    _require(CKPT_PATH, "CKPT_PATH (trained BERT checkpoint)")

    print("Loading gold authors + corpus...")
    human = pd.read_csv(GOLD_HUMAN)
    gold_authors = set(human["user_id"].astype(str))
    gold_tweets = set(pd.read_csv(os.path.join(HERE, "gold_stance_long.csv"))["tw"].astype(str))
    print(f"  gold authors: {len(gold_authors):,}")

    corpus = pd.read_csv(CORPUS_CACHE)
    corpus["author_id"] = corpus["author_id"].astype(str)
    corpus["text"] = corpus["text"].astype(str)
    sub = corpus[corpus["author_id"].isin(gold_authors)].drop_duplicates("text").reset_index(drop=True)
    print(f"  corpus tweets for gold authors: {len(sub):,}")

    print("Building leakage-exclusion set from the annotated pool...")
    train_texts = build_train_hash_exclusion_set()
    safe_mask = ~sub["text"].isin(train_texts)
    n_excluded = (~safe_mask).sum()
    safe = sub[safe_mask].reset_index(drop=True)
    n_gold_excluded = sum(1 for t in gold_tweets if t in train_texts)
    print(f"  excluded (in BERT train split): {n_excluded:,} "
          f"({n_gold_excluded:,} of {len(gold_tweets):,} gold tweets)")
    print(f"  safe-to-score tweets: {len(safe):,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = TweetModel(MODEL_PATH, dropout=0.40).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True), strict=True)
    model.eval()

    ds = InferDataset(safe["text"].tolist(), tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0, pin_memory=(device.type == "cuda"))

    topic_probs = {t: [] for t in CON_MAP}
    stance_probs = {t: [] for t in CON_MAP}   # (n, n_stances) sigmoid probs

    print(f"Scoring {len(safe):,} tweets in batches of {BATCH_SIZE}...")
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            topic_logits, stance_logits, _ = model(input_ids, attn)
            for t in CON_MAP:
                topic_probs[t].append(torch.sigmoid(topic_logits[t]).cpu().numpy())
                stance_probs[t].append(torch.sigmoid(stance_logits[t]).cpu().numpy())
            if bi % 20 == 0:
                print(f"  batch {bi}/{len(loader)}", flush=True)

    for t in CON_MAP:
        topic_probs[t] = np.concatenate(topic_probs[t])
        stance_probs[t] = np.concatenate(stance_probs[t])

    print("Mapping to signed own-stance...")
    rows = []
    for t, (topic_key, neg_cls, pos_cls, code) in CON_MAP.items():
        classes = STANCE_CLASSES[topic_key]
        neg_idx = classes.index(neg_cls)
        pos_idx = classes.index(pos_cls)
        tp = topic_probs[t]
        sp = stance_probs[t]
        neg_p = sp[:, neg_idx]
        pos_p = sp[:, pos_idx]
        for i in range(len(safe)):
            topic_present = tp[i] >= TOPIC_THRESH
            stance = ""
            if topic_present:
                pos_fire = pos_p[i] >= STANCE_THRESH
                neg_fire = neg_p[i] >= STANCE_THRESH
                if pos_fire and not neg_fire:
                    stance = 1
                elif neg_fire and not pos_fire:
                    stance = -1
                elif pos_fire and neg_fire:
                    stance = 1 if pos_p[i] > neg_p[i] else -1
            rows.append({
                "tw_hash": hashlib.md5(safe["text"].iloc[i].encode("utf-8")).hexdigest()[:16],
                "user_id": safe["author_id"].iloc[i],
                "construct": code,
                "topic_prob": round(float(tp[i]), 4),
                "neg_prob": round(float(neg_p[i]), 4),
                "pos_prob": round(float(pos_p[i]), 4),
                "stance": stance,
                "in_gold": safe["text"].iloc[i] in gold_tweets,
            })

    raw = pd.DataFrame(rows)
    raw.to_csv(RAW_OUT, index=False)
    print(f"Raw scores written: {len(raw):,} rows -> {RAW_OUT}")

    directional = raw[raw["stance"] != ""][["user_id", "construct", "stance"]].copy()
    directional["source"] = "bert"
    for path in (FINAL_OUT, PKG_OUT):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        directional.to_csv(path, index=False)
    print(f"twitter_bert.csv written: {len(directional):,} directional rows "
          f"({len(raw) - len(directional):,} dropped: topic absent or ambiguous stance) "
          f"-> {FINAL_OUT} (+ {PKG_OUT})")
    n_agree_eligible = raw["in_gold"].sum()
    print(f"Tweets usable for Table-13 human<->BERT agreement (safe AND in gold): "
          f"{n_agree_eligible:,} / {len(gold_tweets):,} gold tweets")


if __name__ == "__main__":
    main()
