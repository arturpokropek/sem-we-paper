#!/usr/bin/env python3
# Paper guide: Study 4; Table 10 (script filename: agreement_table13.py)
# Purpose: Match model predictions to human topic flags and directional stances using tweet-text hashes.
# Inputs / outputs: --source bert or llm; restricted annotation pool/gold plus saved raw predictions -> agreement CSV.

"""
agreement_table13.py
=====================
Table 10 — tweet-matched human/model agreement for Study 4.
Matches individual tweets before comparing topic presence and stance.
Author-level labels alone cannot reconstruct these tweet-level comparisons.

For each structural construct (PE/AM/TV) and each model source that has a raw
per-tweet score file (tw_hash, construct, presence signal, stance):
  1. Topic-presence agreement: Cohen's kappa (+ F1) of model-present vs the
     human majority-vote topic flag (recomputed from the raw annotator CSVs,
     same rule as prepare_dataset.py: mean(topic_i) >= 0.5, excl. ann 12 & 18).
  2. On the both-present subset with a directional human own-stance
     (gold_stance_long.csv): stance exact agreement, quadratic-weighted kappa
     (QWK), and Pearson r (reported as the linear proxy; ordinal levels differ
     between sources -- LLM has 3 levels {-1,0,1}, human/BERT are typically
     {-1,1} -- so polychoric r is computed in R only when >=3 distinct levels
     exist on both sides, else falls back to Pearson).

Usage:
  python agreement_table13.py --source bert
  python agreement_table13.py --source llm
"""
import argparse
import glob
import hashlib
import os
import csv

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ANNOTATED_DIR = os.environ.get("SEMWE_ANNOTATED_DIR", "")   # raw annotator CSVs, NOT bundled (~30MB) -- see README
EXCLUDE_ANNOTATORS = {"12", "18"}

TOPIC_COL_MAP = {"KLIMAT": "KLIMAT", "IMIGRACJA": "IMIGRACJA", "SZCZEPIONKI": "SZCZEPIONKI"}
TOPIC2CODE = {"KLIMAT": "PE", "IMIGRACJA": "AM", "SZCZEPIONKI": "TV"}

RAW_PATHS = {
    "bert": os.path.join(HERE, "twitter_bert_scores_raw.csv"),
    "llm":  os.path.join(HERE, "twitter_llm_scores_raw.csv"),
}


def tw_hash(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def human_topic_flags():
    """{tw_hash: {topic: 0/1}} via majority vote across non-excluded annotators."""
    if not os.path.isdir(ANNOTATED_DIR):
        raise FileNotFoundError(
            f"ANNOTATED_DIR ({ANNOTATED_DIR}) not found -- this is the raw annotator CSV pool, "
            "not bundled in this package (see README). Set ANNOTATED_DIR at the top of this file "
            "to your own copy, or use the already-computed table13_agreement_{bert,llm}.csv "
            "sub-products instead of re-running this script.")
    from collections import defaultdict
    votes = defaultdict(lambda: defaultdict(list))
    for ann_dir in sorted(glob.glob(os.path.join(ANNOTATED_DIR, "annotator_*"))):
        ann_id = os.path.basename(ann_dir).split("_")[1]
        if ann_id in EXCLUDE_ANNOTATORS:
            continue
        for csv_path in glob.glob(os.path.join(ann_dir, "*.csv")):
            with open(csv_path, encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    text = row["tweets"].strip()
                    if not text:
                        continue
                    h = tw_hash(text)
                    for topic, col in TOPIC_COL_MAP.items():
                        val = row.get(col, "0").strip()
                        try:
                            v = int(float(val)) if val else 0
                        except ValueError:
                            v = 0
                        votes[h][topic].append(v)
    flags = {}
    for h, td in votes.items():
        flags[h] = {topic: int(np.mean(vals) >= 0.5) for topic, vals in td.items()}
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["bert", "llm"], required=True)
    args = ap.parse_args()

    raw_path = RAW_PATHS[args.source]
    if not os.path.exists(raw_path):
        print(f"No raw score file at {raw_path} -- nothing to score yet.")
        return

    print("Recomputing human topic-presence flags from annotated pool (excl. 12 & 18)...")
    hflags = human_topic_flags()
    print(f"  {len(hflags):,} unique annotated tweets")

    gold = pd.read_csv(os.path.join(HERE, "gold_stance_long.csv"))
    gold["tw_hash"] = gold["tw"].astype(str).map(tw_hash)
    gold_stance = {(r.tw_hash, r.con): int(r.stance) for r in gold.itertuples()}

    raw = pd.read_csv(raw_path)
    if args.source == "bert":
        raw["present"] = raw["topic_prob"] >= 0.5
        raw["stance_val"] = pd.to_numeric(raw["stance"], errors="coerce")
    else:  # llm raw schema: tw_hash,user_id,construct,score,raw
        sc = pd.to_numeric(raw["score"], errors="coerce")
        raw["present"] = sc.notna()   # empty score cell -> NaN on read, not "" -- notna() is correct here
        raw["stance_val"] = np.sign(sc - 3)   # 1,2->-1; 3->0; 4,5->+1; NaN stays NaN

    rows_out = []
    for topic, code in TOPIC2CODE.items():
        sub = raw[raw["construct"] == code].copy()
        # restrict to tweets we also have a human topic flag for (annotated pool)
        sub["h_topic"] = sub["tw_hash"].map(lambda h: hflags.get(h, {}).get(topic))
        sub = sub.dropna(subset=["h_topic"])
        n_presence = len(sub)
        if n_presence == 0:
            continue
        m_present = sub["present"].astype(int).values
        h_present = sub["h_topic"].astype(int).values
        kappa = cohen_kappa_score(h_present, m_present) if len(set(h_present)) > 1 and len(set(m_present)) > 1 else np.nan
        f1 = f1_score(h_present, m_present, zero_division=0)

        # both-present subset with a directional human own-stance
        bp = sub[(sub["present"]) & (sub["h_topic"] == 1)].copy()
        bp["h_stance"] = bp["tw_hash"].map(lambda h: gold_stance.get((h, code)))
        bp = bp.dropna(subset=["h_stance", "stance_val"])
        n_bp = len(bp)
        if n_bp > 2:
            exact = float((bp["h_stance"] == bp["stance_val"]).mean())
            hs = bp["h_stance"].astype(int).values
            ms = bp["stance_val"].astype(int).values
            qwk = cohen_kappa_score(hs, ms, weights="quadratic") if len(set(hs)) > 1 or len(set(ms)) > 1 else np.nan
            pearson = float(np.corrcoef(hs, ms)[0, 1]) if np.std(hs) > 0 and np.std(ms) > 0 else np.nan
        else:
            exact = qwk = pearson = np.nan

        rows_out.append({
            "construct": code, "topic": topic,
            "n_presence_pairs": n_presence, "presence_kappa": round(kappa, 3) if pd.notna(kappa) else None,
            "presence_f1": round(f1, 3),
            "n_both_present_stance": n_bp,
            "stance_exact_agree": round(exact, 3) if pd.notna(exact) else None,
            "stance_qwk": round(qwk, 3) if pd.notna(qwk) else None,
            "stance_pearson_r": round(pearson, 3) if pd.notna(pearson) else None,
        })

    out = pd.DataFrame(rows_out)
    out_path = os.path.join(HERE, f"table13_agreement_{args.source}.csv")
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"\nWritten -> {out_path}")


if __name__ == "__main__":
    main()
