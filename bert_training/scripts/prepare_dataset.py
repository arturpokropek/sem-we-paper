# Paper guide: Appendix H.1
# Purpose: Exclude unreliable coders, aggregate topic/stance/intent labels and split by deterministic text hash.
# Inputs / outputs: Restricted bert_training/annotated/ (or SEMWE_ANNOTATED_DIR) -> data/for_training/{train,val,test}.csv.

"""
prepare_dataset.py
==================
Loads all annotator CSVs (excluding 12 and 18), aggregates multi-annotator
labels, parses stance sub-labels, and writes train/val/test CSVs.

Aggregation rules
-----------------
- Topic labels   : majority vote (round mean across annotators)
- Stance labels  : union (OR) across annotators who flagged the topic —
                   any annotator seeing a stance is enough to label it
- Intencja       : mode; only for INNE=1 rows

Split
-----
Deterministic hash of tweet text → 80 / 10 / 10 train / val / test.

Usage
-----
  python scripts/prepare_dataset.py
  python scripts/prepare_dataset.py --train_pct 0.7 --val_pct 0.15
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parent.parent
ANNOTATED    = Path(os.environ.get("SEMWE_ANNOTATED_DIR", str(ROOT / "annotated")))
OUT_DIR      = ROOT / "data" / "for_training"
EXCLUDE_ANNS = {"12", "18"}

# ── label schema ──────────────────────────────────────────────────────────────
# ASCII-safe topic keys used in output CSV
TOPICS        = ["IMIGRACJA", "KLIMAT", "ZDROWIE", "SPRAWCZOSC", "NAUKOWCY", "SZCZEPIONKI", "INNE"]
STANCE_TOPICS = ["IMIGRACJA", "KLIMAT", "ZDROWIE", "SPRAWCZOSC", "NAUKOWCY", "SZCZEPIONKI"]

# Maps raw CSV column name → ASCII key used in TOPICS list
TOPIC_COL_MAP = {
    "IMIGRACJA":    "IMIGRACJA",
    "KLIMAT":       "KLIMAT",
    "ZDROWIE":      "ZDROWIE",
    "SPRAWCZOŚĆ": "SPRAWCZOSC",   # SPRAWCZOŚĆ
    "NAUKOWCY":     "NAUKOWCY",
    "SZCZEPIONKI":  "SZCZEPIONKI",
    "INNE":         "INNE",
}

# Maps ASCII topic key → raw doprecyz. column name in CSV
STANCE_COL_MAP = {
    "IMIGRACJA":   "IMIGRACJA_doprecyz.",
    "KLIMAT":      "KLIMAT_doprecyz.",
    "ZDROWIE":     "ZDROWIE_doprecyz.",
    "SPRAWCZOSC":  "SPRAWCZOŚĆ_doprecyz.",  # SPRAWCZOŚĆ_doprecyz.
    "NAUKOWCY":    "NAUKOWCY_doprecyz.",
    "SZCZEPIONKI": "SZCZEPIONKI_doprecyz.",
}

# Normalised Polish phrase fragments → ASCII class name
# Using lowercase substrings for robust partial matching
_STANCE_KEYWORDS: dict[str, list[tuple[str, str]]] = {
    "IMIGRACJA": [
        ("sprzeciwiaj",      "inni_sprzeciwiaja"),
        ("inni ludzie pop",  "inni_popieraja"),
        ("popiera imigrac",  "popiera"),
        ("jest przeciwny",   "przeciwny"),
        ("nie dotyczy",      "nie_dotyczy"),
        ("trudno powiedzie", "nie_dotyczy"),
    ],
    "KLIMAT": [
        ("inni neguj",       "inni_neguja"),
        ("inni uznaj",       "inni_uznaja"),
        ("neguje problem",   "neguje"),
        ("uznaje problem",   "uznaje"),
        ("nie dotyczy",      "nie_dotyczy"),
        ("trudno powiedzie", "nie_dotyczy"),
    ],
    "ZDROWIE": [
        ("stan innych ludzi jest dobry", "innych_dobry"),
        ("stan innych ludzi jest z",     "innych_zly"),
        ("jego stan jest dobry",         "wlasny_dobry"),
        ("jego stan jest z",             "wlasny_zly"),
        ("nie dotyczy",                  "nie_dotyczy"),
        ("trudno powiedzie",             "nie_dotyczy"),
    ],
    "SPRAWCZOSC": [
        ("inni ludzie nie maj",   "inni_brak_wplywu"),
        ("inni ludzie maj",       "inni_maja_wplyw"),
        ("nie ma mo",             "brak_wplywu"),
        ("ma mo",                 "ma_wplyw"),
        ("nie dotyczy",           "nie_dotyczy"),
        ("trudno powiedzie",      "nie_dotyczy"),
    ],
    "NAUKOWCY": [
        ("inni ludzie nie maj",   "inni_nie_ufaja"),
        ("inni ludzie maj",       "inni_ufaja"),
        ("nie ma zaufania",       "nie_ufa"),
        ("ma zaufanie",           "ufa"),
        ("nie dotyczy",           "nie_dotyczy"),
        ("trudno powiedzie",      "nie_dotyczy"),
    ],
    "SZCZEPIONKI": [
        ("inni ludzie nie maj",   "inni_nie_ufaja"),
        ("inni ludzie maj",       "inni_ufaja"),
        ("nie ma zaufania",       "nie_ufa"),
        ("ma zaufanie",           "ufa"),
        ("nie dotyczy",           "nie_dotyczy"),
        ("trudno powiedzie",      "nie_dotyczy"),
    ],
}

STANCE_CLASSES: dict[str, list[str]] = {
    "IMIGRACJA":   ["nie_dotyczy", "przeciwny", "popiera", "inni_popieraja", "inni_sprzeciwiaja"],
    "KLIMAT":      ["nie_dotyczy", "neguje", "uznaje", "inni_neguja", "inni_uznaja"],
    "ZDROWIE":     ["nie_dotyczy", "wlasny_dobry", "wlasny_zly", "innych_dobry", "innych_zly"],
    "SPRAWCZOSC":  ["nie_dotyczy", "ma_wplyw", "brak_wplywu", "inni_maja_wplyw", "inni_brak_wplywu"],
    "NAUKOWCY":    ["nie_dotyczy", "ufa", "nie_ufa", "inni_ufaja", "inni_nie_ufaja"],
    "SZCZEPIONKI": ["nie_dotyczy", "ufa", "nie_ufa", "inni_ufaja", "inni_nie_ufaja"],
}

INTENCJA_CLASSES = [0, 1, 2, 3, 4, 5]
N_INTENCJA = len(INTENCJA_CLASSES)


# ── helpers ───────────────────────────────────────────────────────────────────

def parse_stance(raw: str, topic: str) -> set[str]:
    """Parse a semicolon-separated stance string into a set of class names."""
    if not raw or not raw.strip():
        return set()
    keywords = _STANCE_KEYWORDS[topic]
    result: set[str] = set()
    for part in raw.lower().split(";"):
        part = part.strip()
        if not part:
            continue
        for kw, cls in keywords:
            if kw in part:
                result.add(cls)
                break
    return result


# Split by the full text hash before training so duplicate texts cannot
# straddle splits. Scoring must reproduce this exact hash convention.
def tweet_split(text: str, train_pct: float, val_pct: float) -> str:
    """Deterministic split based on MD5 of tweet text."""
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 100
    if h < train_pct * 100:
        return "train"
    elif h < (train_pct + val_pct) * 100:
        return "val"
    return "test"


# ── loading ───────────────────────────────────────────────────────────────────

def load_annotations() -> dict[str, list[dict]]:
    """
    Returns {tweet_text: [annotation_dict, ...]}.
    Each annotation_dict has topic binary flags, raw stance strings, intencja.
    """
    tweet_to_anns: dict[str, list[dict]] = defaultdict(list)

    ann_dirs = sorted(glob.glob(str(ANNOTATED / "annotator_*")))
    for ann_dir in ann_dirs:
        ann_id = Path(ann_dir).name.split("_")[1]
        if ann_id in EXCLUDE_ANNS:
            continue

        for csv_path in glob.glob(str(Path(ann_dir) / "*.csv")):
            with open(csv_path, encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    text = row["tweets"].strip()
                    if not text:
                        continue

                    ann: dict = {"text": text}

                    # Topic binary flags
                    for raw_col, ascii_key in TOPIC_COL_MAP.items():
                        val = row.get(raw_col, "0").strip()
                        try:
                            ann[f"topic_{ascii_key}"] = int(float(val)) if val else 0
                        except ValueError:
                            ann[f"topic_{ascii_key}"] = 0

                    # Raw stance strings (parse later during aggregation)
                    for ascii_key, raw_col in STANCE_COL_MAP.items():
                        ann[f"raw_stance_{ascii_key}"] = row.get(raw_col, "").strip()

                    # Intencja
                    intencja_raw = row.get("Intencja", "").strip()
                    try:
                        ann["intencja"] = int(float(intencja_raw)) if intencja_raw else -1
                    except ValueError:
                        ann["intencja"] = -1

                    tweet_to_anns[text].append(ann)

    return dict(tweet_to_anns)


# ── aggregation ───────────────────────────────────────────────────────────────

def aggregate(anns: list[dict]) -> dict:
    """Aggregate annotations for a single tweet via majority vote / union / mode."""
    row: dict = {"text": anns[0]["text"]}

    # Topic: majority vote
    for t in TOPICS:
        key = f"topic_{t}"
        vals = [a[key] for a in anns]
        row[key] = 1 if sum(vals) / len(vals) >= 0.5 else 0

    # Stance: union across annotators that flagged the topic
    for t in STANCE_TOPICS:
        topic_key = f"topic_{t}"
        classes = STANCE_CLASSES[t]
        union: set[str] = set()
        n_topic_pos = sum(1 for a in anns if a[topic_key] == 1)

        if n_topic_pos > 0:
            for a in anns:
                if a[topic_key] == 1:
                    union |= parse_stance(a[f"raw_stance_{t}"], t)

        for cls in classes:
            col = f"stance_{t}_{cls}"
            # Only write stance when the aggregated topic is positive
            if row[topic_key] == 1:
                row[col] = 1 if cls in union else 0
            else:
                row[col] = 0   # masked at training time by topic GT

    # Intencja: mode over INNE-positive annotations
    inne_anns = [a for a in anns if a["topic_INNE"] == 1]
    if inne_anns:
        valid = [a["intencja"] for a in inne_anns if a["intencja"] >= 0]
        if valid:
            row["intencja"] = Counter(valid).most_common(1)[0][0]
        else:
            row["intencja"] = -1
    else:
        row["intencja"] = -1

    return row


# ── output columns ────────────────────────────────────────────────────────────

def build_fieldnames() -> list[str]:
    cols = ["text"]
    cols += [f"topic_{t}" for t in TOPICS]
    for t in STANCE_TOPICS:
        cols += [f"stance_{t}_{c}" for c in STANCE_CLASSES[t]]
    cols += ["intencja"]
    return cols


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_pct", type=float, default=0.80)
    parser.add_argument("--val_pct",   type=float, default=0.10)
    args = parser.parse_args()

    print("Loading annotations...")
    tweet_to_anns = load_annotations()
    print(f"  Unique tweets: {len(tweet_to_anns):,}")

    multi = sum(1 for v in tweet_to_anns.values() if len(v) > 1)
    print(f"  Multi-annotator tweets: {multi:,}")

    print("Aggregating...")
    rows = [aggregate(anns) for anns in tweet_to_anns.values()]

    # Split
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = tweet_split(row["text"], args.train_pct, args.val_pct)
        splits[split].append(row)

    fieldnames = build_fieldnames()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, split_rows in splits.items():
        out_path = OUT_DIR / f"{split_name}.csv"
        with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows)
        print(f"  {split_name:5s}: {len(split_rows):,} rows  -> {out_path}")

    # Quick label stats for train set
    train_rows = splits["train"]
    print("\nTrain set label rates:")
    for t in TOPICS:
        rate = sum(r[f"topic_{t}"] for r in train_rows) / len(train_rows)
        print(f"  topic_{t:<12}: {rate:.3f}")


if __name__ == "__main__":
    main()
