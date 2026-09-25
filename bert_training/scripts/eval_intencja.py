# Paper guide: Appendix H; auxiliary intent diagnostic
# Purpose: Load a checkpoint and print test-set intent metrics and confusion matrix.
# Inputs / outputs: Needs SEMWE_BERT_MODEL and SEMWE_BERT_CHECKPOINT plus prepared test.csv.

"""Quick intencja confusion matrix on the test set."""
from __future__ import annotations
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, confusion_matrix

from scripts.dataset import TweetDataset
from scripts.model   import TweetModel, TOPICS

MODEL_PATH = os.environ["SEMWE_BERT_MODEL"]
CKPT_PATH = Path(os.environ["SEMWE_BERT_CHECKPOINT"])
DATA_PATH  = ROOT / "data" / "for_training" / "test.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
test_df   = pd.read_csv(DATA_PATH).reset_index(drop=True)
test_ds   = TweetDataset(test_df, tokenizer, 128)
loader    = DataLoader(test_ds, batch_size=512, num_workers=0, pin_memory=True)

model = TweetModel(MODEL_PATH, dropout=0.40).to(device)
model.load_state_dict(
    torch.load(CKPT_PATH, map_location=device, weights_only=True), strict=True
)
model.eval()

inne_idx   = TOPICS.index("INNE")
all_preds  = []
all_labels = []

with torch.no_grad():
    for batch, labels in loader:
        ids  = batch["input_ids"].to(device)
        msk  = batch["attention_mask"].to(device)
        _, _, i_logits = model(ids, msk)
        topic_lbl = labels["topic_labels"]
        inne_mask  = (topic_lbl[:, inne_idx] == 1)
        int_lbl    = labels["intencja_label"]
        valid      = inne_mask & (int_lbl >= 0)
        if valid.sum() > 0:
            preds = i_logits[valid.to(device)].argmax(dim=-1).cpu().numpy()
            true  = int_lbl[valid].numpy()
            all_preds.append(preds)
            all_labels.append(true)

y_pred   = np.concatenate(all_preds)
y_true   = np.concatenate(all_labels)
classes  = sorted(set(y_true))
f1s      = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
counts   = [(y_true == c).sum() for c in classes]

print("\n=== INTENCJA PER-CLASS F1 (test set) ===")
for c, f, n in zip(classes, f1s, counts):
    print(f"  class_{c}  n={n:4d}  F1={f:.4f}")
print(f"\n  macro F1 = {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")

print("\n=== CONFUSION MATRIX (rows=true, cols=pred) ===")
cm  = confusion_matrix(y_true, y_pred, labels=classes)
hdr = "       " + "  ".join(f"p{c}" for c in classes)
print(hdr)
for i, c in enumerate(classes):
    print(f"  t{c}   " + "  ".join(f"{v:3d}" for v in cm[i]))
