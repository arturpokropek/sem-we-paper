# Paper guide: Appendix H.1-H.2
# Purpose: Tokenize one tweet and package topic, stance and intent tensors; compute positive-class weights.
# Inputs / outputs: Imported by training/evaluation scripts; not a command-line entry point.

"""
dataset.py
==========
PyTorch Dataset for the hierarchical tweet annotation task.

All texts are tokenised up-front.
Labels are returned as a nested dict so DataLoader can auto-collate them.

Label dict returned by __getitem__
-----------------------------------
{
  "topic_labels"          : FloatTensor (n_topics,)       — 0/1 binary
  "stance_{TOPIC}_labels" : FloatTensor (n_stances,)      — 0/1 binary; one per STANCE_TOPIC
  "intencja_label"        : LongTensor scalar              — 0-5 or -1 (masked)
}
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from scripts.model import TOPICS, STANCE_TOPICS, STANCE_CLASSES, N_INTENCJA


class TweetDataset(Dataset):
    """
    Parameters
    ----------
    df        : DataFrame produced by prepare_dataset.py.
    tokenizer : HuggingFace tokenizer.
    max_len   : Token sequence length cap.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_len: int = 256,
    ):
        df = df.reset_index(drop=True)

        # ── topic labels (B, n_topics) ──────────────────────────────────────
        topic_cols  = [f"topic_{t}" for t in TOPICS]
        self.topic_labels = torch.tensor(
            df[topic_cols].values.astype(np.float32),
            dtype=torch.float32,
        )   # (N, 7)

        # ── stance labels (B, n_stances) per topic ───────────────────────────
        self.stance_labels: dict[str, torch.Tensor] = {}
        for t in STANCE_TOPICS:
            cols = [f"stance_{t}_{c}" for c in STANCE_CLASSES[t]]
            self.stance_labels[t] = torch.tensor(
                df[cols].values.astype(np.float32),
                dtype=torch.float32,
            )   # (N, n_stances)

        # ── intencja label ────────────────────────────────────────────────────
        self.intencja_labels = torch.tensor(
            df["intencja"].values.astype(np.int64),
            dtype=torch.long,
        )   # (N,)  — -1 means masked

        # ── tokenise upfront ─────────────────────────────────────────────────
        enc = tokenizer(
            df["text"].tolist(),
            padding="max_length",
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        )
        self.input_ids      = enc["input_ids"]       # (N, max_len)
        self.attention_mask = enc["attention_mask"]  # (N, max_len)

    def __len__(self) -> int:
        return len(self.topic_labels)

    def __getitem__(self, idx: int) -> tuple[dict, dict]:
        encoding = {
            "input_ids":      self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        labels: dict = {
            "topic_labels":   self.topic_labels[idx],
            "intencja_label": self.intencja_labels[idx],
        }
        for t in STANCE_TOPICS:
            labels[f"stance_{t}_labels"] = self.stance_labels[t][idx]

        return encoding, labels


# ── positive-weight computation ───────────────────────────────────────────────

# Class weights reflect the training distribution only. Using validation or
# test labels here would leak held-out information into the training loss.
def compute_pos_weights(
    train_df: pd.DataFrame,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Compute BCEWithLogitsLoss pos_weight = (n_neg / n_pos) for each binary label.
    Returns a dict of {label_key: scalar tensor}.
    Caps at 20 to prevent degenerate weights for very rare classes.
    """
    weights: dict[str, torch.Tensor] = {}
    n = len(train_df)

    for t in TOPICS:
        col = f"topic_{t}"
        n_pos = max(train_df[col].sum(), 1)
        w = min((n - n_pos) / n_pos, 20.0)
        weights[f"topic_{t}"] = torch.tensor(w, dtype=torch.float32, device=device)

    for t in STANCE_TOPICS:
        topic_pos = train_df[train_df[f"topic_{t}"] == 1]
        n_t = max(len(topic_pos), 1)
        for cls in STANCE_CLASSES[t]:
            col = f"stance_{t}_{cls}"
            n_pos = max(topic_pos[col].sum(), 1) if col in topic_pos.columns else 1
            w = min((n_t - n_pos) / n_pos, 20.0)
            weights[f"stance_{t}_{cls}"] = torch.tensor(w, dtype=torch.float32, device=device)

    return weights
