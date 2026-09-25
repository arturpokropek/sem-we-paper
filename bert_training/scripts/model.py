# Paper guide: Appendix H.2
# Purpose: Define a shared transformer encoder with residual topic, stance and intent heads.
# Inputs / outputs: Imported module; downloads/loads the encoder only when a model is constructed.

"""
model.py
========
Hierarchical tweet classifier for Polish social-media annotation.

Architecture
------------

                        [Encoder]
                            │
                    CLS / pooler_output   (B, hidden)
                            │
          ┌─────────────────┼─────────────────────────────┐
          │                 │                             │
   TopicHead × 7     StanceHead × 6               IntencjaHead
  (binary BCE,       (5-class multi-label BCE,    (6-class CE,
   one per topic)     one per non-INNE topic,      masked by INNE GT)
                      masked by topic GT)

Every head shares the same residual projection block; output dimensions differ:

  TopicHead    → scalar logit            (B,)
  StanceHead   → n_stances logits        (B, n_stances)
  IntencjaHead → n_intencja logits       (B, N_INTENCJA)

Loss (computed in train.py)
---------------------------
  L = L_topic
      + λ_stance   × mean(L_stance_t   | topic_t_GT == 1)
      + λ_intencja × L_intencja        | INNE_GT == 1
"""

import torch
import torch.nn as nn
from transformers import AutoModel

# ── label schema (must match prepare_dataset.py) ──────────────────────────────
TOPICS = ["IMIGRACJA", "KLIMAT", "ZDROWIE", "SPRAWCZOSC", "NAUKOWCY", "SZCZEPIONKI", "INNE"]
STANCE_TOPICS = ["IMIGRACJA", "KLIMAT", "ZDROWIE", "SPRAWCZOSC", "NAUKOWCY", "SZCZEPIONKI"]

STANCE_CLASSES: dict[str, list[str]] = {
    "IMIGRACJA":   ["nie_dotyczy", "przeciwny", "popiera", "inni_popieraja", "inni_sprzeciwiaja"],
    "KLIMAT":      ["nie_dotyczy", "neguje", "uznaje", "inni_neguja", "inni_uznaja"],
    "ZDROWIE":     ["nie_dotyczy", "wlasny_dobry", "wlasny_zly", "innych_dobry", "innych_zly"],
    "SPRAWCZOSC":  ["nie_dotyczy", "ma_wplyw", "brak_wplywu", "inni_maja_wplyw", "inni_brak_wplywu"],
    "NAUKOWCY":    ["nie_dotyczy", "ufa", "nie_ufa", "inni_ufaja", "inni_nie_ufaja"],
    "SZCZEPIONKI": ["nie_dotyczy", "ufa", "nie_ufa", "inni_ufaja", "inni_nie_ufaja"],
}

N_INTENCJA = 6   # classes 0-5 for INNE sub-type


# ── head blocks ───────────────────────────────────────────────────────────────

class _ResidualProj(nn.Module):
    """
    Shared projection: Linear -> add input (skip) -> LayerNorm -> Dropout -> ReLU.
    Each task head applies its output layer after this block.
    """

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.proj    = nn.Linear(hidden_dim, hidden_dim)
        self.norm    = nn.LayerNorm(hidden_dim)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.dropout(self.norm(self.proj(x) + x)))


class TopicHead(nn.Module):
    """Binary topic classifier. Returns scalar logit (B,)."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.proj = _ResidualProj(hidden_dim, dropout)
        self.out  = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.proj(x)).squeeze(-1)   # (B,)


class StanceHead(nn.Module):
    """
    Multi-label stance head for one topic.
    Returns logits (B, n_stances); loss masked to topic-positive rows.
    """

    def __init__(self, hidden_dim: int, n_stances: int, dropout: float):
        super().__init__()
        self.proj = _ResidualProj(hidden_dim, dropout)
        self.out  = nn.Linear(hidden_dim, n_stances)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.proj(x))   # (B, n_stances)


class IntencjaHead(nn.Module):
    """
    Multi-class Intencja classifier (classes 0-5) for INNE tweets.
    Returns logits (B, N_INTENCJA); loss masked to INNE-positive rows.
    """

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.proj = _ResidualProj(hidden_dim, dropout)
        self.out  = nn.Linear(hidden_dim, N_INTENCJA)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.proj(x))   # (B, N_INTENCJA)


# ── main model ────────────────────────────────────────────────────────────────

# A shared encoder supplies text features to separate tasks. Downstream SEM
# uses only the own-stance outputs for climate, immigration and vaccines.
class TweetModel(nn.Module):
    """
    Parameters
    ----------
    model_name : HuggingFace model ID or local path (Polish encoder recommended).
    dropout    : Dropout rate inside every head.
    """

    def __init__(self, model_name: str, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_dim   = self.encoder.config.hidden_size

        self.topic_heads = nn.ModuleDict(
            {t: TopicHead(hidden_dim, dropout) for t in TOPICS}
        )
        self.stance_heads = nn.ModuleDict(
            {t: StanceHead(hidden_dim, len(STANCE_CLASSES[t]), dropout)
             for t in STANCE_TOPICS}
        )
        self.intencja_head = IntencjaHead(hidden_dim, dropout)

    def _get_cls(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output            # (B, hidden)
        return out.last_hidden_state[:, 0, :]   # (B, hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[dict, dict, torch.Tensor]:
        """
        Returns
        -------
        topic_logits   : dict {topic: (B,)}
        stance_logits  : dict {topic: (B, n_stances)}
        intencja_logits: (B, N_INTENCJA)
        """
        cls = self._get_cls(input_ids, attention_mask)

        topic_logits  = {t: self.topic_heads[t](cls)  for t in TOPICS}
        stance_logits = {t: self.stance_heads[t](cls) for t in STANCE_TOPICS}
        intencja_logits = self.intencja_head(cls)

        return topic_logits, stance_logits, intencja_logits
