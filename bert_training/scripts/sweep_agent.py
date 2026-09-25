# Paper guide: Appendix H.3
# Purpose: Train one W&B-provided configuration using the shared dataset/model/training modules.
# Inputs / outputs: Invoked by the sweep service; saves trial checkpoints under models/sweeps/.

"""
sweep_agent.py
==============
Entry point called by the WandB sweep agent for each trial.

Usage (after creating sweep with wandb sweep):
  wandb agent <entity>/tweet_annotation/<sweep_id>

Or via run_sweep.py:
  python scripts/run_sweep.py --entity <entity> --sweep_id <id>
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import wandb
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from scripts.dataset import TweetDataset, compute_pos_weights
from scripts.model   import TweetModel
from scripts.train   import training_loop

DATA_DIR   = ROOT / "data" / "for_training"
MODELS_DIR = ROOT / "models" / "sweeps"


def main():
    wandb.init()
    cfg    = wandb.config
    run_id = wandb.run.id

    wandb.define_metric("mean_topic_f1", summary="max")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True
    print(f"[sweep] device={device}  run={run_id}")
    print(f"[sweep] model={cfg.model_name}  lr={cfg.lr:.2e}  "
          f"dropout={cfg.dropout:.2f}  λ_stance={cfg.lambda_stance:.2f}  "
          f"λ_intencja={cfg.lambda_intencja:.2f}")

    # ── data ──────────────────────────────────────────────────────────────────
    train_df = pd.read_csv(DATA_DIR / "train.csv").reset_index(drop=True)
    val_df   = pd.read_csv(DATA_DIR / "val.csv").reset_index(drop=True)

    pos_weights = compute_pos_weights(train_df, device)

    # ── tokeniser ─────────────────────────────────────────────────────────────
    max_len   = int(getattr(cfg, "max_len", 128))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    train_ds = TweetDataset(train_df, tokenizer, max_len)
    val_ds   = TweetDataset(val_df,   tokenizer, max_len)

    batch_size = int(getattr(cfg, "batch_size", 256))
    pin        = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2,
        num_workers=0, pin_memory=pin,
    )

    # ── model ─────────────────────────────────────────────────────────────────
    model = TweetModel(cfg.model_name, dropout=cfg.dropout).to(device)

    # Gradient checkpointing for large models: trades activation memory for
    # recomputation so large encoders fit within RTX 5080 VRAM at batch 256.
    is_large = any(tag in cfg.model_name for tag in ("large", "xlm", "xlarge"))
    if is_large:
        model.encoder.gradient_checkpointing_enable()

    # ── optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        eps=1e-8,
    )

    epochs       = int(getattr(cfg, "epochs",  60))
    patience     = int(getattr(cfg, "patience", 10))
    total_steps  = len(train_loader) * epochs
    warmup_steps = int(total_steps * float(getattr(cfg, "warmup_ratio", 0.06)))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── train ─────────────────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_DIR / f"{run_id}.pt"

    best_f1 = training_loop(
        model, optimizer, scheduler,
        train_loader, val_loader,
        pos_weights, device,
        save_path=str(save_path),
        epochs=epochs,
        patience=patience,
        lambda_stance=float(cfg.lambda_stance),
        lambda_intencja=float(cfg.lambda_intencja),
        use_wandb=True,
        use_amp=(device.type == "cuda"),
    )

    wandb.run.summary["mean_topic_f1"] = best_f1


if __name__ == "__main__":
    main()
