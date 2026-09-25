# Paper guide: Appendix H.3-H.4
# Purpose: Train the final chosen configuration and evaluate its best checkpoint on the test split.
# Inputs / outputs: Run from bert_training/: python scripts/run_single.py --model /path/to/encoder --no_wandb.

"""
run_single.py
=============
Single training run for the hierarchical tweet classifier.
Configures and launches one training run from command-line arguments.

Usage
-----
  python scripts/run_single.py
  python scripts/run_single.py --model allegro/herbert-large-cased --batch_size 16
  python scripts/run_single.py --no_wandb
  python scripts/run_single.py --lambda_stance 0.8 --lambda_intencja 0.3

Recommended Polish encoders
---------------------------
  allegro/herbert-base-cased
  allegro/herbert-large-cased
  sdadas/polish-roberta-base-v2
  clarin-pl/roberta-polish-kgr10
  deepsense-ai/trelbert
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import pandas as pd
import wandb
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from scripts.dataset import TweetDataset, compute_pos_weights
from scripts.model   import TweetModel, TOPICS, STANCE_TOPICS, STANCE_CLASSES
from scripts.train   import training_loop, evaluate

DATA_DIR   = ROOT / "data" / "for_training"
MODELS_DIR = ROOT / "models" / "single_runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",           required=True)
    p.add_argument("--lr",              type=float, default=7.38e-5)
    p.add_argument("--dropout",         type=float, default=0.40)
    p.add_argument("--batch_size",      type=int,   default=256)
    p.add_argument("--epochs",          type=int,   default=40)
    p.add_argument("--patience",        type=int,   default=10)
    p.add_argument("--weight_decay",    type=float, default=0.2474)
    p.add_argument("--warmup_ratio",    type=float, default=0.071)
    p.add_argument("--max_len",         type=int,   default=128)
    p.add_argument("--lambda_stance",   type=float, default=1.707)
    p.add_argument("--lambda_intencja", type=float, default=0.701)
    p.add_argument("--project",         default="tweet_annotation")
    p.add_argument("--entity",          default=None)
    p.add_argument("--no_wandb",        action="store_true")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TF32 gives free ~8% speedup on Ampere/Blackwell with negligible precision loss
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True

    print(f"Device: {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}  VRAM: {props.total_memory/1024**3:.1f} GB  "
              f"SM{props.major}.{props.minor}")

    # ── data ──────────────────────────────────────────────────────────────────
    print("Loading data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv").reset_index(drop=True)
    val_df   = pd.read_csv(DATA_DIR / "val.csv").reset_index(drop=True)
    test_df  = pd.read_csv(DATA_DIR / "test.csv").reset_index(drop=True)
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    # Positive weights from training distribution only
    pos_weights = compute_pos_weights(train_df, device)

    # ── tokeniser ─────────────────────────────────────────────────────────────
    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    train_ds = TweetDataset(train_df, tokenizer, args.max_len)
    val_ds   = TweetDataset(val_df,   tokenizer, args.max_len)
    test_ds  = TweetDataset(test_df,  tokenizer, args.max_len)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2,
        num_workers=0, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size * 2,
        num_workers=0, pin_memory=pin,
    )

    # ── model ─────────────────────────────────────────────────────────────────
    print(f"Initialising model: {args.model}")
    model = TweetModel(args.model, dropout=args.dropout).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")
    print(f"  Topic heads  : {len(TOPICS)}")
    print(f"  Stance heads : {len(STANCE_TOPICS)}  "
          f"(5 classes each = {5 * len(STANCE_TOPICS)} stance outputs)")
    print(f"  Intencja head: 6 classes")


    # ── optimiser & scheduler ─────────────────────────────────────────────────
    optimizer    = torch.optim.AdamW(
        model.parameters(), lr=args.lr,
        weight_decay=args.weight_decay, eps=1e-8,
    )
    total_steps  = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── WandB ─────────────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.project,
            entity=args.entity,
            config=vars(args),
        )
        wandb.watch(model, log_freq=20)

    # ── train ─────────────────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_tag = args.model.replace("/", "_")
    save_path = MODELS_DIR / f"{model_tag}_best.pt"

    best_f1 = training_loop(
        model, optimizer, scheduler,
        train_loader, val_loader,
        pos_weights, device,
        save_path=str(save_path),
        epochs=args.epochs,
        patience=args.patience,
        lambda_stance=args.lambda_stance,
        lambda_intencja=args.lambda_intencja,
        use_wandb=use_wandb,
        use_amp=(device.type == "cuda"),
    )

    # ── test evaluation ───────────────────────────────────────────────────────
    print("\nLoading best checkpoint for test evaluation...")
    # load_state_dict works on the compiled wrapper — PyTorch routes it to _orig_mod
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True), strict=True)
    _, test_metrics = evaluate(
        model, test_loader, pos_weights, device,
        args.lambda_stance, args.lambda_intencja,
    )

    print(f"\n{'='*60}")
    print(f"TEST RESULTS — {args.model}")
    print(f"{'='*60}")
    print(f"  mean_topic_f1 = {test_metrics['mean_topic_f1']:.4f}")
    print()
    print("  Topics:")
    for t in TOPICS:
        k = f"topic_{t}_f1"
        print(f"    {t:<14}: {test_metrics.get(k, 0):.4f}")
    print()
    print("  Stance (macro F1 per topic):")
    for t in STANCE_TOPICS:
        k = f"stance_{t}_macro_f1"
        print(f"    {t:<14}: {test_metrics.get(k, 0):.4f}")
    if "intencja_f1" in test_metrics:
        print(f"\n  Intencja F1 : {test_metrics['intencja_f1']:.4f}")
    print(f"{'='*60}")

    if use_wandb:
        wandb.log({"test_" + k: v for k, v in test_metrics.items()})
        wandb.finish()


if __name__ == "__main__":
    main()
