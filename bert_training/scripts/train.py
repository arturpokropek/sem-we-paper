# Paper guide: Appendix H.2-H.4
# Purpose: Combine masked losses, train epochs, evaluate metrics and save the best validation checkpoint.
# Inputs / outputs: Imported training engine; callers supply data loaders, optimizer, scheduler and save path.

"""
train.py
========
Training loop for the hierarchical tweet classifier.

Training uses AMP, gradient clipping, per-task metrics,
early stopping on primary metric (macro-F1 over topic labels).

Loss
----
  L = L_topic
      + lambda_stance   × (1/|ST|) Σ_t L_stance_t   [masked to topic_t GT==1]
      + lambda_intencja × L_intencja                  [masked to INNE GT==1, intencja!=-1]

  L_topic, L_stance : BCEWithLogitsLoss with pos_weight
  L_intencja        : CrossEntropyLoss
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from pathlib import Path
from sklearn.metrics import f1_score
from tqdm import tqdm

from scripts.model import TOPICS, STANCE_TOPICS, STANCE_CLASSES, N_INTENCJA


# ── loss ──────────────────────────────────────────────────────────────────────

# Each head sees only applicable targets; a missing stance is not a negative
# label. The lambdas balance tasks, not the relative class frequencies.
def compute_loss(
    topic_logits: dict,
    stance_logits: dict,
    intencja_logits: torch.Tensor,
    labels: dict,
    pos_weights: dict,
    lambda_stance: float = 1.0,
    lambda_intencja: float = 0.5,
) -> torch.Tensor:
    """
    labels keys expected:
      topic_labels             : (B, n_topics) float
      stance_{TOPIC}_labels    : (B, n_stances) float
      intencja_label           : (B,) long
    """
    topic_labels = labels["topic_labels"]           # (B, 7)
    device       = topic_labels.device

    # L1 — topic classification
    topic_loss = torch.tensor(0.0, device=device)
    for i, t in enumerate(TOPICS):
        pw = pos_weights.get(f"topic_{t}")
        topic_loss = topic_loss + F.binary_cross_entropy_with_logits(
            topic_logits[t],
            topic_labels[:, i],
            pos_weight=pw,
        )

    # L2 — stance (conditional)
    stance_loss  = torch.tensor(0.0, device=device)
    n_stance_terms = 0
    for t in STANCE_TOPICS:
        t_idx = TOPICS.index(t)
        mask  = topic_labels[:, t_idx].bool()   # rows where topic GT == 1
        if mask.sum() < 1:
            continue

        s_logits = stance_logits[t][mask]                           # (m, n_stances)
        s_labels = labels[f"stance_{t}_labels"][mask]               # (m, n_stances)

        # Per-class pos_weights stacked into a (n_stances,) vector
        pw_vec = torch.stack([
            pos_weights.get(f"stance_{t}_{cls}",
                            torch.tensor(1.0, device=device))
            for cls in STANCE_CLASSES[t]
        ])                                                           # (n_stances,)

        stance_loss  = stance_loss + F.binary_cross_entropy_with_logits(
            s_logits, s_labels, pos_weight=pw_vec,
        )
        n_stance_terms += 1

    if n_stance_terms > 0:
        stance_loss = stance_loss / n_stance_terms

    # L3 — intencja (conditional on INNE)
    intencja_loss = torch.tensor(0.0, device=device)
    inne_idx      = TOPICS.index("INNE")
    inne_mask     = topic_labels[:, inne_idx].bool()
    intencja_lbl  = labels["intencja_label"]
    valid_mask    = inne_mask & (intencja_lbl >= 0)

    if valid_mask.sum() > 0:
        intencja_loss = F.cross_entropy(
            intencja_logits[valid_mask],
            intencja_lbl[valid_mask],
        )

    return topic_loss + lambda_stance * stance_loss + lambda_intencja * intencja_loss


# ── train epoch ───────────────────────────────────────────────────────────────

def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    pos_weights: dict,
    device: torch.device,
    lambda_stance: float,
    lambda_intencja: float,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler=None,
) -> float:
    model.train()
    total_loss = torch.tensor(0.0, device=device)
    ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    )

    for batch, labels in tqdm(loader, desc="train", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = {k: v.to(device) for k, v in labels.items()}

        optimizer.zero_grad(set_to_none=True)

        with ctx:
            t_logits, s_logits, i_logits = model(input_ids, attention_mask)
            loss = compute_loss(
                t_logits, s_logits, i_logits, labels, pos_weights,
                lambda_stance, lambda_intencja,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.detach()

    return (total_loss / len(loader)).item()


# ── evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
# Evaluation switches off gradients/dropout and thresholds logits for F1.
# Keep test metrics out of checkpoint selection and early stopping.
def evaluate(
    model,
    loader,
    pos_weights: dict,
    device: torch.device,
    lambda_stance: float,
    lambda_intencja: float,
) -> tuple[float, dict[str, float]]:
    """
    Returns (val_loss, metrics_dict).

    metrics_dict keys
    -----------------
      topic_{T}_f1         : macro-F1 for topic T (binary)
      mean_topic_f1        : mean over 6 reliable topics (excl. INNE, SPRAWCZOSC)
      stance_{T}_{cls}_f1  : per-class F1 (optional, verbose)
      intencja_f1          : macro-F1 for intencja (INNE tweets only)
    """
    model.eval()
    total_loss = 0.0

    # Collect predictions and labels
    all_topic_preds:  list[np.ndarray] = []
    all_topic_labels: list[np.ndarray] = []
    stance_preds:  dict[str, list[np.ndarray]] = {t: [] for t in STANCE_TOPICS}
    stance_labels: dict[str, list[np.ndarray]] = {t: [] for t in STANCE_TOPICS}
    all_intencja_preds:  list[np.ndarray] = []
    all_intencja_labels: list[np.ndarray] = []

    inne_idx = TOPICS.index("INNE")

    for batch, labels in tqdm(loader, desc="val  ", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels_dev     = {k: v.to(device) for k, v in labels.items()}

        t_logits, s_logits, i_logits = model(input_ids, attention_mask)
        loss = compute_loss(
            t_logits, s_logits, i_logits, labels_dev, pos_weights,
            lambda_stance, lambda_intencja,
        )
        total_loss += loss.item()

        topic_lbl = labels_dev["topic_labels"].cpu()   # (B, 7)

        # Topic predictions
        topic_pred_mat = torch.stack(
            [torch.sigmoid(t_logits[t]) for t in TOPICS], dim=1
        ).cpu()   # (B, 7)
        all_topic_preds.append((topic_pred_mat >= 0.5).numpy().astype(int))
        all_topic_labels.append(topic_lbl.numpy().astype(int))

        # Stance predictions (collect only topic-positive rows)
        for t in STANCE_TOPICS:
            t_idx = TOPICS.index(t)
            mask  = (topic_lbl[:, t_idx] == 1)
            if mask.sum() < 1:
                continue
            sp    = (torch.sigmoid(s_logits[t][mask.to(device)]) >= 0.5).cpu().numpy().astype(int)
            sl    = labels[f"stance_{t}_labels"][mask].numpy().astype(int)
            stance_preds[t].append(sp)
            stance_labels[t].append(sl)

        # Intencja predictions (collect only INNE + valid rows)
        inne_mask  = (topic_lbl[:, inne_idx] == 1)
        int_lbl    = labels["intencja_label"]
        valid_mask = inne_mask & (int_lbl >= 0)
        if valid_mask.sum() > 0:
            ip = i_logits[valid_mask.to(device)].argmax(dim=-1).cpu().numpy()
            il = int_lbl[valid_mask].numpy()
            all_intencja_preds.append(ip)
            all_intencja_labels.append(il)

    # ── compute metrics ───────────────────────────────────────────────────────
    metrics: dict[str, float] = {}

    all_tp  = np.concatenate(all_topic_preds,  axis=0)   # (N, 7)
    all_tl  = np.concatenate(all_topic_labels, axis=0)

    # Per-topic binary F1
    primary_topics = ["IMIGRACJA", "KLIMAT", "SZCZEPIONKI", "ZDROWIE", "NAUKOWCY"]
    primary_f1s    = []
    for i, t in enumerate(TOPICS):
        f1 = f1_score(all_tl[:, i], all_tp[:, i], average="binary", zero_division=0)
        metrics[f"topic_{t}_f1"] = float(f1)
        if t in primary_topics:
            primary_f1s.append(f1)

    metrics["mean_topic_f1"] = float(np.mean(primary_f1s)) if primary_f1s else 0.0

    # Per-topic stance F1 (macro over stance classes)
    for t in STANCE_TOPICS:
        if stance_preds[t]:
            sp_all = np.concatenate(stance_preds[t],  axis=0)
            sl_all = np.concatenate(stance_labels[t], axis=0)
            for j, cls in enumerate(STANCE_CLASSES[t]):
                f1 = f1_score(sl_all[:, j], sp_all[:, j], average="binary", zero_division=0)
                metrics[f"stance_{t}_{cls}_f1"] = float(f1)
            macro = f1_score(sl_all, sp_all, average="macro", zero_division=0)
            metrics[f"stance_{t}_macro_f1"] = float(macro)

    # Intencja F1
    if all_intencja_preds:
        ip_all = np.concatenate(all_intencja_preds)
        il_all = np.concatenate(all_intencja_labels)
        metrics["intencja_f1"] = float(
            f1_score(il_all, ip_all, average="macro", zero_division=0)
        )

    return total_loss / len(loader), metrics


# ── training loop ─────────────────────────────────────────────────────────────

def training_loop(
    model,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    pos_weights: dict,
    device: torch.device,
    save_path: str,
    epochs: int = 60,
    patience: int = 10,
    lambda_stance: float = 1.0,
    lambda_intencja: float = 0.5,
    use_wandb: bool = True,
    use_amp: bool = True,
) -> float:
    """Returns the best mean_topic_f1 achieved."""
    # Blackwell (SM 12.0) and Ampere+ prefer bfloat16 — no GradScaler needed.
    # Older GPUs fall back to float16 with GradScaler.
    major = torch.cuda.get_device_properties(device).major if device.type == "cuda" else 0
    use_bf16 = device.type == "cuda" and major >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = (
        torch.amp.GradScaler("cuda")
        if use_amp and device.type == "cuda" and not use_bf16
        else None
    )

    # ── CUDA warmup ───────────────────────────────────────────────────────────
    # On first run with a new GPU arch (e.g. Blackwell SM12.0), PyTorch JIT-
    # compiles CUDA kernels lazily — one per unique op shape, each taking 1-3s.
    # Running N warmup steps upfront triggers all compilations so the real
    # epoch loop starts at full throughput.  Kernels are also cached to disk by
    # the CUDA driver, so this cost is paid only once across all runs.
    if device.type == "cuda":
        print("CUDA warmup (3 steps) — pre-compiles Blackwell kernels...")
        _warmup_iter = iter(train_loader)
        for _ in range(3):
            try:
                _wb, _wl = next(_warmup_iter)
            except StopIteration:
                break
            _ids = _wb["input_ids"].to(device)
            _msk = _wb["attention_mask"].to(device)
            _lbs = {k: v.to(device) for k, v in _wl.items()}
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                _t, _s, _i = model(_ids, _msk)
                _loss = compute_loss(_t, _s, _i, _lbs, pos_weights,
                                     lambda_stance, lambda_intencja)
            _loss.backward()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        del _warmup_iter, _wb, _wl, _ids, _msk, _lbs, _t, _s, _i, _loss
        print("  Done.")

    best_metric       = -np.inf
    epochs_no_improve = 0
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, pos_weights,
            device, lambda_stance, lambda_intencja, amp_dtype, scaler,
        )
        val_loss, metrics = evaluate(
            model, val_loader, pos_weights, device, lambda_stance, lambda_intencja,
        )
        mean_f1 = metrics["mean_topic_f1"]

        # ── console ──────────────────────────────────────────────────────────
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={train_loss:.5f}  "
            f"val_loss={val_loss:.5f}  "
            f"mean_topic_f1={mean_f1:.4f}"
            + (" *" if mean_f1 > best_metric else "")
        )
        topic_line = "  ".join(
            f"{t}:{metrics.get(f'topic_{t}_f1', 0):.3f}" for t in TOPICS
        )
        print(f"         topics  : {topic_line}")
        if "intencja_f1" in metrics:
            print(f"         intencja: {metrics['intencja_f1']:.3f}")

        # ── WandB ─────────────────────────────────────────────────────────────
        if use_wandb:
            log = {
                "epoch":          epoch,
                "train_loss":     train_loss,
                "val_loss":       val_loss,
                "mean_topic_f1":  mean_f1,
                "lr":             scheduler.get_last_lr()[0],
            }
            log.update(metrics)
            wandb.log(log)

        # ── checkpoint ────────────────────────────────────────────────────────
        if mean_f1 > best_metric:
            best_metric       = mean_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), save_path)
            print(f"         --> saved (best={best_metric:.4f})")
            if use_wandb:
                wandb.run.summary["mean_topic_f1"] = best_metric
                for k, v in metrics.items():
                    wandb.run.summary[k] = v
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    return best_metric
