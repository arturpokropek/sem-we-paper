# Paper guide: Appendix H.3; optional monitoring
# Purpose: Poll W&B and render a terminal progress dashboard.
# Inputs / outputs: --entity and --sweep_id; requires W&B access.

"""
watch_sweep.py
==============
Live terminal monitor for the tweet-annotation WandB sweep.

Displays:
  - Sweep header (state, run count, best so far)
  - Active run: per-epoch table (loss, mean_f1, per-topic F1s)
  - Leaderboard: completed runs ranked by best mean_topic_f1

WandB API is polled in a background thread every 30 s.
Terminal redraws every 1 s using cursor-home (no flicker).

Usage:
  python scripts/watch_sweep.py --sweep_id <id> --entity <entity>
  python scripts/watch_sweep.py --sweep_id <id> --entity <entity> --poll 15
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import threading
from datetime import datetime
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wandb

from scripts.model import TOPICS

# Enable ANSI VT escape processing on Windows
if os.name == "nt":
    try:
        import ctypes
        _k32 = ctypes.windll.kernel32
        _h   = _k32.GetStdHandle(-11)
        _m   = ctypes.c_ulong()
        _k32.GetConsoleMode(_h, ctypes.byref(_m))
        _k32.SetConsoleMode(_h, _m.value | 0x0004)
    except Exception:
        pass

POLL_SECS    = 30
DRAW_SECS    = 1
SECS_PER_EPOCH = 90   # ~1:30/epoch for polish_roberta bs=256 on RTX 5080

PRIMARY_TOPICS = ["IMIGRACJA", "KLIMAT", "SZCZEPIONKI", "ZDROWIE", "NAUKOWCY"]


def _f(val, fmt=".4f"):
    try:
        return format(float(val), fmt)
    except (TypeError, ValueError):
        return "-"


# ── shared state ──────────────────────────────────────────────────────────────

class State:
    def __init__(self):
        self.lock        = threading.Lock()
        self.sweep_state = "PENDING"
        self.completed   = []    # list of dicts, sorted by best mean_topic_f1 desc
        self.active      = None  # dict with config + epoch history rows
        self.last_poll   = None
        self.error       = None
        self.done        = False


# ── poller ────────────────────────────────────────────────────────────────────

def fetch_once(entity: str, project: str, sweep_id: str, state: State):
    try:
        api   = wandb.Api(timeout=20)
        sweep = api.sweep(f"{entity}/{project}/{sweep_id}")

        completed = []
        active    = None

        for run in sweep.runs:
            cfg = run.config
            summary = run.summary

            base = {
                "name":       run.name,
                "id":         run.id,
                "state":      run.state,
                "lr":         _f(cfg.get("lr"),           ".2e"),
                "dropout":    _f(cfg.get("dropout"),      ".2f"),
                "wd":         _f(cfg.get("weight_decay"), ".4f"),
                "warmup":     _f(cfg.get("warmup_ratio"), ".3f"),
                "l_stance":   _f(cfg.get("lambda_stance"),   ".2f"),
                "l_intencja": _f(cfg.get("lambda_intencja"), ".2f"),
            }

            if run.state == "running":
                # Fetch per-epoch history for the live run
                history_rows = []
                try:
                    keys = (
                        ["epoch", "train_loss", "val_loss", "mean_topic_f1"]
                        + [f"topic_{t}_f1" for t in TOPICS]
                        + ["intencja_f1"]
                    )
                    df = run.history(samples=50, keys=keys, pandas=True)
                    if not df.empty and "epoch" in df.columns:
                        df = df.dropna(subset=["epoch"]).sort_values("epoch")
                        for _, row in df.iterrows():
                            history_rows.append({
                                "epoch":         int(row.get("epoch", 0)),
                                "train_loss":    _f(row.get("train_loss"),    ".5f"),
                                "val_loss":      _f(row.get("val_loss"),      ".5f"),
                                "mean_topic_f1": _f(row.get("mean_topic_f1"), ".4f"),
                                **{f"topic_{t}": _f(row.get(f"topic_{t}_f1"), ".3f")
                                   for t in TOPICS},
                                "intencja":      _f(row.get("intencja_f1"),   ".3f"),
                            })
                except Exception:
                    pass

                # Best epoch by mean_topic_f1
                best_ep = None
                best_f1 = -1.0
                for r in history_rows:
                    try:
                        v = float(r["mean_topic_f1"])
                        if v > best_f1:
                            best_f1 = v
                            best_ep = r["epoch"]
                    except (ValueError, TypeError):
                        pass

                active = {
                    **base,
                    "history":  history_rows,
                    "best_ep":  best_ep,
                    "fetch_ts": time.monotonic(),
                }

            elif run.state in ("finished", "crashed", "failed"):
                mf1 = summary.get("mean_topic_f1")
                if mf1 is None:
                    continue
                row = {
                    **base,
                    "mean_topic_f1": float(mf1),
                    **{f"topic_{t}": _f(summary.get(f"topic_{t}_f1"), ".3f")
                       for t in TOPICS},
                    "intencja": _f(summary.get("intencja_f1"), ".3f"),
                }
                completed.append(row)

        completed.sort(key=lambda r: r["mean_topic_f1"], reverse=True)

        with state.lock:
            state.sweep_state = sweep.state
            state.completed   = completed
            state.active      = active
            state.last_poll   = time.monotonic()
            state.error       = None

    except Exception as exc:
        with state.lock:
            state.error = str(exc)


def _poller(entity, project, sweep_id, state, poll_secs):
    while not state.done:
        fetch_once(entity, project, sweep_id, state)
        for _ in range(poll_secs * 10):
            if state.done:
                return
            time.sleep(0.1)


# ── rendering ─────────────────────────────────────────────────────────────────

def _bar(epoch, max_epochs=25, width=20):
    if epoch is None:
        return f"[{'?':^{width}}]"
    frac   = min(epoch / max_epochs, 1.0)
    filled = int(frac * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {epoch}/{max_epochs}"


def render(state: State, entity, project, sweep_id, poll_secs, max_epochs):
    buf = StringIO()
    W   = 110

    def L(text=""):
        buf.write(f"{text}\033[K\n")

    with state.lock:
        sw_state   = state.sweep_state
        completed  = list(state.completed)
        active     = dict(state.active) if state.active else None
        last_poll  = state.last_poll
        error      = state.error

    now = datetime.now().strftime("%H:%M:%S")
    ago = f"{time.monotonic() - last_poll:.0f}s ago" if last_poll else "never"
    n_done = len(completed)
    total  = n_done + (1 if active else 0)

    # ── header ────────────────────────────────────────────────────────────────
    L("=" * W)
    L(f"  SWEEP MONITOR  |  {entity}/{project}/{sweep_id}")
    L(f"  Sweep: {sw_state:<12} | {now} | API polled {ago} (every {poll_secs}s)")
    best_str = f"{completed[0]['mean_topic_f1']:.4f}" if completed else "n/a"
    L(f"  Runs: {total} total | {n_done} finished | {'1 running' if active else 'none running'} | Best mean_topic_f1: {best_str}")
    if error:
        L(f"  [!] Poll error: {error}")
    L("=" * W)

    # ── active run ────────────────────────────────────────────────────────────
    if active:
        L()
        # Estimate current epoch via wall-clock interpolation
        last_ep = active["history"][-1]["epoch"] if active["history"] else 0
        elapsed = time.monotonic() - active["fetch_ts"]
        est_ep  = min(last_ep + elapsed / SECS_PER_EPOCH, max_epochs)

        L(f"  RUNNING: {active['name']}   {_bar(round(est_ep), max_epochs)}")
        L(f"  lr={active['lr']}  dropout={active['dropout']}  wd={active['wd']}  "
          f"warmup={active['warmup']}  λ_stance={active['l_stance']}  λ_intencja={active['l_intencja']}")
        L()

        if active["history"]:
            # Column header
            t_cols = "  ".join(f"{t[:6]:>6}" for t in PRIMARY_TOPICS)
            L(f"  {'ep':>3}  {'train_loss':>10}  {'val_loss':>9}  {'mean_f1':>7}  {t_cols}  {'INNE':>6}  {'intencja':>8}")
            L(f"  {'-'*3}  {'-'*10}  {'-'*9}  {'-'*7}  {'  '.join(['-'*6]*len(PRIMARY_TOPICS))}  {'-'*6}  {'-'*8}")

            for row in active["history"]:
                ep    = row["epoch"]
                mark  = " *" if ep == active["best_ep"] else "  "
                t_vals = "  ".join(f"{row.get(f'topic_{t}', '-'):>6}" for t in PRIMARY_TOPICS)
                inne   = row.get("topic_INNE", "-")
                L(f"  {ep:>3}{mark}"
                  f"{row['train_loss']:>10}  "
                  f"{row['val_loss']:>9}  "
                  f"{row['mean_topic_f1']:>7}  "
                  f"{t_vals}  "
                  f"{inne:>6}  "
                  f"{row['intencja']:>8}")
        else:
            L("  (waiting for first epoch to complete...)")
        L()

    # ── leaderboard ───────────────────────────────────────────────────────────
    if completed:
        L(f"  {'#':>3}  {'run':<16}  {'mean_f1':>7}  {'lr':>9}  {'drop':>5}  "
          f"{'wd':>7}  {'warmup':>6}  {'λ_st':>5}  {'λ_in':>5}  "
          + "  ".join(f"{t[:6]:>6}" for t in PRIMARY_TOPICS)
          + f"  {'intencja':>8}")
        L(f"  {'-'*3}  {'-'*16}  {'-'*7}  {'-'*9}  {'-'*5}  "
          f"{'-'*7}  {'-'*6}  {'-'*5}  {'-'*5}  "
          + "  ".join(["-"*6]*len(PRIMARY_TOPICS))
          + f"  {'-'*8}")

        for i, r in enumerate(completed):
            mark   = " *" if i == 0 else "  "
            t_vals = "  ".join(f"{r.get(f'topic_{t}', '-'):>6}" for t in PRIMARY_TOPICS)
            L(f"  {i+1:>3}{mark}"
              f"{r['name']:<16}  "
              f"{r['mean_topic_f1']:>7.4f}  "
              f"{r['lr']:>9}  "
              f"{r['dropout']:>5}  "
              f"{r['wd']:>7}  "
              f"{r['warmup']:>6}  "
              f"{r['l_stance']:>5}  "
              f"{r['l_intencja']:>5}  "
              f"{t_vals}  "
              f"{r['intencja']:>8}")
    else:
        L("  No completed runs yet.")

    L()
    L(f"  WandB: https://wandb.ai/{entity}/{project}/sweeps/{sweep_id}")

    sys.stdout.write("\033[H" + buf.getvalue() + "\033[J")
    sys.stdout.flush()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep_id",  required=True,  help="WandB sweep ID")
    parser.add_argument("--entity",    required=True,  help="WandB entity")
    parser.add_argument("--project",   default="tweet_annotation")
    parser.add_argument("--poll",      type=int, default=POLL_SECS,
                        help="API poll interval in seconds (default 30)")
    parser.add_argument("--max_epochs", type=int, default=25,
                        help="Max epochs (for progress bar, default 25)")
    args = parser.parse_args()

    state = State()

    print(f"Connecting to {args.entity}/{args.project}/{args.sweep_id} ...")
    fetch_once(args.entity, args.project, args.sweep_id, state)

    t = threading.Thread(
        target=_poller,
        args=(args.entity, args.project, args.sweep_id, state, args.poll),
        daemon=True,
    )
    t.start()

    # Clear screen once before entering the redraw loop
    os.system("cls" if os.name == "nt" else "clear")

    try:
        while True:
            render(state, args.entity, args.project, args.sweep_id,
                   args.poll, args.max_epochs)

            with state.lock:
                finished = state.sweep_state in ("FINISHED", "CANCELLED")

            if finished:
                print(f"\nSweep {state.sweep_state}. Monitor exiting.")
                break

            time.sleep(DRAW_SECS)

    except KeyboardInterrupt:
        print("\nMonitor stopped.")
    finally:
        state.done = True


if __name__ == "__main__":
    main()
