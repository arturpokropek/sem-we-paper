# Paper guide: Appendix H.3
# Purpose: Create or attach to a W&B sweep and dispatch training trials.
# Inputs / outputs: Run from bert_training/; --entity plus --create or --sweep_id; optional --count.

"""
run_sweep.py
============
Helper to create (optionally) and launch a WandB sweep agent with a
count limit.

Usage examples
--------------
# Create sweep + launch agent immediately (60 runs):
  python scripts/run_sweep.py --entity <entity> --create

# Launch agent for an existing sweep:
  python scripts/run_sweep.py --entity <entity> --sweep_id abc123

# Run only 10 trials:
  python scripts/run_sweep.py --entity <entity> --sweep_id abc123 --count 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wandb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity",   required=True,  help="WandB entity (username or team)")
    parser.add_argument("--project",  default="tweet_annotation")
    parser.add_argument("--sweep_id", default=None,   help="Existing sweep ID (skip --create)")
    parser.add_argument("--create",   action="store_true",
                        help="Create a new sweep from sweep_config.yaml")
    parser.add_argument("--config",   default=None,
                        help="Path to sweep YAML (default: scripts/sweep_config.yaml)")
    parser.add_argument("--count",    type=int, default=60,
                        help="Max number of runs for this agent")
    args = parser.parse_args()

    config_path = (
        Path(args.config) if args.config
        else Path(__file__).parent / "sweep_config.yaml"
    )

    if args.create or args.sweep_id is None:
        import yaml
        with open(config_path) as f:
            sweep_cfg = yaml.safe_load(f)
        sweep_id = wandb.sweep(
            sweep_cfg,
            entity=args.entity,
            project=args.project,
        )
        print(f"Created sweep: {sweep_id}")
    else:
        sweep_id = args.sweep_id

    from scripts.sweep_agent import main as agent_main

    wandb.agent(
        f"{args.entity}/{args.project}/{sweep_id}",
        function=agent_main,
        count=args.count,
    )


if __name__ == "__main__":
    main()
