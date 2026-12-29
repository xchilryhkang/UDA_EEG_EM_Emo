"""Train one configuration. Everything goes to outputs/<name of the config file>/; run the command again to resume.

  python -m scripts.train --config configs/linear.yaml --jobs 4
  python -m scripts.train --config configs/linear.yaml --save predictions weights

Options here do not change a score (use one --device per configuration, because rounding differs). Everything that can change one belongs in the config file.
"""
import argparse
from pathlib import Path

import torch

from src.utils.io import OUTPUTS_DIR, load_config
from trainer.runner import SAVED, run_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes; the results do not depend on it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train-sessions", nargs="+", type=int, help="default: all")
    ap.add_argument("--targets", nargs="+", type=int, help="default: all")
    ap.add_argument("--save", nargs="+", choices=SAVED, default=(),
                    help="per-run files in outputs/<name>/runs/; finished runs without them are repeated")
    args = ap.parse_args()
    run_all(load_config(args.config), OUTPUTS_DIR / Path(args.config).stem, args.device, args.jobs,
            args.train_sessions, args.targets, args.save)
