#!/usr/bin/env python3
"""How much do the Day 3 numbers move with the random seed?

Re-runs the main protocol (hold out load AND fault size, 12 folds) of scripts/train_cnn.py
for several seeds. The seed drives CNN weight init, batch order and shift augmentation, and
the random forest's bootstrap. Folds, windows and every hyper-parameter are unchanged.

Writes docs/day3-seed-sensitivity.json.
Usage: python scripts/cnn_seed_sweep.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from train_cnn import MODELS, run_protocol  # noqa: E402

from bearing_fault.cnn import CNNConfig  # noqa: E402
from bearing_fault.data import DAY2_FILES, DEFAULT_DATA_DIR, load_files  # noqa: E402
from bearing_fault.dataset import (  # noqa: E402
    DEFAULT_BAND,
    DEFAULT_WINDOW,
    build_feature_table,
    build_window_table,
    leave_load_and_size_out,
)


def summarise(res: dict) -> dict:
    out = {}
    for name in MODELS:
        p = res[name]["pooled"]
        out[name] = {
            "accuracy": p["accuracy"],
            "macro_f1": p["macro_f1"],
            "recall": p["recall"],
            "per_size_fault_accuracy": res[name]["breakdown"]["per_size_fault_accuracy"],
            "confusion": p["confusion"],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "day3-seed-sensitivity.json")
    args = ap.parse_args()
    recs = load_files(DAY2_FILES, args.data)
    feat = build_feature_table(recs, length=DEFAULT_WINDOW, band=DEFAULT_BAND)
    win = build_window_table(recs, length=DEFAULT_WINDOW)
    dense = build_window_table(recs, length=DEFAULT_WINDOW, hop=DEFAULT_WINDOW // 2)
    cfg = CNNConfig()
    per_seed = {}
    for seed in args.seeds:
        print(f"seed {seed}", flush=True)
        per_seed[str(seed)] = summarise(run_protocol(feat, win, dense, leave_load_and_size_out, seed, cfg, None))
    stats = {}
    for name in MODELS:
        for metric in ("accuracy", "macro_f1"):
            v = np.array([per_seed[s][name][metric] for s in per_seed])
            stats[f"{name}_{metric}"] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                                         "min": float(v.min()), "max": float(v.max())}
    res = {"protocol": "leave_load_and_size_out", "seeds": args.seeds, "cnn": cfg.to_dict(),
           "per_seed": per_seed, "summary": stats}
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    for k, s in stats.items():
        print(f"{k}: mean {100 * s['mean']:.1f}  std {100 * s['std']:.1f}  range {100 * s['min']:.1f}-{100 * s['max']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
