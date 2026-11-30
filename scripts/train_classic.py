#!/usr/bin/env python3
"""Day 2: classic models on DSP features, evaluated on held-out loads and fault sizes.

Loads the Day 2 CWRU set (40 recordings: normal + inner / ball / outer@6 faults of
0.007/0.014/0.021 in at 0-3 hp), cuts every record into non-overlapping windows, extracts
the Day 1 features per window, and compares two baselines with logistic regression and a
random forest.

Protocols (every recording is wholly in train or in test):
  leave_load_and_size_out  main: hold out one load AND one fault size (12 folds)
  leave_one_load_out       hold out one load (4 folds)
A stratified random-window split is also run and labelled LEAKY.

Writes docs/day2-results.json and docs/day2-results.md.
Usage: python scripts/download_cwru.py && python scripts/train_classic.py [--window 4096]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bearing_fault.data import DAY2_FILES, DEFAULT_DATA_DIR, load_files  # noqa: E402
from bearing_fault.dataset import (  # noqa: E402
    DEFAULT_BAND,
    DEFAULT_WINDOW,
    LABELS,
    build_feature_table,
    leave_load_and_size_out,
    leave_one_load_out,
    random_window_split,
)
from bearing_fault.models import BASELINES, evaluate, fit_predict, make_models  # noqa: E402


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


PROTOCOLS = {
    "leave_load_and_size_out": leave_load_and_size_out,
    "leave_one_load_out": leave_one_load_out,
}


def fold_key(k) -> str:
    return f"{k[0]}hp_{round(k[1] * 1000):03d}" if isinstance(k, tuple) else f"{k}hp"


def run_protocol(table, models, splitter, seed: int, importance: bool) -> dict:
    res: dict[str, dict] = {name: {"folds": {}} for name in models}
    pooled_pred: dict[str, list] = {name: [] for name in models}
    pooled_true: list = []
    perm = []
    for key, tr, te in splitter(table):
        pooled_true += table.y[te].tolist()
        for name, model in models.items():
            m, pred = fit_predict(model, table.X[tr], table.y[tr], table.X[te])
            res[name]["folds"][fold_key(key)] = evaluate(table.y[te], pred)
            pooled_pred[name] += pred.tolist()
            if importance and name == "random_forest":
                pi = permutation_importance(
                    m, table.X[te], table.y[te], scoring="f1_macro", n_repeats=10, random_state=seed
                )
                perm.append(pi.importances_mean)
    for name in models:
        res[name]["pooled"] = evaluate(pooled_true, pooled_pred[name])
        accs = [f["accuracy"] for f in res[name]["folds"].values()]
        f1s = [f["macro_f1"] for f in res[name]["folds"].values()]
        res[name]["fold_mean"] = {"accuracy": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}
        res[name]["fold_min"] = {"accuracy": float(np.min(accs)), "macro_f1": float(np.min(f1s))}
    if importance:
        res["_rf_permutation_importance"] = dict(zip(table.feature_names, map(float, np.mean(perm, axis=0))))
    return res


def run(data_dir: Path, window: int, seed: int) -> dict:
    recs = load_files(DAY2_FILES, data_dir)
    table = build_feature_table(recs, length=window, band=DEFAULT_BAND)
    models = make_models(seed)
    counts = {
        lab: {str(load): int(np.sum((table.y == lab) & (table.load_hp == load))) for load in range(4)}
        for lab in LABELS
    }
    protocols = {
        name: run_protocol(table, models, fn, seed, importance=(name == "leave_load_and_size_out"))
        for name, fn in PROTOCOLS.items()
    }
    perm = protocols["leave_load_and_size_out"].pop("_rf_permutation_importance")

    tr, te = random_window_split(table, seed=seed)
    leaky = {}
    for name, model in models.items():
        _, pred = fit_predict(model, table.X[tr], table.y[tr], table.X[te])
        leaky[name] = evaluate(table.y[te], pred)

    rf_all = make_models(seed)["random_forest"].fit(table.X, table.y)
    return {
        "config": {
            "files": [f.filename for f in DAY2_FILES],
            "fs_hz": 12000,
            "window_samples": window,
            "hop_samples": window,
            "envelope_band_hz": list(DEFAULT_BAND),
            "features": list(table.feature_names),
            "seed": seed,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "n_windows": len(table),
        "n_recordings": len(recs),
        "windows_per_class_per_load": counts,
        "protocols": protocols,
        "random_window_split_LEAKY": leaky,
        "feature_importance": {
            "random_forest_permutation_macro_f1_strict_mean": perm,
            "random_forest_impurity_all_data": dict(zip(table.feature_names, map(float, rf_all.feature_importances_))),
        },
        "baselines": list(BASELINES),
    }


def summary_table(res: dict, proto: str) -> list[str]:
    out = [
        "| model | pooled acc % | pooled macro-F1 % | worst-fold acc % | recall normal | inner | ball | outer |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in res["protocols"][proto].items():
        p = r["pooled"]
        tag = " (baseline)" if name in res["baselines"] else ""
        out.append(
            f"| {name}{tag} | {pct(p['accuracy'])} | {pct(p['macro_f1'])} | {pct(r['fold_min']['accuracy'])} | "
            + " | ".join(pct(p["recall"][lab]) for lab in LABELS)
            + " |"
        )
    return out


def confusion(cm, title: str) -> list[str]:
    out = ["", title, "", "| true \\ pred | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for lab, row in zip(LABELS, cm):
        out.append(f"| {lab} | " + " | ".join(map(str, row)) + " |")
    return out


def to_markdown(res: dict) -> str:
    cfg = res["config"]
    P = res["protocols"]
    out = [
        "# Day 2 results: classic models on DSP features",
        "",
        "Generated by `python scripts/train_classic.py` (do not edit by hand).",
        f"{res['n_recordings']} CWRU recordings -> {res['n_windows']} non-overlapping windows of "
        f"{cfg['window_samples']} samples ({cfg['window_samples'] / cfg['fs_hz']:.3f} s at 12 kHz), "
        f"envelope band {cfg['envelope_band_hz'][0]:.0f}-{cfg['envelope_band_hz'][1]:.0f} Hz, "
        f"scikit-learn {cfg['sklearn']}, seed {cfg['seed']}.",
        "",
        "## Windows per class and motor load",
        "",
        "Fault classes pool three fault sizes (0.007\", 0.014\", 0.021\") per load.",
        "",
        "| class | 0 hp | 1 hp | 2 hp | 3 hp |",
        "|---|---|---|---|---|",
    ]
    for lab, c in res["windows_per_class_per_load"].items():
        out.append(f"| {lab} | " + " | ".join(str(c[str(k)]) for k in range(4)) + " |")
    out += [
        "",
        "## Main result: hold out one motor load AND one fault size (12 folds)",
        "",
        "Test = the fault recordings of one size at one load + the normal recording at that",
        "load. Train = the other two fault sizes at the other three loads + the other three",
        "normal recordings. The test bearings and operating condition are never seen in",
        "training. *Pooled* = all held-out predictions concatenated; recall is pooled.",
        "",
    ]
    out += summary_table(res, "leave_load_and_size_out")
    sizes = ("007", "014", "021")
    out += ["", "Random-forest accuracy % per fold (rows = held-out load, cols = held-out fault size):", ""]
    out += ["| load | 0.007\" | 0.014\" | 0.021\" |", "|---|---|---|---|"]
    rf = P["leave_load_and_size_out"]["random_forest"]["folds"]
    for k in range(4):
        out.append(f"| {k} hp | " + " | ".join(pct(rf[f"{k}hp_{s}"]["accuracy"]) for s in sizes) + " |")
    for name in ("random_forest", "logistic_regression", "nearest_centroid_rms_kurtosis"):
        out += confusion(
            P["leave_load_and_size_out"][name]["pooled"]["confusion"],
            f"Pooled confusion matrix, `{name}` (rows = true, cols = predicted):",
        )
    out += [
        "",
        "## Hold out one motor load only (4 folds)",
        "",
        "Train on three loads, test on the fourth; all fault sizes appear on both sides (as",
        "different recordings of the same bearings at other loads).",
        "",
    ]
    out += summary_table(res, "leave_one_load_out")
    out += [
        "",
        "## Random-window split (OPTIMISTIC / LEAKY)",
        "",
        "Stratified 75/25 split over windows: windows of the same recording are on both",
        "sides, so this mostly measures recognising recordings. For comparison only.",
        "",
        "| model | acc % | macro-F1 % |",
        "|---|---|---|",
    ]
    for name, r in res["random_window_split_LEAKY"].items():
        out.append(f"| {name} | {pct(r['accuracy'])} | {pct(r['macro_f1'])} |")
    imp = res["feature_importance"]
    pi = imp["random_forest_permutation_macro_f1_strict_mean"]
    ii = imp["random_forest_impurity_all_data"]
    out += [
        "",
        "## Random-forest feature importance",
        "",
        "Permutation = drop in held-out macro-F1 when one feature is shuffled, averaged over the",
        "12 load-and-size folds (features are correlated, so this understates shared signal).",
        "Impurity = mean decrease in impurity of a forest fit on all windows.",
        "",
        "| feature | permutation (macro-F1 drop) | impurity |",
        "|---|---|---|",
    ]
    for k in sorted(pi, key=pi.get, reverse=True):
        out.append(f"| {k} | {pi[k]:.3f} | {ii[k]:.3f} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    args = ap.parse_args()
    res = run(args.data, args.window, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "day2-results.json").write_text(json.dumps(res, indent=2) + "\n")
    md = to_markdown(res)
    (args.out / "day2-results.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
