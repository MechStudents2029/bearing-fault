#!/usr/bin/env python3
"""Day 3: small 1-D CNN on raw vibration windows vs the Day 2 random forest.

Same 40 CWRU recordings, same 12 kHz resampling, same 4096-sample non-overlapping test
windows and the same leakage-free folds as scripts/train_classic.py:
  leave_load_and_size_out  main: hold out one load AND one fault size (12 folds)
  leave_one_load_out       hold out one load (4 folds)
In each fold the random forest is refit on the Day 2 features of the training windows and
the CNN is trained on raw windows of the training recordings (cut with 50 % overlap -
more, slightly shifted examples of the *same training recordings*, so no leakage), then
both predict the identical held-out windows.

Writes docs/day3-results.json and docs/day3-results.md.
Usage: pip install -e '.[cnn]' && python scripts/download_cwru.py && python scripts/train_cnn.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from bearing_fault.cnn import BearingCNN, CNNConfig, fit_cnn, n_parameters, predict  # noqa: E402
from bearing_fault.data import DAY2_FILES, DEFAULT_DATA_DIR, load_files  # noqa: E402
from bearing_fault.dataset import (  # noqa: E402
    DEFAULT_BAND,
    DEFAULT_WINDOW,
    LABELS,
    build_feature_table,
    build_window_table,
    leave_load_and_size_out,
    leave_one_load_out,
)
from bearing_fault.models import evaluate, fit_predict, make_models  # noqa: E402

PROTOCOLS = {
    "leave_load_and_size_out": leave_load_and_size_out,
    "leave_one_load_out": leave_one_load_out,
}
MODELS = ("random_forest", "cnn")
SIZES = (0.007, 0.014, 0.021)


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


def fold_key(k) -> str:
    return f"{k[0]}hp_{round(k[1] * 1000):03d}" if isinstance(k, tuple) else f"{k}hp"


def size_key(s: float) -> str:
    return f"{round(s * 1000):03d}"


def breakdown(y_true, y_pred, sizes) -> dict:
    """Recall per fault class and per (fault class, fault size); accuracy per fault size
    over that size's fault windows (normal windows have size 0 and are reported alone)."""
    y_true, y_pred, sizes = map(np.asarray, (y_true, y_pred, sizes))
    out = {"per_class_size_recall": {}, "per_size_fault_accuracy": {}, "per_size_n": {}}
    for s in SIZES:
        m = np.isclose(sizes, s) & (y_true != "normal")
        out["per_size_fault_accuracy"][size_key(s)] = float(np.mean(y_pred[m] == y_true[m])) if m.any() else None
        out["per_size_n"][size_key(s)] = int(m.sum())
        for lab in LABELS[1:]:
            mm = m & (y_true == lab)
            out["per_class_size_recall"][f"{lab}_{size_key(s)}"] = (
                float(np.mean(y_pred[mm] == lab)) if mm.any() else None
            )
    mn = y_true == "normal"
    out["normal_recall"] = float(np.mean(y_pred[mn] == "normal")) if mn.any() else None
    return out


def run_protocol(feat, win, dense, splitter, seed: int, cfg: CNNConfig, max_folds: int | None) -> dict:
    res = {name: {"folds": {}} for name in MODELS}
    pooled = {name: [] for name in MODELS}
    true, sizes, curves = [], [], {}
    rf_model = make_models(seed)["random_forest"]
    folds_eval = list(splitter(win))
    folds_dense = list(splitter(dense))
    folds_feat = list(splitter(feat))
    for i, ((key, _, te), (kd, tr_dense, _), (kf, tr_f, te_f)) in enumerate(zip(folds_eval, folds_dense, folds_feat)):
        if max_folds is not None and i >= max_folds:
            break
        assert key == kd == kf and np.array_equal(te, te_f)
        fk = fold_key(key)
        _, rf_pred = fit_predict(rf_model, feat.X[tr_f], feat.y[tr_f], feat.X[te])
        t0 = time.time()
        fit = fit_cnn(dense.X[tr_dense], dense.y[tr_dense], cfg, seed=seed)
        cnn_pred = predict(fit, win.X[te])
        curves[fk] = {
            "loss": [round(v, 5) for v in fit.loss_curve],
            "train_acc": [round(v, 4) for v in fit.train_acc_curve],
            "n_train_windows": int(tr_dense.size),
            "seconds": round(time.time() - t0, 1),
        }
        for name, pred in (("random_forest", rf_pred), ("cnn", cnn_pred)):
            res[name]["folds"][fk] = evaluate(win.y[te], pred)
            pooled[name] += pred.tolist()
        true += win.y[te].tolist()
        sizes += win.fault_size[te].tolist()
        print(f"  {fk}: rf {pct(res['random_forest']['folds'][fk]['accuracy'])}  "
              f"cnn {pct(res['cnn']['folds'][fk]['accuracy'])}  ({curves[fk]['seconds']} s)", flush=True)
    for name in MODELS:
        res[name]["pooled"] = evaluate(true, pooled[name])
        res[name]["breakdown"] = breakdown(true, pooled[name], sizes)
        accs = [f["accuracy"] for f in res[name]["folds"].values()]
        f1s = [f["macro_f1"] for f in res[name]["folds"].values()]
        res[name]["fold_mean"] = {"accuracy": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}
        res[name]["fold_min"] = {"accuracy": float(np.min(accs)), "macro_f1": float(np.min(f1s))}
    res["cnn"]["training_curves"] = curves
    return res


def run(data_dir: Path, window: int, seed: int, cfg: CNNConfig, max_folds: int | None = None) -> dict:
    recs = load_files(DAY2_FILES, data_dir)
    feat = build_feature_table(recs, length=window, band=DEFAULT_BAND)
    win = build_window_table(recs, length=window)
    dense = build_window_table(recs, length=window, hop=window // 2)
    assert np.array_equal(feat.y, win.y) and np.array_equal(feat.file_id, win.file_id)
    protocols = {}
    for name, fn in PROTOCOLS.items():
        print(name, flush=True)
        protocols[name] = run_protocol(feat, win, dense, fn, seed, cfg, max_folds)
    return {
        "config": {
            "files": [f.filename for f in DAY2_FILES],
            "fs_hz": 12000,
            "window_samples": window,
            "test_hop_samples": window,
            "train_hop_samples_cnn": window // 2,
            "normalisation": {
                "window": "per-window zero mean, unit variance",
                "global": "per-window mean removed, divided by the training set's RMS",
            }[cfg.normalise],
            "cnn": cfg.to_dict(),
            "cnn_parameters": n_parameters(BearingCNN(len(LABELS), cfg)),
            "random_forest": "Day 2 settings: 300 trees, min_samples_leaf=2, class_weight=balanced, 9 DSP features",
            "seed": seed,
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "n_windows": len(win),
        "n_recordings": len(recs),
        "protocols": protocols,
    }


def confusion(cm, title: str) -> list[str]:
    out = ["", title, "", "| true \\ pred | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for lab, row in zip(LABELS, cm):
        out.append(f"| {lab} | " + " | ".join(map(str, row)) + " |")
    return out


def opt_pct(v) -> str:
    return "-" if v is None else pct(v)


def protocol_section(res: dict, proto: str, title: str, blurb: list[str]) -> list[str]:
    P = res["protocols"][proto]
    out = ["", f"## {title}", ""] + blurb + [""]
    out += [
        "| model | pooled acc % | pooled macro-F1 % | fold-mean acc % | worst-fold acc % | recall normal | inner | ball | outer |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in MODELS:
        r = P[name]
        p = r["pooled"]
        out.append(
            f"| {name} | {pct(p['accuracy'])} | {pct(p['macro_f1'])} | {pct(r['fold_mean']['accuracy'])} | "
            f"{pct(r['fold_min']['accuracy'])} | " + " | ".join(pct(p["recall"][lab]) for lab in LABELS) + " |"
        )
    out += ["", "Accuracy % on fault windows, by fault size (pooled over folds):", ""]
    out += ["| model | 0.007\" | 0.014\" | 0.021\" |", "|---|---|---|---|"]
    for name in MODELS:
        b = P[name]["breakdown"]["per_size_fault_accuracy"]
        out.append(f"| {name} | " + " | ".join(opt_pct(b[size_key(s)]) for s in SIZES) + " |")
    out += ["", "Recall % per fault class and size:", ""]
    out += ["| model | class | 0.007\" | 0.014\" | 0.021\" |", "|---|---|---|---|---|"]
    for name in MODELS:
        b = P[name]["breakdown"]["per_class_size_recall"]
        for lab in LABELS[1:]:
            out.append(f"| {name} | {lab} | " + " | ".join(opt_pct(b[f'{lab}_{size_key(s)}']) for s in SIZES) + " |")
    folds = list(P["cnn"]["folds"])
    out += ["", "Accuracy % per fold:", "", "| fold | random_forest | cnn |", "|---|---|---|"]
    for fk in folds:
        out.append(f"| {fk} | {pct(P['random_forest']['folds'][fk]['accuracy'])} | {pct(P['cnn']['folds'][fk]['accuracy'])} |")
    for name in MODELS:
        out += confusion(P[name]["pooled"]["confusion"], f"Pooled confusion matrix, `{name}` (rows = true, cols = predicted):")
    return out


def to_markdown(res: dict) -> str:
    c = res["config"]
    k = c["cnn"]
    out = [
        "# Day 3 results: 1-D CNN on raw windows vs Day 2 random forest",
        "",
        "Generated by `python scripts/train_cnn.py` (do not edit by hand).",
        f"{res['n_recordings']} CWRU recordings, {res['n_windows']} non-overlapping test windows of "
        f"{c['window_samples']} samples at 12 kHz. CNN: {c['cnn_parameters']} parameters, {k['epochs']} epochs, "
        f"batch {k['batch_size']}, AdamW lr {k['lr']}, trained on 50 %-overlap windows of the training "
        f"recordings, normalisation: {c['normalisation']}. RF: {c['random_forest']}. Seed {c['seed']}, "
        f"torch {c['torch']}, scikit-learn {c['sklearn']}, CPU.",
    ]
    out += protocol_section(
        res, "leave_load_and_size_out", "Main result: hold out one motor load AND one fault size (12 folds)",
        ["Same folds as Day 2: the tested bearings and motor load are never seen in training."],
    )
    out += protocol_section(
        res, "leave_one_load_out", "Hold out one motor load only (4 folds)",
        ["All fault sizes appear on both sides (other loads)."],
    )
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=CNNConfig.epochs)
    ap.add_argument("--normalise", choices=("window", "global"), default="window",
                    help="window: per-window z-score (Day 3 default); global: one training-set scale")
    ap.add_argument("--max-folds", type=int, default=None, help="debug: only the first N folds per protocol")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    ap.add_argument("--tag", default="day3-results", help="output file stem")
    args = ap.parse_args()
    cfg = CNNConfig(epochs=args.epochs, normalise=args.normalise)
    res = run(args.data, args.window, args.seed, cfg, args.max_folds)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    md = to_markdown(res)
    (args.out / f"{args.tag}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
