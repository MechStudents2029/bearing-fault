"""The committed Day 2 results must be internally consistent and match the README.

These read docs/day2-results.json (committed output of scripts/train_classic.py), so they
need no real data; they catch hand-edited or stale numbers.
"""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = json.loads((ROOT / "docs" / "day2-results.json").read_text())


def _all_metrics():
    for proto, models in RES["protocols"].items():
        for name, r in models.items():
            yield f"{proto}/{name}/pooled", r["pooled"]
            for fold, m in r["folds"].items():
                yield f"{proto}/{name}/{fold}", m
    for name, m in RES["random_window_split_LEAKY"].items():
        yield f"leaky/{name}", m


@pytest.mark.parametrize("key,m", list(_all_metrics()), ids=lambda v: v if isinstance(v, str) else "")
def test_metrics_agree_with_confusion_matrix(key, m):
    cm = np.asarray(m["confusion"])
    assert cm.sum() == m["n"]
    assert np.isclose(np.trace(cm) / cm.sum(), m["accuracy"])
    for i, lab in enumerate(m["labels"]):
        row = cm[i].sum()
        assert np.isclose(cm[i, i] / row if row else 0.0, m["recall"][lab])


def test_pooled_counts_cover_every_window_once_per_load_split():
    n = RES["n_windows"]
    for name, r in RES["protocols"]["leave_one_load_out"].items():
        assert r["pooled"]["n"] == n
    # load+size folds: every fault window is tested once, every normal window 3 times
    normal = sum(RES["windows_per_class_per_load"]["normal"].values())
    for name, r in RES["protocols"]["leave_load_and_size_out"].items():
        assert r["pooled"]["n"] == n - normal + 3 * normal


def test_readme_quotes_the_committed_numbers():
    readme = (ROOT / "README.md").read_text()
    P = RES["protocols"]
    for name in ("majority_class", "nearest_centroid_rms_kurtosis", "logistic_regression", "random_forest"):
        for proto in ("leave_load_and_size_out", "leave_one_load_out"):
            p = P[proto][name]["pooled"]
            assert f"{100 * p['accuracy']:.1f} %" in readme, (proto, name)
            assert f"{100 * p['macro_f1']:.1f} %" in readme, (proto, name)
    rf = P["leave_load_and_size_out"]["random_forest"]["pooled"]
    recall = " / ".join(f"{100 * rf['recall'][k]:.1f}" for k in ("normal", "inner", "ball", "outer"))
    assert recall.replace("100.0", "100") in readme
