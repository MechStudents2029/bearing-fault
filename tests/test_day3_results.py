"""The committed Day 3 results (docs/day3-results.json) must be internally consistent,
reproduce the Day 2 random forest, and match the README. No data or torch needed."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = json.loads((ROOT / "docs" / "day3-results.json").read_text())
DAY2 = json.loads((ROOT / "docs" / "day2-results.json").read_text())
MODELS = ("random_forest", "cnn")


def _all_metrics():
    for proto, models in RES["protocols"].items():
        for name in MODELS:
            r = models[name]
            yield f"{proto}/{name}/pooled", r["pooled"]
            for fold, m in r["folds"].items():
                yield f"{proto}/{name}/{fold}", m


@pytest.mark.parametrize("key,m", list(_all_metrics()), ids=lambda v: v if isinstance(v, str) else "")
def test_metrics_agree_with_confusion_matrix(key, m):
    cm = np.asarray(m["confusion"])
    assert cm.sum() == m["n"]
    assert np.isclose(np.trace(cm) / cm.sum(), m["accuracy"])
    for i, lab in enumerate(m["labels"]):
        row = cm[i].sum()
        assert np.isclose(cm[i, i] / row if row else 0.0, m["recall"][lab])


@pytest.mark.parametrize("proto", ["leave_load_and_size_out", "leave_one_load_out"])
@pytest.mark.parametrize("name", MODELS)
def test_pooled_confusion_is_sum_of_folds(proto, name):
    r = RES["protocols"][proto][name]
    folds = sum(np.asarray(f["confusion"]) for f in r["folds"].values())
    assert np.array_equal(folds, np.asarray(r["pooled"]["confusion"]))


@pytest.mark.parametrize("proto", ["leave_load_and_size_out", "leave_one_load_out"])
@pytest.mark.parametrize("name", MODELS)
def test_per_size_breakdown_agrees_with_class_recall(proto, name):
    """Per-size fault accuracy x window count gives back the correct fault windows in the
    pooled confusion matrix; per-(class, size) recalls bracket the pooled class recall."""
    r = RES["protocols"][proto][name]
    b = r["breakdown"]
    cm = np.asarray(r["pooled"]["confusion"])
    labels = r["pooled"]["labels"]
    n_size = b["per_size_n"]
    for lab in labels[1:]:
        recs = [b["per_class_size_recall"][f"{lab}_{s}"] for s in n_size]
        assert all(0.0 <= v <= 1.0 for v in recs)
        assert min(recs) - 1e-9 <= r["pooled"]["recall"][lab] <= max(recs) + 1e-9
    assert np.isclose(b["normal_recall"], r["pooled"]["recall"]["normal"])
    fault_correct = np.trace(cm) - cm[0, 0]
    est = sum(b["per_size_fault_accuracy"][s] * n for s, n in n_size.items())
    assert np.isclose(est, fault_correct)
    assert sum(n_size.values()) == cm[1:].sum()


@pytest.mark.parametrize("proto", ["leave_load_and_size_out", "leave_one_load_out"])
def test_random_forest_reproduces_day2(proto):
    d3 = RES["protocols"][proto]["random_forest"]
    d2 = DAY2["protocols"][proto]["random_forest"]
    assert d3["pooled"]["confusion"] == d2["pooled"]["confusion"]
    for fold, m in d2["folds"].items():
        assert d3["folds"][fold]["confusion"] == m["confusion"], fold


def test_cnn_training_curves_cover_every_fold():
    for proto, r in RES["protocols"].items():
        curves = r["cnn"]["training_curves"]
        assert set(curves) == set(r["cnn"]["folds"])
        for c in curves.values():
            assert len(c["loss"]) == len(c["train_acc"]) == RES["config"]["cnn"]["epochs"]


def test_readme_and_notes_quote_the_committed_numbers():
    readme = (ROOT / "README.md").read_text()
    notes = (ROOT / "docs" / "day3-notes.md").read_text()
    for proto in RES["protocols"]:
        for name in MODELS:
            p = RES["protocols"][proto][name]["pooled"]
            for v in (p["accuracy"], p["macro_f1"]):
                assert f"{100 * v:.1f} %" in readme, (proto, name)
                assert f"{100 * v:.1f} %" in notes, (proto, name)
    main = RES["protocols"]["leave_load_and_size_out"]
    for name in MODELS:
        rec = " / ".join(f"{100 * main[name]['pooled']['recall'][k]:.1f}" for k in ("normal", "inner", "ball", "outer"))
        assert rec.replace("100.0", "100") in readme.replace("\n", " "), name
        acc = " / ".join(f"{100 * main[name]['breakdown']['per_size_fault_accuracy'][s]:.1f}" for s in ("007", "014", "021"))
        assert acc in readme.replace("\n", " "), name
    cm = main["cnn"]["pooled"]["confusion"]
    for lab, row in zip(main["cnn"]["pooled"]["labels"], cm):
        assert f"| {lab} | " + " | ".join(map(str, row)) + " |" in readme
