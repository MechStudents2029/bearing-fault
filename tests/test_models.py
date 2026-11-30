"""Baselines, models and metrics."""

import importlib.util
from pathlib import Path

import numpy as np

from bearing_fault.dataset import LABELS, build_feature_table, leave_one_load_out
from bearing_fault.models import BASELINES, evaluate, fit_predict, make_models

from test_dataset import synthetic_set


def test_evaluate_known_confusion():
    y = ["normal", "normal", "inner", "ball", "outer", "outer"]
    p = ["normal", "inner", "inner", "outer", "outer", "outer"]
    m = evaluate(y, p)
    assert m["n"] == 6
    assert m["accuracy"] == 4 / 6
    assert m["recall"] == {"normal": 0.5, "inner": 1.0, "ball": 0.0, "outer": 1.0}
    assert m["confusion"] == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]]
    # macro-F1 by hand: normal 2/3, inner 2/3, ball 0, outer 0.8
    assert abs(m["macro_f1"] - (2 / 3 + 2 / 3 + 0 + 0.8) / 4) < 1e-12
    assert m["labels"] == list(LABELS)


def test_make_models_has_baselines_and_learned_models():
    models = make_models()
    assert set(BASELINES) <= set(models)
    assert {"logistic_regression", "random_forest"} <= set(models)


def test_majority_baseline_predicts_one_class():
    t = build_feature_table(synthetic_set(), length=4096)
    _, pred = fit_predict(make_models()["majority_class"], t.X, t.y, t.X)
    assert len(set(pred)) == 1


def test_models_separate_synthetic_faults_on_held_out_load():
    # synthetic impulse trains at BPFI / BPFO / 2xBSF vs noise: trivially separable via the
    # envelope band energies, so a learned model must get the held-out load right
    t = build_feature_table(synthetic_set(), length=4096)
    for load, tr, te in leave_one_load_out(t):
        for name in ("random_forest", "logistic_regression"):
            _, pred = fit_predict(make_models()[name], t.X[tr], t.y[tr], t.X[te])
            assert evaluate(t.y[te], pred)["accuracy"] >= 0.9, (name, load)


def test_fit_predict_does_not_mutate_template():
    model = make_models()["random_forest"]
    t = build_feature_table(synthetic_set(), length=4096)
    fit_predict(model, t.X, t.y, t.X)
    assert not hasattr(model, "estimators_")


def _load_script():
    p = Path(__file__).resolve().parents[1] / "scripts" / "train_classic.py"
    spec = importlib.util.spec_from_file_location("train_classic", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_script_protocol_runner_on_synthetic_data():
    mod = _load_script()
    t = build_feature_table(synthetic_set(), length=4096)
    res = mod.run_protocol(t, make_models(), leave_one_load_out, seed=0, importance=True)
    perm = res.pop("_rf_permutation_importance")
    assert set(perm) == set(t.feature_names)
    assert set(res["random_forest"]["folds"]) == {"0hp", "1hp"}
    assert res["random_forest"]["pooled"]["n"] == len(t)
    assert 0.0 <= res["majority_class"]["pooled"]["accuracy"] <= 0.5
    assert mod.fold_key((2, 0.014)) == "2hp_014"
