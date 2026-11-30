"""Baselines, classic scikit-learn models and metrics for the 4-class fault problem."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import FEATURE_NAMES, LABELS


def _select(names: tuple[str, ...], feature_names: tuple[str, ...] = FEATURE_NAMES):
    return ColumnTransformer([("sel", "passthrough", [feature_names.index(n) for n in names])])


def make_models(seed: int = 0) -> dict[str, object]:
    """Name -> unfitted estimator. The first two are baselines.

    Normal has 4 recordings vs 12 per fault class, so the learned models use
    ``class_weight="balanced"``; metrics are reported per class and macro-averaged.
    """
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "nearest_centroid_rms_kurtosis": Pipeline(
            [("sel", _select(("rms", "kurtosis"))), ("scale", StandardScaler()), ("nc", NearestCentroid())]
        ),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1
        ),
    }


BASELINES = ("majority_class", "nearest_centroid_rms_kurtosis")


def evaluate(y_true, y_pred, labels: tuple[str, ...] = LABELS) -> dict:
    """Accuracy, macro-F1, per-class recall and confusion matrix (rows = true, cols = pred)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rec = recall_score(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    return {
        "n": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "recall": {lab: float(r) for lab, r in zip(labels, rec)},
        "confusion": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
        "labels": list(labels),
    }


def fit_predict(model, X_train, y_train, X_test):
    m = clone(model)
    m.fit(X_train, y_train)
    return m, m.predict(X_test)
