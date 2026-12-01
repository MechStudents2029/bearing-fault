"""Tiny synthetic tests for the Day 3 CNN (skipped when PyTorch is not installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bearing_fault.cnn import BearingCNN, CNNConfig, fit_cnn, n_parameters, predict, standardise  # noqa: E402

TINY = CNNConfig(epochs=8, batch_size=16, width=4, first_kernel=16, first_stride=4, threads=1)


def test_forward_shape_and_parameter_count():
    m = BearingCNN(4, CNNConfig())
    out = m(torch.zeros(3, 4096))
    assert out.shape == (3, 4)
    # conv weights (no bias) + BN affine + linear, for the default width 16
    expected = (1 * 16 * 64 + 2 * 16) + (16 * 32 * 3 + 2 * 32) + (32 * 64 * 3 + 2 * 64) + (64 * 64 * 3 + 2 * 64) + (64 * 4 + 4)
    assert n_parameters(m) == expected == 21604


def test_forward_accepts_other_window_lengths():
    m = BearingCNN(4, CNNConfig())
    assert m(torch.zeros(2, 2048)).shape == (2, 4)  # global average pool -> length-agnostic


def test_standardise_is_per_window_and_scale_invariant():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 256)) * np.arange(1, 6)[:, None] + 3.0
    z = standardise(x)
    assert np.allclose(z.mean(axis=1), 0, atol=1e-5)
    assert np.allclose(z.std(axis=1), 1, atol=1e-4)
    assert np.allclose(standardise(10 * x), z, atol=1e-5)


def _toy(n_per=24, length=512, seed=0):
    """Class 0: noise; class 1: noise + periodic impulses every 64 samples."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((2 * n_per, length)).astype(np.float32)
    X[n_per:, ::64] += 8.0
    y = np.array(["normal"] * n_per + ["inner"] * n_per)
    return X, y


def test_cnn_learns_impulsive_vs_gaussian():
    X, y = _toy()
    cfg = CNNConfig(**{**TINY.to_dict(), "epochs": 12, "lr": 1e-2})
    fit = fit_cnn(X, y, cfg, seed=0, classes=("normal", "inner"))
    Xt, yt = _toy(seed=1)
    assert np.mean(predict(fit, Xt) == yt) >= 0.9
    assert fit.loss_curve[-1] < fit.loss_curve[0]
    assert len(fit.loss_curve) == len(fit.train_acc_curve) == cfg.epochs


def test_training_is_deterministic_for_a_seed():
    X, y = _toy(n_per=8)
    cfg = CNNConfig(**{**TINY.to_dict(), "epochs": 2})
    a = fit_cnn(X, y, cfg, seed=3)
    b = fit_cnn(X, y, cfg, seed=3)
    assert a.loss_curve == b.loss_curve
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(pa, pb)


def test_predict_returns_string_labels_from_classes():
    X, y = _toy(n_per=4)
    fit = fit_cnn(X, y, CNNConfig(**{**TINY.to_dict(), "epochs": 1}), seed=0)
    pred = predict(fit, X)
    assert pred.shape == (8,) and set(pred) <= {"normal", "inner", "ball", "outer"}


def test_global_normalisation_keeps_relative_level_and_reuses_training_scale():
    from bearing_fault.cnn import global_scale, normalise

    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 256)).astype(np.float32) * np.array([1, 1, 4, 4], dtype=np.float32)[:, None]
    s = global_scale(x)
    z = normalise(x, "global", s)
    assert np.allclose(z.mean(axis=1), 0, atol=1e-5)
    assert z[2:].std() > 3 * z[:2].std()  # louder windows stay louder
    X, y = _toy(n_per=4)
    fit = fit_cnn(X, y, CNNConfig(**{**TINY.to_dict(), "epochs": 1, "normalise": "global"}), seed=0)
    assert fit.normalise == "global" and np.isclose(fit.scale, global_scale(X))
    with pytest.raises(ValueError):
        normalise(x, "nope")
