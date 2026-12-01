"""Feature-matrix pipeline and leakage-free splits, on small synthetic recordings."""

import numpy as np
import pytest

from bearing_fault import features as F
from bearing_fault.data import CwruFile, Recording
from bearing_fault.dataset import (
    FEATURE_NAMES,
    build_feature_table,
    leave_load_and_size_out,
    leave_one_load_out,
    random_window_split,
    window_features,
)

FS = 12_000
SHAFT = 1797 / 60


def impulse_train(rate_hz, n, fs=FS, f_res=3000.0, seed=0, noise=0.05):
    """Decaying 3 kHz ringing re-excited at ``rate_hz`` plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = noise * rng.standard_normal(n)
    if rate_hz:
        h_t = np.arange(int(0.004 * fs)) / fs
        h = np.exp(-h_t / 0.0008) * np.sin(2 * np.pi * f_res * h_t)
        for t0 in np.arange(0, t[-1], 1 / rate_hz):
            i = int(t0 * fs)
            seg = h[: n - i]
            x[i : i + seg.size] += seg
    return x


def make_rec(fid, label, size, load, n=4 * 4096, seed=0):
    df = F.defect_frequencies(F.CWRU_DRIVE_END, SHAFT)
    rate = {"normal": 0, "inner": df["BPFI"], "outer": df["BPFO"], "ball": 2 * df["BSF"]}[label]
    meta = CwruFile(fid, label, f"{label}_{load}", size, load, 1797, FS)
    return Recording(meta=meta, de=impulse_train(rate, n, seed=seed), fe=None, rpm=1797.0)


def synthetic_set():
    recs, fid = [], 1
    for load in range(2):
        recs.append(make_rec(fid, "normal", 0.0, load, seed=fid))
        fid += 1
        for label in ("inner", "ball", "outer"):
            for size in (0.007, 0.021):
                recs.append(make_rec(fid, label, size, load, seed=fid))
                fid += 1
    return recs


def test_window_features_rows_match_extract_features():
    x = impulse_train(100.0, 3 * 4096 + 100)
    X = window_features(x, FS, SHAFT, length=4096)
    assert X.shape == (3, len(FEATURE_NAMES))  # trailing 100 samples dropped
    d = F.extract_features(x[4096:8192], FS, SHAFT, band=(2000.0, 5000.0))
    np.testing.assert_allclose(X[1], [d[k] for k in FEATURE_NAMES])


def test_window_features_short_signal_gives_empty_matrix():
    X = window_features(np.zeros(100), FS, SHAFT, length=4096)
    assert X.shape == (0, len(FEATURE_NAMES))


def test_feature_table_keeps_recording_metadata():
    recs = synthetic_set()
    t = build_feature_table(recs, length=4096)
    assert len(t) == 4 * len(recs) and t.X.shape == (len(t), len(FEATURE_NAMES))
    assert np.all(np.isfinite(t.X))
    for r in recs:
        m = t.file_id == r.meta.file_id
        assert m.sum() == 4
        assert set(t.y[m]) == {r.meta.label}
        assert set(t.load_hp[m]) == {r.meta.load_hp}
        assert set(t.fault_size[m]) == {r.meta.fault_diameter_in}
    # the synthetic inner-race windows really do carry BPFI energy
    assert t.column("env_bpfi")[t.y == "inner"].min() > t.column("env_bpfi")[t.y == "normal"].max()


def test_leave_one_load_out_never_shares_recordings_or_loads():
    t = build_feature_table(synthetic_set(), length=4096)
    folds = list(leave_one_load_out(t))
    assert [f[0] for f in folds] == [0, 1]
    for load, tr, te in folds:
        assert set(t.load_hp[te]) == {load} and load not in set(t.load_hp[tr])
        assert not set(t.file_id[tr]) & set(t.file_id[te])
        assert tr.size + te.size == len(t)


def test_leave_load_and_size_out_holds_out_bearing_and_load():
    t = build_feature_table(synthetic_set(), length=4096)
    folds = list(leave_load_and_size_out(t))
    assert [k for k, _, _ in folds] == [(0, 0.007), (0, 0.021), (1, 0.007), (1, 0.021)]
    for (load, size), tr, te in folds:
        assert not set(t.file_id[tr]) & set(t.file_id[te])
        assert load not in set(t.load_hp[tr])
        assert set(t.load_hp[te]) == {load}
        fault_tr = t.y[tr] != "normal"
        assert not np.any(np.isclose(t.fault_size[tr][fault_tr], size))
        assert set(t.y[te]) == {"normal", "inner", "ball", "outer"}
        assert set(t.y[tr]) == {"normal", "inner", "ball", "outer"}


def test_random_window_split_is_leaky_by_construction():
    t = build_feature_table(synthetic_set(), length=4096)
    tr, te = random_window_split(t, test_size=0.25, seed=0)
    assert not set(tr) & set(te) and tr.size + te.size == len(t)
    # same recordings on both sides: exactly the leakage the other splits avoid
    assert set(t.file_id[tr]) & set(t.file_id[te])


@pytest.mark.parametrize("hop", [None, 2048])
def test_hop_controls_window_count(hop):
    x = impulse_train(100.0, 4 * 4096)
    n = window_features(x, FS, SHAFT, length=4096, hop=hop).shape[0]
    assert n == (4 if hop is None else 7)


def test_window_table_matches_feature_table_and_splits():
    from bearing_fault.dataset import build_window_table

    recs = [
        make_rec(1, "normal", 0.0, 0),
        make_rec(2, "inner", 0.007, 0),
        make_rec(3, "inner", 0.014, 1),
        make_rec(4, "normal", 0.0, 1),
    ]
    feat = build_feature_table(recs)
    win = build_window_table(recs)
    assert win.X.shape == (len(feat), 4096)
    assert np.array_equal(win.y, feat.y) and np.array_equal(win.file_id, feat.file_id)
    assert np.allclose(win.X[1], recs[0].de[4096:8192])
    for (ka, tra, tea), (kb, trb, teb) in zip(leave_load_and_size_out(win), leave_load_and_size_out(feat)):
        assert ka == kb and np.array_equal(tra, trb) and np.array_equal(tea, teb)
    dense = build_window_table(recs, hop=2048)
    assert len(dense) == 4 * 7  # (16384 - 4096) / 2048 + 1 windows per recording
