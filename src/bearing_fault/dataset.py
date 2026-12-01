"""Segment recordings into windows and turn each window into a feature row.

Every row keeps the id of the recording it came from and that recording's motor load, so
evaluation can split by recording / load instead of by window (windows from one recording
are strongly correlated; mixing them across train and test inflates scores).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import features as F
from .data import Recording

LABELS: tuple[str, ...] = ("normal", "inner", "ball", "outer")

# Column order of the feature matrix (matches features.extract_features).
FEATURE_NAMES: tuple[str, ...] = (
    "rms",
    "peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "env_ftf",
    "env_bpfo",
    "env_bpfi",
    "env_bsf",
)

DEFAULT_WINDOW = 4096  # 0.34 s at 12 kHz -> 2.93 Hz FFT bins, so each +/-2 Hz band holds >= 1 bin
DEFAULT_BAND = (2000.0, 5000.0)  # envelope band-pass, same as Day 1


@dataclass
class FeatureTable:
    X: np.ndarray  # (n_windows, n_features)
    y: np.ndarray  # (n_windows,) string labels
    file_id: np.ndarray  # (n_windows,) CWRU file number each window came from
    load_hp: np.ndarray  # (n_windows,) motor load of that recording
    fault_size: np.ndarray  # (n_windows,) fault diameter in inches (0.0 for normal)
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __len__(self) -> int:
        return int(self.y.size)

    def column(self, name: str) -> np.ndarray:
        return self.X[:, self.feature_names.index(name)]


def window_features(
    x: np.ndarray,
    fs: float,
    shaft_hz: float,
    length: int = DEFAULT_WINDOW,
    hop: int | None = None,
    band: tuple[float, float] | None = DEFAULT_BAND,
) -> np.ndarray:
    """Feature matrix (n_windows, len(FEATURE_NAMES)) for one signal."""
    frames = F.segment(x, length, hop)
    rows = []
    for fr in frames:
        d = F.extract_features(fr, fs, shaft_hz, band=band)
        rows.append([d[k] for k in FEATURE_NAMES])
    return np.asarray(rows, dtype=float).reshape(len(rows), len(FEATURE_NAMES))


def build_feature_table(
    recordings: list[Recording],
    length: int = DEFAULT_WINDOW,
    hop: int | None = None,
    band: tuple[float, float] | None = DEFAULT_BAND,
) -> FeatureTable:
    """Non-overlapping (by default) windows from every recording -> one FeatureTable."""
    Xs, ys, ids, loads, sizes = [], [], [], [], []
    for r in recordings:
        Xr = window_features(r.de, r.fs, r.shaft_hz, length=length, hop=hop, band=band)
        n = Xr.shape[0]
        Xs.append(Xr)
        ys += [r.meta.label] * n
        ids += [r.meta.file_id] * n
        loads += [r.meta.load_hp] * n
        sizes += [r.meta.fault_diameter_in] * n
    X = np.vstack(Xs) if Xs else np.empty((0, len(FEATURE_NAMES)))
    return FeatureTable(
        X=X,
        y=np.asarray(ys),
        file_id=np.asarray(ids),
        load_hp=np.asarray(loads, dtype=int),
        fault_size=np.asarray(sizes, dtype=float),
    )


def leave_one_load_out(table: FeatureTable):
    """Yield ``(held_out_load, train_idx, test_idx)``: train on three loads, test on the fourth.

    Every recording is entirely in train or entirely in test, so no window of a test
    recording (or any recording at the test load) is seen during training.
    """
    for load in sorted(set(table.load_hp.tolist())):
        test = np.flatnonzero(table.load_hp == load)
        train = np.flatnonzero(table.load_hp != load)
        yield int(load), train, test


def leave_load_and_size_out(table: FeatureTable):
    """Yield ``((load, size), train_idx, test_idx)`` holding out one load AND one fault size.

    Test = fault recordings of that size at that load + the normal recording at that load.
    Train = fault recordings of the *other* sizes at the *other* loads + the other normal
    recordings. A fault size is a different seeded bearing, so the model is tested on a
    bearing and an operating condition it has never seen. Windows that match neither side
    (e.g. the held-out size at a training load) are unused in that fold.
    """
    is_normal = table.y == "normal"
    sizes = sorted(set(table.fault_size[~is_normal].tolist()))
    for load in sorted(set(table.load_hp.tolist())):
        for size in sizes:
            at_load = table.load_hp == load
            at_size = np.isclose(table.fault_size, size)
            test = np.flatnonzero(at_load & (at_size | is_normal))
            train = np.flatnonzero(~at_load & (~at_size | is_normal))
            yield (int(load), float(size)), train, test


def random_window_split(table: FeatureTable, test_size: float = 0.25, seed: int = 0):
    """Stratified random split over windows. OPTIMISTIC / LEAKY: windows of the same
    recording land on both sides. Reported only to show how much it inflates scores."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(table))
    return train_test_split(idx, test_size=test_size, random_state=seed, stratify=table.y)


@dataclass
class WindowTable:
    """Raw signal windows (no features) with the same per-window metadata as FeatureTable.

    The split functions above only read ``y``, ``load_hp`` and ``fault_size``, so they work
    on a WindowTable unchanged: the CNN sees exactly the same leakage-free folds.
    """

    X: np.ndarray  # (n_windows, length) raw drive-end samples
    y: np.ndarray
    file_id: np.ndarray
    load_hp: np.ndarray
    fault_size: np.ndarray

    def __len__(self) -> int:
        return int(self.y.size)


def build_window_table(
    recordings: list[Recording], length: int = DEFAULT_WINDOW, hop: int | None = None
) -> WindowTable:
    """Windows of ``length`` samples every ``hop`` samples (default: non-overlapping).

    With ``hop=None`` the windows are exactly the ones ``build_feature_table`` featurises,
    in the same order, so CNN and feature-model predictions line up window for window.
    """
    Xs, ys, ids, loads, sizes = [], [], [], [], []
    for r in recordings:
        frames = F.segment(r.de, length, hop)
        n = frames.shape[0]
        Xs.append(np.asarray(frames, dtype=np.float32).reshape(n, length))
        ys += [r.meta.label] * n
        ids += [r.meta.file_id] * n
        loads += [r.meta.load_hp] * n
        sizes += [r.meta.fault_diameter_in] * n
    X = np.vstack(Xs) if Xs else np.empty((0, length), dtype=np.float32)
    return WindowTable(
        X=X,
        y=np.asarray(ys),
        file_id=np.asarray(ids),
        load_hp=np.asarray(loads, dtype=int),
        fault_size=np.asarray(sizes, dtype=float),
    )
