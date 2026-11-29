"""CWRU Bearing Data Center file catalog and .mat loader.

Source: Case Western Reserve University Bearing Data Center,
https://engineering.case.edu/bearingdatacenter (12k drive-end fault data + normal baseline).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

BASE_URL = "https://engineering.case.edu/sites/default/files"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class CwruFile:
    file_id: int
    label: str  # normal | inner | ball | outer
    name: str  # CWRU naming, e.g. IR007_0
    fault_diameter_in: float
    load_hp: int
    approx_rpm: int
    fs: int  # sampling rate of the drive-end channel (Hz)

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.file_id}.mat"

    @property
    def filename(self) -> str:
        return f"{self.file_id}.mat"


# Day 1 subset: 0 hp load (~1797 rpm), 0.007" faults, drive-end accelerometer.
# File numbers taken from the CWRU "Normal Baseline Data" and
# "12k Drive End Bearing Fault Data" pages.
# NOTE: the normal baseline files are sampled at 48 kHz, not 12 kHz. Checked on 97.mat:
# with fs=48k the shaft line lands at 29.9 Hz (file RPM 1796 -> 29.93 Hz) and the record
# is ~5.1 s; with fs=12k it would land at a meaningless ~40 Hz. load_day1() resamples
# everything to 12 kHz so all classes share one sampling rate.
DAY1_FILES: tuple[CwruFile, ...] = (
    CwruFile(97, "normal", "Normal_0", 0.0, 0, 1797, 48_000),
    CwruFile(105, "inner", "IR007_0", 0.007, 0, 1797, 12_000),
    CwruFile(118, "ball", "B007_0", 0.007, 0, 1797, 12_000),
    CwruFile(130, "outer", "OR007@6_0", 0.007, 0, 1797, 12_000),
)


@dataclass
class Recording:
    meta: CwruFile
    de: np.ndarray  # drive-end accelerometer (g)
    fe: np.ndarray | None  # fan-end accelerometer (g), if present
    rpm: float | None  # measured RPM stored in the file, if present
    fs: float = 0.0  # sampling rate of ``de``/``fe`` after any resampling

    def __post_init__(self) -> None:
        if not self.fs:
            self.fs = float(self.meta.fs)

    @property
    def shaft_hz(self) -> float:
        return (self.rpm if self.rpm else self.meta.approx_rpm) / 60.0


def _pick(mat: dict, suffix: str) -> np.ndarray | None:
    """CWRU keys look like 'X097_DE_time'; the numeric prefix doesn't always match the file id."""
    for k, v in mat.items():
        if re.fullmatch(r"X\d+_?" + suffix, k):
            return np.asarray(v, dtype=float).ravel()
    return None


def load_mat(path: str | Path, meta: CwruFile, target_fs: int | None = None) -> Recording:
    """Load one CWRU .mat file; optionally resample (polyphase, anti-aliased) to ``target_fs``."""
    mat = loadmat(str(path))
    de = _pick(mat, "DE_time")
    if de is None:
        raise KeyError(f"no *_DE_time channel in {path}: keys={sorted(k for k in mat if not k.startswith('__'))}")
    fe = _pick(mat, "FE_time")
    rpm_arr = _pick(mat, "RPM")
    rpm = float(rpm_arr[0]) if rpm_arr is not None and rpm_arr.size else None
    fs = meta.fs
    if target_fs is not None and target_fs != fs:
        from math import gcd

        g = gcd(int(target_fs), int(fs))
        up, down = int(target_fs) // g, int(fs) // g
        de = resample_poly(de, up, down)
        fe = resample_poly(fe, up, down) if fe is not None else None
        fs = target_fs
    return Recording(meta=meta, de=de, fe=fe, rpm=rpm, fs=float(fs))


def load_day1(data_dir: str | Path = DEFAULT_DATA_DIR, target_fs: int | None = 12_000) -> list[Recording]:
    data_dir = Path(data_dir)
    out = []
    for f in DAY1_FILES:
        p = data_dir / f.filename
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python scripts/download_cwru.py` first")
        out.append(load_mat(p, f, target_fs=target_fs))
    return out
