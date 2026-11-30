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


# Day 2 set: normal baseline + inner race / ball / outer race (@6:00) faults of all three
# 12k drive-end fault sizes (0.007", 0.014", 0.021") at all four motor loads (0-3 hp):
# 4 + 3 x 3 x 4 = 40 recordings. Holding out a load and/or a fault size (= a different
# seeded bearing) gives a much more honest test than splitting windows of one recording.
# File numbers from the CWRU "Normal Baseline Data" and "12k Drive End Bearing Fault Data"
# pages (checked 2026-11-30). Normal_1/Normal_2 (98/99.mat) carry no RPM variable, so
# their nominal speed is used.
_LOAD_RPM = (1797, 1772, 1750, 1730)
_FAULT_IDS = {  # (label, size) -> file ids for loads 0..3
    ("inner", 0.007): (105, 106, 107, 108),
    ("ball", 0.007): (118, 119, 120, 121),
    ("outer", 0.007): (130, 131, 132, 133),
    ("inner", 0.014): (169, 170, 171, 172),
    ("ball", 0.014): (185, 186, 187, 188),
    ("outer", 0.014): (197, 198, 199, 200),
    ("inner", 0.021): (209, 210, 211, 212),
    ("ball", 0.021): (222, 223, 224, 225),
    ("outer", 0.021): (234, 235, 236, 237),
}
_PREFIX = {"inner": "IR", "ball": "B", "outer": "OR"}


def _fault_name(label: str, size: float, load: int) -> str:
    return f"{_PREFIX[label]}{round(size * 1000):03d}{'@6' if label == 'outer' else ''}_{load}"


DAY2_FILES: tuple[CwruFile, ...] = tuple(
    [CwruFile(97 + k, "normal", f"Normal_{k}", 0.0, k, _LOAD_RPM[k], 48_000) for k in range(4)]
    + [
        CwruFile(fid, label, _fault_name(label, size, k), size, k, _LOAD_RPM[k], 12_000)
        for (label, size), ids in _FAULT_IDS.items()
        for k, fid in enumerate(ids)
    ]
)

FILE_SETS: dict[str, tuple[CwruFile, ...]] = {"day1": DAY1_FILES, "day2": DAY2_FILES}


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


def _pick(mat: dict, suffix: str, file_id: int | None = None) -> np.ndarray | None:
    """CWRU keys look like 'X097_DE_time'; the numeric prefix doesn't always match the file id.

    Some files hold more than one recording: 99.mat (Normal_2) contains both X098_* (a copy
    of Normal_1) and X099_*. A key whose number equals ``file_id`` therefore wins; otherwise
    the first matching key is used.
    """
    matches = [k for k in mat if re.fullmatch(r"X\d+_?" + suffix, k)]
    if not matches:
        return None
    if file_id is not None:
        own = [k for k in matches if int(re.match(r"X(\d+)", k).group(1)) == file_id]
        if own:
            matches = own
    return np.asarray(mat[matches[0]], dtype=float).ravel()


def load_mat(path: str | Path, meta: CwruFile, target_fs: int | None = None) -> Recording:
    """Load one CWRU .mat file; optionally resample (polyphase, anti-aliased) to ``target_fs``."""
    mat = loadmat(str(path))
    de = _pick(mat, "DE_time", meta.file_id)
    if de is None:
        raise KeyError(f"no *_DE_time channel in {path}: keys={sorted(k for k in mat if not k.startswith('__'))}")
    fe = _pick(mat, "FE_time", meta.file_id)
    rpm_arr = _pick(mat, "RPM", meta.file_id)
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
    return load_files(DAY1_FILES, data_dir, target_fs)


def load_files(
    files: tuple[CwruFile, ...] | list[CwruFile],
    data_dir: str | Path = DEFAULT_DATA_DIR,
    target_fs: int | None = 12_000,
) -> list[Recording]:
    """Load a list of catalog entries from ``data_dir`` (all resampled to ``target_fs``)."""
    data_dir = Path(data_dir)
    out = []
    for f in files:
        p = data_dir / f.filename
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python scripts/download_cwru.py` first")
        out.append(load_mat(p, f, target_fs=target_fs))
    return out
