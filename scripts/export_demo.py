"""Export real CWRU windows + out-of-fold random-forest predictions for the browser demo.

What the demo gets, and where every number comes from:

* ``samples``: real drive-end windows (4096 samples, 12 kHz, float32) cut exactly as
  ``build_feature_table`` cuts them, for a subset of recordings (all four classes, all
  three fault sizes, motor loads 0 hp and 2 hp; two windows per recording).
* ``features``: the 9 Day 2 features, computed here by the Python pipeline. The browser
  recomputes them from ``samples`` and shows both (tests check they agree).
* ``predictions``: PRECOMPUTED, not run in the browser. For each window, the class and
  class probabilities from the Day 2 random forest (seed 0) trained in the
  leave-one-load-and-one-fault-size-out fold(s) that held this window's recording out,
  i.e. the forest never saw this bearing or this load. Normal recordings are tested in
  three folds (one per held-out fault size), so they carry three predictions.
* ``recording_accuracy``: share of *all* windows of that recording the out-of-fold forest
  got right, so cherry-picked windows can't hide how a recording really scores.
* ``metrics``: copied from the committed docs/day2-results.json, and the refit here is
  checked to reproduce its pooled confusion matrix exactly before anything is written.

Usage: python scripts/download_cwru.py && python scripts/export_demo.py
Writes web/public/demo-data.json and web/test/fixture.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bearing_fault import features as F  # noqa: E402
from bearing_fault.data import DAY2_FILES, DEFAULT_DATA_DIR, load_files  # noqa: E402
from bearing_fault.dataset import (  # noqa: E402
    DEFAULT_BAND,
    DEFAULT_WINDOW,
    FEATURE_NAMES,
    LABELS,
    build_feature_table,
    leave_load_and_size_out,
)
from bearing_fault.models import evaluate, make_models  # noqa: E402

DEMO_LOADS = (0, 2)
WINDOWS_PER_RECORDING = 2
FIXTURE_ENV_BINS = 400  # envelope spectrum up to ~1.17 kHz is plenty for the defect lines


def b64_f32(x: np.ndarray) -> str:
    return base64.b64encode(np.asarray(x, dtype="<f4").tobytes()).decode("ascii")


def filter_spec(fs: float, band: tuple[float, float]) -> dict:
    """Exactly the filter features.envelope() applies, plus what sosfiltfilt needs."""
    sos = sps.butter(4, list(band), btype="bandpass", fs=fs, output="sos")
    ntaps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return {
        "order": 4,
        "band_hz": list(band),
        "sos": sos.tolist(),
        "zi": sps.sosfilt_zi(sos).tolist(),
        "padlen": 3 * ntaps,
        "padtype": "odd",
    }


def out_of_fold(table, seed: int):
    """Per-window list of (fold, pred, proba) from every fold that tested the window."""
    rf = make_models(seed)["random_forest"]
    per_window: list[list[dict]] = [[] for _ in range(len(table))]
    pooled_true, pooled_pred = [], []
    for (load, size), tr, te in leave_load_and_size_out(table):
        m = rf.__class__(**rf.get_params()).fit(table.X[tr], table.y[tr])
        proba = m.predict_proba(table.X[te])
        pred = m.predict(table.X[te])
        order = [list(m.classes_).index(lab) for lab in LABELS]
        fold = f"{load}hp_{round(size * 1000):03d}"
        for i, p, pr in zip(te, pred, proba):
            per_window[i].append(
                {
                    "fold": fold,
                    "held_out_load_hp": load,
                    "held_out_fault_size_in": size,
                    "pred": str(p),
                    "proba": [round(float(pr[j]), 4) for j in order],
                }
            )
        pooled_true += table.y[te].tolist()
        pooled_pred += pred.tolist()
    return per_window, evaluate(pooled_true, pooled_pred)


def pick_windows(preds: list[list[dict]], y: str, n: int) -> list[int]:
    """First window, then the first misclassified one (if any), else the middle one."""
    picks = [0]
    wrong = [k for k, ps in enumerate(preds) if any(p["pred"] != y for p in ps) and k not in picks]
    picks.append(wrong[0] if wrong else len(preds) // 2)
    return picks[:n]


def run(data_dir: Path, seed: int) -> tuple[dict, dict]:
    recs = load_files(DAY2_FILES, data_dir)
    table = build_feature_table(recs, length=DEFAULT_WINDOW, band=DEFAULT_BAND)
    per_window, pooled = out_of_fold(table, seed)

    committed = json.loads((ROOT / "docs" / "day2-results.json").read_text())
    ref = committed["protocols"]["leave_load_and_size_out"]["random_forest"]["pooled"]
    if pooled["confusion"] != ref["confusion"]:
        raise SystemExit(f"refit does not reproduce docs/day2-results.json: {pooled['confusion']} vs {ref['confusion']}")

    fs = 12000.0
    recordings, windows = [], []
    for r in recs:
        if r.meta.load_hp not in DEMO_LOADS:
            continue
        idx = np.flatnonzero(table.file_id == r.meta.file_id)
        frames = F.segment(r.de, DEFAULT_WINDOW)
        assert frames.shape[0] == idx.size
        preds = [per_window[i] for i in idx]
        correct = [p["pred"] == r.meta.label for ps in preds for p in ps]
        rec_id = f"{r.meta.file_id}"
        recordings.append(
            {
                "id": rec_id,
                "file": r.meta.filename,
                "name": r.meta.name,
                "label": r.meta.label,
                "fault_size_in": r.meta.fault_diameter_in,
                "load_hp": r.meta.load_hp,
                "rpm": round(r.shaft_hz * 60.0, 3),
                "shaft_hz": r.shaft_hz,
                "native_fs_hz": r.meta.fs,
                "n_windows": int(idx.size),
                "recording_accuracy": float(np.mean(correct)),
                "n_predictions": len(correct),
                "n_correct": int(np.sum(correct)),
            }
        )
        for k in pick_windows(preds, r.meta.label, WINDOWS_PER_RECORDING):
            row = table.X[idx[k]]
            windows.append(
                {
                    "recording": rec_id,
                    "window_index": int(k),
                    "start_sample": int(k * DEFAULT_WINDOW),
                    "samples_f32_b64": b64_f32(frames[k]),
                    "features": {n: float(v) for n, v in zip(FEATURE_NAMES, row)},
                    "predictions": preds[k],
                }
            )

    rf_ref = committed["protocols"]["leave_load_and_size_out"]["random_forest"]
    data = {
        "generated_by": "python scripts/export_demo.py",
        "fs_hz": fs,
        "window_samples": DEFAULT_WINDOW,
        "labels": list(LABELS),
        "feature_names": list(FEATURE_NAMES),
        "bearing": {
            "name": "SKF 6205-2RS JEM (CWRU drive end)",
            "n_balls": F.CWRU_DRIVE_END.n_balls,
            "ball_diameter_in": F.CWRU_DRIVE_END.ball_diameter,
            "pitch_diameter_in": F.CWRU_DRIVE_END.pitch_diameter,
            "contact_angle_deg": F.CWRU_DRIVE_END.contact_angle_deg,
        },
        "band_energy": {"half_width_hz": 2.0, "harmonics": 3, "normalize": True},
        "filter": filter_spec(fs, DEFAULT_BAND),
        "model": {
            "kind": "random_forest",
            "params": "300 trees, min_samples_leaf=2, class_weight=balanced, seed 0",
            "protocol": "leave_load_and_size_out",
            "inference": "precomputed out-of-fold in Python (not run in the browser)",
        },
        "metrics": {
            "source": "docs/day2-results.json",
            "protocol": "leave_load_and_size_out",
            "random_forest_pooled": rf_ref["pooled"],
            "random_forest_fold_min_accuracy": rf_ref["fold_min"]["accuracy"],
            "n_windows_total": committed["n_windows"],
            "n_recordings_total": committed["n_recordings"],
        },
        "recordings": recordings,
        "windows": windows,
    }

    # Reference spectra for the JS unit tests: one real inner-race window.
    w0 = next(w for w in windows if w["recording"] == "105")
    x = np.frombuffer(base64.b64decode(w0["samples_f32_b64"]), dtype="<f4").astype(float)
    rec105 = next(r for r in recordings if r["id"] == "105")
    f_fft, a_fft = F.fft_spectrum(x, fs)
    f_env, a_env = F.envelope_spectrum(x, fs, band=DEFAULT_BAND)
    env = F.envelope(x, fs=fs, band=DEFAULT_BAND)
    fixture = {
        "generated_by": "python scripts/export_demo.py",
        "recording": "105",
        "fs_hz": fs,
        "shaft_hz": rec105["shaft_hz"],
        "samples_f32_b64": w0["samples_f32_b64"],
        "fft_amp": a_fft.tolist(),
        "envelope_head": env[:256].tolist(),
        "envelope_spectrum_amp": a_env[:FIXTURE_ENV_BINS].tolist(),
        "features": F.extract_features(x, fs, rec105["shaft_hz"], band=DEFAULT_BAND),
        "defect_frequencies": F.defect_frequencies(F.CWRU_DRIVE_END, rec105["shaft_hz"]),
        "filter": data["filter"],
    }
    assert f_fft.size == a_fft.size and f_env.size == a_env.size
    return data, fixture


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data, fixture = run(args.data_dir, args.seed)
    out = ROOT / "web" / "public" / "demo-data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    fx = ROOT / "web" / "test" / "fixture.json"
    fx.parent.mkdir(parents=True, exist_ok=True)
    fx.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    n_wrong = sum(any(p["pred"] != next(r["label"] for r in data["recordings"] if r["id"] == w["recording"]) for p in w["predictions"]) for w in data["windows"])
    print(f"{len(data['recordings'])} recordings, {len(data['windows'])} windows ({n_wrong} with a wrong prediction) -> {out} ({out.stat().st_size / 1e3:.0f} kB)")
    print(f"fixture -> {fx} ({fx.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
