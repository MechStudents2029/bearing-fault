"""The browser demo's data file (web/public/demo-data.json) must agree with the pipeline.

These run in CI without the CWRU files: they recompute features from the exported samples,
check the filter, labels and predictions are self-consistent, and that every metric the
page shows is the committed Day 2 number. The last test (skipped without data/) regenerates
the export and checks it is byte-for-byte what is committed.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as sps

from bearing_fault import features as F
from bearing_fault.data import DAY2_FILES, DEFAULT_DATA_DIR
from bearing_fault.dataset import DEFAULT_BAND, DEFAULT_WINDOW, FEATURE_NAMES, LABELS

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "web" / "public" / "demo-data.json"
FIXTURE = ROOT / "web" / "test" / "fixture.json"


@pytest.fixture(scope="module")
def demo() -> dict:
    return json.loads(DEMO.read_text())


@pytest.fixture(scope="module")
def day2() -> dict:
    return json.loads((ROOT / "docs" / "day2-results.json").read_text())


def samples(w: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(w["samples_f32_b64"]), dtype="<f4").astype(float)


def test_config_matches_pipeline(demo):
    assert demo["fs_hz"] == 12000.0
    assert demo["window_samples"] == DEFAULT_WINDOW
    assert demo["labels"] == list(LABELS)
    assert demo["feature_names"] == list(FEATURE_NAMES)
    g = F.CWRU_DRIVE_END
    b = demo["bearing"]
    assert (b["n_balls"], b["ball_diameter_in"], b["pitch_diameter_in"], b["contact_angle_deg"]) == (
        g.n_balls, g.ball_diameter, g.pitch_diameter, g.contact_angle_deg,
    )


def test_filter_is_the_envelope_filter(demo):
    f = demo["filter"]
    sos = sps.butter(4, list(DEFAULT_BAND), btype="bandpass", fs=12000.0, output="sos")
    np.testing.assert_allclose(f["sos"], sos, rtol=0, atol=1e-15)
    np.testing.assert_allclose(f["zi"], sps.sosfilt_zi(sos), rtol=0, atol=1e-12)
    assert f["band_hz"] == list(DEFAULT_BAND)
    # scipy's default sosfiltfilt padlen for 4 sections with no zero b2/a2 coefficients.
    assert f["padlen"] == 27


def test_metrics_are_the_committed_day2_numbers(demo, day2):
    rf = day2["protocols"]["leave_load_and_size_out"]["random_forest"]
    m = demo["metrics"]
    assert m["source"] == "docs/day2-results.json"
    assert m["random_forest_pooled"] == rf["pooled"]
    assert m["random_forest_fold_min_accuracy"] == rf["fold_min"]["accuracy"]
    assert (m["n_windows_total"], m["n_recordings_total"]) == (day2["n_windows"], day2["n_recordings"])


def test_recordings_match_the_cwru_catalog(demo):
    cat = {str(f.file_id): f for f in DAY2_FILES}
    recs = demo["recordings"]
    assert len(recs) == 20
    for r in recs:
        f = cat[r["id"]]
        assert (r["file"], r["name"], r["label"], r["fault_size_in"], r["load_hp"]) == (
            f.filename, f.name, f.label, f.fault_diameter_in, f.load_hp,
        )
        assert r["load_hp"] in (0, 2)
        assert 0 <= r["n_correct"] <= r["n_predictions"]
        assert r["recording_accuracy"] == pytest.approx(r["n_correct"] / r["n_predictions"])
        # normal recordings are tested in 3 folds (one per held-out fault size)
        assert r["n_predictions"] == r["n_windows"] * (3 if r["label"] == "normal" else 1)
    # every class, and every fault size of every fault class, at both loads
    combos = {(r["label"], r["fault_size_in"], r["load_hp"]) for r in recs}
    assert len(combos) == 20


def test_exported_features_recompute_from_the_shipped_samples(demo):
    recs = {r["id"]: r for r in demo["recordings"]}
    for w in demo["windows"]:
        x = samples(w)
        assert x.size == DEFAULT_WINDOW
        got = F.extract_features(x, demo["fs_hz"], recs[w["recording"]]["shaft_hz"], band=DEFAULT_BAND)
        for k in FEATURE_NAMES:
            # exported features come from the float64 recording; the demo ships float32
            assert got[k] == pytest.approx(w["features"][k], rel=1e-4, abs=1e-9), (w["recording"], k)


def test_predictions_are_out_of_fold_and_consistent(demo):
    recs = {r["id"]: r for r in demo["recordings"]}
    n_wrong = 0
    for w in demo["windows"]:
        r = recs[w["recording"]]
        preds = w["predictions"]
        assert len(preds) == (3 if r["label"] == "normal" else 1)
        for p in preds:
            # the fold held out this recording's load and (for faults) its bearing
            assert p["held_out_load_hp"] == r["load_hp"]
            if r["label"] != "normal":
                assert p["held_out_fault_size_in"] == r["fault_size_in"]
            assert sum(p["proba"]) == pytest.approx(1.0, abs=2e-3)
            assert p["pred"] == LABELS[int(np.argmax(p["proba"]))]
            n_wrong += p["pred"] != r["label"]
    # the demo deliberately includes real misclassifications
    assert n_wrong > 0


def test_js_fixture_is_the_python_pipeline(demo):
    fx = json.loads(FIXTURE.read_text())
    x = samples(fx)
    fs, shaft = fx["fs_hz"], fx["shaft_hz"]
    np.testing.assert_allclose(fx["fft_amp"], F.fft_spectrum(x, fs)[1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(fx["envelope_head"], F.envelope(x, fs=fs, band=DEFAULT_BAND)[:256], rtol=1e-12)
    env = F.envelope_spectrum(x, fs, band=DEFAULT_BAND)[1]
    np.testing.assert_allclose(fx["envelope_spectrum_amp"], env[: len(fx["envelope_spectrum_amp"])], rtol=1e-12)
    assert fx["features"] == pytest.approx(F.extract_features(x, fs, shaft, band=DEFAULT_BAND), rel=1e-12)
    assert fx["filter"] == demo["filter"]


@pytest.mark.skipif(not (DEFAULT_DATA_DIR / "237.mat").exists(), reason="needs the CWRU Day 2 files in data/")
def test_export_is_reproducible(tmp_path):
    before = (DEMO.read_bytes(), FIXTURE.read_bytes())
    try:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_demo.py")], check=True, capture_output=True)
        assert (DEMO.read_bytes(), FIXTURE.read_bytes()) == before
    finally:
        DEMO.write_bytes(before[0])
        FIXTURE.write_bytes(before[1])
