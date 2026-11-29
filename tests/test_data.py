import numpy as np
from scipy.io import savemat

from bearing_fault.data import DAY1_FILES, load_mat


def test_day1_catalog():
    labels = {f.label for f in DAY1_FILES}
    assert labels == {"normal", "inner", "ball", "outer"}
    assert all(f.url.startswith("https://engineering.case.edu/") for f in DAY1_FILES)


def test_load_mat_handles_mismatched_key_prefix(tmp_path):
    # e.g. CWRU file 97.mat stores channels as X097_*, but some files use another number
    p = tmp_path / "105.mat"
    de = np.arange(10.0)[:, None]
    savemat(p, {"X999_DE_time": de, "X999_FE_time": de * 2, "X105RPM": np.array([[1797]])})
    rec = load_mat(p, DAY1_FILES[1])
    np.testing.assert_array_equal(rec.de, np.arange(10.0))
    np.testing.assert_array_equal(rec.fe, np.arange(10.0) * 2)
    assert rec.shaft_hz == 1797 / 60


def test_load_mat_resamples_48k_to_12k(tmp_path):
    fs = 48_000
    t = np.arange(fs) / fs
    p = tmp_path / "97.mat"
    savemat(p, {"X097_DE_time": np.sin(2 * np.pi * 30 * t)[:, None]})
    normal = DAY1_FILES[0]
    assert normal.fs == 48_000
    rec = load_mat(p, normal, target_fs=12_000)
    assert rec.fs == 12_000 and rec.de.size == 12_000
    assert rec.fe is None and rec.rpm is None
    f = np.fft.rfftfreq(rec.de.size, 1 / rec.fs)
    assert f[np.argmax(np.abs(np.fft.rfft(rec.de)))] == 30.0
