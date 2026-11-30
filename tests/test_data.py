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


def test_load_mat_prefers_key_matching_file_id(tmp_path):
    # CWRU 99.mat (Normal_2) also contains a copy of Normal_1 under X098_*; the X099_* channel must win
    from bearing_fault.data import DAY2_FILES

    meta = next(f for f in DAY2_FILES if f.file_id == 99)
    p = tmp_path / "99.mat"
    savemat(p, {"X098_DE_time": np.zeros((8, 1)), "X099_DE_time": np.ones((8, 1))})
    rec = load_mat(p, meta)
    np.testing.assert_array_equal(rec.de, np.ones(8))


def test_day2_catalog_covers_every_class_size_and_load():
    from bearing_fault.data import DAY2_FILES, FILE_SETS

    assert FILE_SETS["day2"] is DAY2_FILES
    assert len(DAY2_FILES) == 40
    assert len({f.file_id for f in DAY2_FILES}) == 40
    assert {f.name for f in DAY1_FILES} <= {f.name for f in DAY2_FILES}
    combos = {(f.label, f.fault_diameter_in, f.load_hp) for f in DAY2_FILES}
    for load in range(4):
        assert ("normal", 0.0, load) in combos
        for label in ("inner", "ball", "outer"):
            for size in (0.007, 0.014, 0.021):
                assert (label, size, load) in combos
    assert all(f.fs == (48_000 if f.label == "normal" else 12_000) for f in DAY2_FILES)
    assert next(f for f in DAY2_FILES if f.file_id == 236).name == "OR021@6_2"


# (file id, CWRU name) pairs as listed on engineering.case.edu/bearingdatacenter
# "12k Drive End Bearing Fault Data" (outer race centred @6:00), checked 2026-11-30.
CWRU_12K_DE_TABLE = (
    "105 IR007_0;118 B007_0;130 OR007@6_0;106 IR007_1;119 B007_1;131 OR007@6_1;"
    "107 IR007_2;120 B007_2;132 OR007@6_2;108 IR007_3;121 B007_3;133 OR007@6_3;"
    "169 IR014_0;185 B014_0;197 OR014@6_0;170 IR014_1;186 B014_1;198 OR014@6_1;"
    "171 IR014_2;187 B014_2;199 OR014@6_2;172 IR014_3;188 B014_3;200 OR014@6_3;"
    "209 IR021_0;222 B021_0;234 OR021@6_0;210 IR021_1;223 B021_1;235 OR021@6_1;"
    "211 IR021_2;224 B021_2;236 OR021@6_2;212 IR021_3;225 B021_3;237 OR021@6_3"
)


def test_day2_fault_files_match_cwru_table():
    from bearing_fault.data import DAY2_FILES

    expected = {int(i): n for i, n in (p.split() for p in CWRU_12K_DE_TABLE.split(";"))}
    got = {f.file_id: f.name for f in DAY2_FILES if f.label != "normal"}
    assert got == expected
    for f in DAY2_FILES:
        if f.label != "normal":
            assert f.name.endswith(f"_{f.load_hp}")
            assert f"{round(f.fault_diameter_in * 1000):03d}" in f.name
    normals = {f.file_id: f.name for f in DAY2_FILES if f.label == "normal"}
    assert normals == {97: "Normal_0", 98: "Normal_1", 99: "Normal_2", 100: "Normal_3"}
