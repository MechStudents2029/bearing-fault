import numpy as np
import pytest

from bearing_fault import features as F

RNG = np.random.default_rng(0)


# ---------------- segmentation / windowing ----------------

def test_segment_no_overlap():
    x = np.arange(10)
    fr = F.segment(x, 4)
    assert fr.shape == (2, 4)
    np.testing.assert_array_equal(fr[1], [4, 5, 6, 7])


def test_segment_with_overlap():
    fr = F.segment(np.arange(10), 4, hop=2)
    assert fr.shape == (4, 4)
    np.testing.assert_array_equal(fr[:, 0], [0, 2, 4, 6])


def test_segment_too_short_and_bad_args():
    assert F.segment(np.arange(3), 4).shape == (0, 4)
    with pytest.raises(ValueError):
        F.segment(np.arange(10), 0)
    with pytest.raises(ValueError):
        F.segment(np.arange(10), 4, hop=0)


def test_apply_window_hann_tapers_edges():
    fr = F.apply_window(np.ones((2, 64)))
    assert fr[0, 0] == pytest.approx(0.0)
    assert fr[0, 32] == pytest.approx(1.0)


# ---------------- time-domain stats ----------------

def test_sine_rms_peak_crest():
    fs, n = 1000, 1000
    t = np.arange(n) / fs
    x = 3.0 * np.sin(2 * np.pi * 50 * t)
    assert F.rms(x) == pytest.approx(3 / np.sqrt(2), rel=1e-6)
    assert F.peak(x) == pytest.approx(3.0, rel=1e-6)
    assert F.crest_factor(x) == pytest.approx(np.sqrt(2), rel=1e-6)


def test_gaussian_kurtosis_near_three_and_skew_near_zero():
    x = RNG.standard_normal(200_000)
    assert F.kurtosis(x) == pytest.approx(3.0, abs=0.05)
    assert F.skewness(x) == pytest.approx(0.0, abs=0.02)


def test_impulsive_signal_has_high_kurtosis_and_crest():
    x = 0.1 * RNG.standard_normal(10_000)
    x[::500] += 5.0
    assert F.kurtosis(x) > 20
    assert F.crest_factor(x) > 10


def test_sine_kurtosis_is_1_5():
    t = np.arange(10_000) / 10_000
    assert F.kurtosis(np.sin(2 * np.pi * 10 * t)) == pytest.approx(1.5, abs=1e-3)


def test_time_features_keys():
    f = F.time_features(RNG.standard_normal(1000))
    assert set(f) == {"rms", "peak", "crest_factor", "kurtosis", "skewness"}


# ---------------- FFT ----------------

def test_fft_peak_at_sine_frequency_with_correct_amplitude():
    fs, n = 12_000, 12_000  # 1 Hz bins
    t = np.arange(n) / fs
    x = 2.5 * np.sin(2 * np.pi * 157 * t) + 0.01 * RNG.standard_normal(n)
    f, a = F.fft_spectrum(x, fs)
    assert F.peak_frequency(f, a) == pytest.approx(157.0)
    assert a[np.argmax(a)] == pytest.approx(2.5, rel=0.01)


def test_fft_two_tones():
    fs, n = 1000, 2000
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 200 * t)
    f, a = F.fft_spectrum(x, fs)
    assert F.peak_frequency(f, a, 100, 300) == pytest.approx(200.0)
    assert a[f == 200][0] / a[f == 60][0] == pytest.approx(0.5, rel=0.01)


def test_peak_frequency_empty_range():
    with pytest.raises(ValueError):
        F.peak_frequency(np.arange(10.0), np.ones(10), 100, 200)


# ---------------- envelope ----------------

def _am_impulse_train(fs, n, defect_hz, resonance_hz, noise=0.05, seed=1):
    """Decaying resonance ringing re-excited at defect_hz: an idealised bearing fault."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = np.zeros(n)
    impulse_idx = (np.arange(0, t[-1], 1 / defect_hz) * fs).astype(int)
    tau = np.arange(int(0.01 * fs)) / fs
    ring = np.exp(-tau * 800) * np.sin(2 * np.pi * resonance_hz * tau)
    for i in impulse_idx:
        seg = ring[: n - i]
        x[i : i + seg.size] += seg
    return x + noise * rng.standard_normal(n)


def test_envelope_of_am_signal_recovers_modulation():
    fs, n = 10_000, 10_000
    t = np.arange(n) / fs
    m = 1 + 0.5 * np.cos(2 * np.pi * 10 * t)
    env = F.envelope(m * np.sin(2 * np.pi * 1000 * t))
    np.testing.assert_allclose(env[500:-500], m[500:-500], atol=0.02)


def test_envelope_spectrum_peaks_at_defect_frequency():
    fs, n = 12_000, 24_000
    bpfi = 162.19  # e.g. CWRU drive-end BPFI at 1797 rpm
    x = _am_impulse_train(fs, n, bpfi, resonance_hz=3000)
    # Plain FFT is dominated by the resonance, not the defect rate
    f, a = F.fft_spectrum(x, fs)
    assert F.peak_frequency(f, a) > 1000
    # Envelope spectrum reveals the defect rate
    fe, ae = F.envelope_spectrum(x, fs, band=(2000, 4000))
    assert F.peak_frequency(fe, ae, 20, 500) == pytest.approx(bpfi, abs=1.0)


def test_envelope_requires_fs_with_band():
    with pytest.raises(ValueError):
        F.envelope(np.ones(100), band=(1, 2))


# ---------------- defect frequencies ----------------

def test_cwru_drive_end_multiples_match_published_table():
    # CWRU bearing-information page: inner 5.4152, outer 3.5848, cage 0.39828,
    # rolling element 4.7135 (x shaft speed). Their "rolling element" value is 2*BSF.
    df = F.defect_frequencies(F.CWRU_DRIVE_END, shaft_hz=1.0)
    assert df["BPFI"] == pytest.approx(5.4152, abs=1e-4)
    assert df["BPFO"] == pytest.approx(3.5848, abs=1e-4)
    assert df["FTF"] == pytest.approx(0.39828, abs=5e-5)
    assert 2 * df["BSF"] == pytest.approx(4.7135, abs=1e-3)


def test_cwru_fan_end_multiples_match_published_table():
    # 6203-2RS: inner 4.9469, outer 3.0530, cage 0.3817, rolling element 3.9874
    df = F.defect_frequencies(F.CWRU_FAN_END, shaft_hz=1.0)
    assert df["BPFI"] == pytest.approx(4.9469, abs=1e-3)
    assert df["BPFO"] == pytest.approx(3.0530, abs=1e-3)
    assert df["FTF"] == pytest.approx(0.3817, abs=1e-3)
    assert 2 * df["BSF"] == pytest.approx(3.9874, abs=1e-3)


def test_defect_frequency_identities():
    g = F.BearingGeometry(n_balls=8, ball_diameter=10, pitch_diameter=40, contact_angle_deg=15)
    fr = 25.0
    df = F.defect_frequencies(g, fr)
    assert df["BPFO"] + df["BPFI"] == pytest.approx(g.n_balls * fr)
    assert df["BPFO"] == pytest.approx(g.n_balls * df["FTF"])
    r = 10 / 40 * np.cos(np.deg2rad(15))
    assert df["BSF"] == pytest.approx(40 * fr / 20 * (1 - r**2))


def test_defect_frequencies_scale_linearly_with_speed():
    a = F.defect_frequencies(F.CWRU_DRIVE_END, 10.0)
    b = F.defect_frequencies(F.CWRU_DRIVE_END, 30.0)
    for k in a:
        assert b[k] == pytest.approx(3 * a[k])


# ---------------- band energy ----------------

def test_band_energy_harmonics():
    f = np.arange(0, 100, 1.0)
    a = np.zeros_like(f)
    a[[10, 20, 30]] = [3, 2, 1]
    assert F.band_energy(f, a, 10, 0.5, harmonics=1) == pytest.approx(9)
    assert F.band_energy(f, a, 10, 0.5, harmonics=3) == pytest.approx(14)


def test_defect_band_energy_picks_out_injected_fault():
    fs, n = 12_000, 24_000
    shaft = 1797 / 60
    df = F.defect_frequencies(F.CWRU_DRIVE_END, shaft)
    x = _am_impulse_train(fs, n, df["BPFO"], resonance_hz=3000)
    e = F.defect_band_energies(x, fs, shaft, band=(2000, 4000))
    assert max(e, key=e.get) == "BPFO"
    assert e["BPFO"] > 5 * e["BPFI"]


def test_extract_features_vector():
    fs = 12_000
    x = RNG.standard_normal(4096)
    feats = F.extract_features(x, fs, 1797 / 60)
    assert {"rms", "kurtosis", "env_bpfo", "env_bpfi", "env_bsf", "env_ftf"} <= set(feats)
    assert all(np.isfinite(v) for v in feats.values())
