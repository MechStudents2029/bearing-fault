"""DSP feature extraction for bearing vibration signals.

All functions operate on 1-D numpy arrays (a single accelerometer channel) or, where noted,
on a 2-D array of segments with shape ``(n_segments, segment_length)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps
from scipy import stats

# --------------------------------------------------------------------------------------
# Windowing / segmentation
# --------------------------------------------------------------------------------------


def segment(x: np.ndarray, length: int, hop: int | None = None) -> np.ndarray:
    """Split a 1-D signal into (possibly overlapping) frames.

    Parameters
    ----------
    x : 1-D signal.
    length : samples per frame.
    hop : step between frame starts (default ``length`` -> no overlap).

    Returns
    -------
    Array of shape ``(n_frames, length)``. Trailing samples that do not fill a full frame
    are dropped.
    """
    x = np.asarray(x, dtype=float).ravel()
    if length <= 0:
        raise ValueError("length must be positive")
    hop = length if hop is None else hop
    if hop <= 0:
        raise ValueError("hop must be positive")
    if x.size < length:
        return np.empty((0, length))
    n = 1 + (x.size - length) // hop
    idx = np.arange(length)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def apply_window(frames: np.ndarray, kind: str = "hann") -> np.ndarray:
    """Multiply each frame by a taper window (``hann``, ``hamming``, ``boxcar``...)."""
    frames = np.asarray(frames, dtype=float)
    w = sps.get_window(kind, frames.shape[-1], fftbins=True)
    return frames * w


# --------------------------------------------------------------------------------------
# Time-domain statistics
# --------------------------------------------------------------------------------------


def rms(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sqrt(np.mean(x**2, axis=axis))


def peak(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.max(np.abs(np.asarray(x, dtype=float)), axis=axis)


def crest_factor(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Peak / RMS. A pure sine gives sqrt(2); impulsive signals give much more."""
    return peak(x, axis) / rms(x, axis)


def kurtosis(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Pearson (non-excess) kurtosis E[(x-mu)^4]/sigma^4. Gaussian -> 3."""
    return stats.kurtosis(np.asarray(x, dtype=float), axis=axis, fisher=False, bias=True)


def skewness(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return stats.skew(np.asarray(x, dtype=float), axis=axis, bias=True)


def time_features(x: np.ndarray) -> dict[str, float]:
    """All time-domain statistics for one 1-D signal."""
    x = np.asarray(x, dtype=float)
    return {
        "rms": float(rms(x)),
        "peak": float(peak(x)),
        "crest_factor": float(crest_factor(x)),
        "kurtosis": float(kurtosis(x)),
        "skewness": float(skewness(x)),
    }


# --------------------------------------------------------------------------------------
# Spectra
# --------------------------------------------------------------------------------------


def fft_spectrum(x: np.ndarray, fs: float, window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum.

    Amplitude is corrected for the window's coherent gain, so a sine of amplitude ``A``
    that falls on a bin shows up with height ~``A``.

    Returns ``(freqs_hz, amplitude)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    w = sps.get_window(window, n, fftbins=True)
    X = np.fft.rfft((x - x.mean()) * w)
    amp = np.abs(X) / w.sum()
    amp[1:] *= 2.0  # fold negative frequencies into positive ones
    if n % 2 == 0:
        amp[-1] /= 2.0  # Nyquist bin is not duplicated
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, amp


def envelope(x: np.ndarray, fs: float | None = None, band: tuple[float, float] | None = None) -> np.ndarray:
    """Amplitude envelope |x + j H{x}| via the Hilbert transform.

    If ``band`` is given (Hz), the signal is first band-pass filtered (4th-order
    Butterworth, zero-phase) around the structural resonance excited by the impacts —
    the classic "high-frequency resonance technique".
    """
    x = np.asarray(x, dtype=float).ravel()
    x = x - x.mean()
    if band is not None:
        if fs is None:
            raise ValueError("fs is required when band is given")
        lo, hi = band
        sos = sps.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        x = sps.sosfiltfilt(sos, x)
    return np.abs(sps.hilbert(x))


def envelope_spectrum(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float] | None = None,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """FFT amplitude spectrum of the (mean-removed) Hilbert envelope."""
    env = envelope(x, fs=fs, band=band)
    return fft_spectrum(env, fs, window=window)


def peak_frequency(
    freqs: np.ndarray, amp: np.ndarray, fmin: float = 0.0, fmax: float | None = None
) -> float:
    """Frequency of the largest spectral line inside ``[fmin, fmax]``."""
    fmax = freqs[-1] if fmax is None else fmax
    m = (freqs >= fmin) & (freqs <= fmax)
    if not m.any():
        raise ValueError("empty frequency range")
    return float(freqs[m][np.argmax(amp[m])])


# --------------------------------------------------------------------------------------
# Bearing characteristic defect frequencies
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BearingGeometry:
    """Rolling-element bearing geometry.

    n_balls : number of rolling elements
    ball_diameter (d) and pitch_diameter (D) in the same unit
    contact_angle_deg : contact angle (0 for a deep-groove ball bearing under radial load)
    """

    n_balls: int
    ball_diameter: float
    pitch_diameter: float
    contact_angle_deg: float = 0.0

    @property
    def _ratio(self) -> float:
        return self.ball_diameter / self.pitch_diameter * np.cos(np.deg2rad(self.contact_angle_deg))


# CWRU drive-end bearing: SKF 6205-2RS JEM deep-groove ball bearing.
# d = 0.3126 in, D = 1.537 in (from engineering.case.edu/bearingdatacenter/bearing-information),
# 9 balls (reproduces the published BPFO multiple 3.5848 x shaft speed exactly).
CWRU_DRIVE_END = BearingGeometry(n_balls=9, ball_diameter=0.3126, pitch_diameter=1.537)

# CWRU fan-end bearing: SKF 6203-2RS JEM, d = 0.2656 in, D = 1.122 in, 8 balls.
CWRU_FAN_END = BearingGeometry(n_balls=8, ball_diameter=0.2656, pitch_diameter=1.122)


def defect_frequencies(geom: BearingGeometry, shaft_hz: float) -> dict[str, float]:
    """Characteristic defect frequencies (Hz) for a stationary outer race.

    FTF  = f_r/2 * (1 - (d/D) cos a)                    cage (fundamental train)
    BPFO = n f_r/2 * (1 - (d/D) cos a)                  ball pass, outer race
    BPFI = n f_r/2 * (1 + (d/D) cos a)                  ball pass, inner race
    BSF  = D f_r/(2d) * (1 - ((d/D) cos a)^2)           ball spin

    Note: CWRU's table lists the "rolling element" multiple as 2*BSF (a spall on a ball
    strikes both races once per spin revolution).
    """
    r = geom._ratio
    n = geom.n_balls
    ftf = shaft_hz / 2.0 * (1.0 - r)
    return {
        "FTF": ftf,
        "BPFO": n * shaft_hz / 2.0 * (1.0 - r),
        "BPFI": n * shaft_hz / 2.0 * (1.0 + r),
        "BSF": geom.pitch_diameter * shaft_hz / (2.0 * geom.ball_diameter) * (1.0 - r**2),
    }


def band_energy(
    freqs: np.ndarray, amp: np.ndarray, center_hz: float, half_width_hz: float, harmonics: int = 1
) -> float:
    """Sum of squared spectral amplitude within ``center*k +/- half_width`` for k=1..harmonics."""
    total = 0.0
    for k in range(1, harmonics + 1):
        c = k * center_hz
        m = (freqs >= c - half_width_hz) & (freqs <= c + half_width_hz)
        total += float(np.sum(amp[m] ** 2))
    return total


def defect_band_energies(
    x: np.ndarray,
    fs: float,
    shaft_hz: float,
    geom: BearingGeometry = CWRU_DRIVE_END,
    band: tuple[float, float] | None = None,
    half_width_hz: float = 2.0,
    harmonics: int = 3,
    normalize: bool = True,
) -> dict[str, float]:
    """Envelope-spectrum energy around each defect frequency (and its harmonics).

    With ``normalize=True`` each value is divided by the total envelope-spectrum energy
    (excluding DC), so features are comparable between recordings of different gain.
    """
    freqs, amp = envelope_spectrum(x, fs, band=band)
    df = defect_frequencies(geom, shaft_hz)
    out = {k: band_energy(freqs, amp, v, half_width_hz, harmonics) for k, v in df.items()}
    if normalize:
        tot = float(np.sum(amp[1:] ** 2)) or 1.0
        out = {k: v / tot for k, v in out.items()}
    return out


def extract_features(
    x: np.ndarray,
    fs: float,
    shaft_hz: float,
    geom: BearingGeometry = CWRU_DRIVE_END,
    band: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Full feature vector for one segment: time stats + envelope defect-band energies."""
    feats = time_features(x)
    for k, v in defect_band_energies(x, fs, shaft_hz, geom, band=band).items():
        feats[f"env_{k.lower()}"] = v
    return feats
