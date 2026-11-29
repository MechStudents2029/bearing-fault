# Day 1 observations on real CWRU data

Everything below was produced by `python scripts/inspect_day1.py` on the four Day 1 files
(downloaded on 2026-11-29 from engineering.case.edu with `scripts/download_cwru.py`).
Drive-end accelerometer, 0 hp load. All signals at 12 kHz (the 48 kHz normal baseline is
resampled). Time statistics are medians over non-overlapping 1 s (12 000-sample) segments;
the envelope spectrum uses the whole record after a 2–5 kHz Butterworth band-pass.
No tuning was done per file.

| file | label | samples @12k | RPM (file) | RMS (g) | kurtosis (median of segs) | crest | env peak 20-400 Hz | peak / median (20-400 Hz) | nearest candidate line |
|---|---|---|---|---|---|---|---|---|---|
| 97.mat | normal (Normal_0) | 60985 | 1796 | 0.0718 | 2.79 | 3.69 | 119.64 Hz | 88.2 | 4x shaft = 119.73 Hz |
| 105.mat | inner (IR007_0) | 121265 | 1797 | 0.2915 | 5.50 | 5.49 | 161.70 Hz | 232.9 | BPFI = 162.19 Hz |
| 118.mat | ball (B007_0) | 122571 | 1796 | 0.1392 | 2.97 | 3.90 | 215.39 Hz | 16.9 | 2x BPFO = 214.61 Hz |
| 130.mat | outer (OR007@6_0) | 121991 | 1796 | 0.6695 | 7.62 | 5.17 | 107.61 Hz | 846.6 | BPFO = 107.30 Hz |

Normalised envelope-spectrum energy in +/-2 Hz around k*f, k=1..3 (band-pass 2000-5000 Hz, whole record):

| file | label | BPFO | BPFI | BSF | FTF | largest |
|---|---|---|---|---|---|---|
| 97.mat | normal | 0.0026 | 0.0025 | 0.0034 | 0.0031 | BSF |
| 105.mat | inner | 0.0455 | 0.4155 | 0.0021 | 0.0023 | BPFI |
| 118.mat | ball | 0.0575 | 0.0300 | 0.0307 | 0.0345 | BPFO |
| 130.mat | outer | 0.6607 | 0.0423 | 0.0008 | 0.0065 | BPFO |

Defect frequencies at 1796 rpm (shaft 29.93 Hz): {'FTF': 11.92, 'BPFO': 107.3, 'BPFI': 162.1, 'BSF': 70.54}

## What the numbers say

- **Normal baseline is 48 kHz.** Reading `97.mat` at 12 kHz puts the strongest line in the
  5–60 Hz range at ~40.4 Hz, which matches nothing; reading it at 48 kHz puts it at
  29.91 Hz, matching the shaft speed implied by the file's own RPM (1796 rpm → 29.93 Hz),
  and gives a 5.1 s record. The loader now resamples it to 12 kHz.
- **Inner race (IR007_0):** envelope-spectrum peak at **161.70 Hz**, vs. computed BPFI
  162.19 Hz at the file's 1797 rpm (0.3 % low). BPFI band energy is ~41.5 % of the
  envelope-spectrum energy, about 9× the next defect band.
- **Outer race (OR007@6_0):** envelope peak at **107.61 Hz** vs. BPFO 107.30 Hz; BPFO band
  holds ~66 % of envelope energy, and the peak is ~850× the median envelope level in
  20–400 Hz — the cleanest signature of the four.
- **Ball (B007_0):** **not diagnosed as a ball fault** by this simple pipeline. Kurtosis
  (2.97) is indistinguishable from Gaussian, and the envelope peak (215.39 Hz, only ~17×
  the median level) sits 0.78 Hz from **2×BPFO** (214.61 Hz), not at a ball-related line
  (BSF 70.54 Hz, 2×BSF 141.09 Hz). The defect-band energies are all small (3–6 %) with
  BPFO nominally largest. So if anything this record looks like a weak outer-race
  signature. CWRU ball faults are known to be hard to diagnose with envelope analysis
  (Smith & Randall, 2015); Day 2 has to cope with that rather than hide it.
- **Normal:** kurtosis 2.79 and crest factor 3.69 — close to Gaussian; the envelope peak at
  119.64 Hz is the 4th shaft harmonic, and every defect band holds < 0.4 % of envelope
  energy.
- **Kurtosis separates IR (5.50) and OR (7.62) from normal (2.79), but not ball (2.97).**
  RMS also differs a lot by file (0.07 g normal vs 0.67 g OR), but RMS depends on load,
  sensor mounting and gain, so Day 2 should not rely on it alone.

Small slips of a fraction of a hertz between measured and computed lines are expected:
rolling elements slide a little, and the RPM in each file is a single hand-recorded value.
