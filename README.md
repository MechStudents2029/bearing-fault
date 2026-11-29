# bearing-fault

[![CI](https://github.com/MechStudents2029/bearing-fault/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/bearing-fault/actions/workflows/ci.yml)

Detect and classify rolling-element bearing faults from vibration signals, using classical
signal processing (FFT, Hilbert envelope spectrum, kurtosis, bearing defect frequencies)
as the foundation for machine-learning classifiers.

## The problem

Bearings are one of the most common failure points in rotating machinery — motors, pumps,
fans, gearboxes. When one fails without warning, a production line stops: unplanned
downtime, scrapped parts, and sometimes secondary damage to the shaft or housing.

A small spall on a bearing race shows up in the vibration signal long before the machine
*sounds* wrong. Each time a ball rolls over the defect it produces a tiny impact, and those
impacts repeat at a rate set purely by the bearing's geometry and shaft speed. A
maintenance team that can read that signature can schedule a bearing swap during planned
downtime instead of after a breakdown.

**Who it helps:** plant maintenance engineers, reliability teams, and anyone doing
condition monitoring on rotating equipment with a cheap accelerometer.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                               # synthetic-signal tests, no data needed
python scripts/download_cwru.py      # ~13 MB of public .mat files into data/ (gitignored)
python scripts/inspect_day1.py       # feature sanity check on real data
```

```python
from bearing_fault import features as F
from bearing_fault.data import load_day1

rec = load_day1()[1]                      # IR007_0, inner-race fault, 12 kHz
df = F.defect_frequencies(F.CWRU_DRIVE_END, rec.shaft_hz)
f, a = F.envelope_spectrum(rec.de, rec.fs, band=(2000, 5000))
print(df["BPFI"], F.peak_frequency(f, a, 20, 400))
```

## Dataset

**Case Western Reserve University (CWRU) Bearing Data Center** —
<https://engineering.case.edu/bearingdatacenter>. Free, public `.mat` files; no login.

Test rig: 2 hp motor, torque transducer/encoder, dynamometer. Single-point faults were
seeded with electro-discharge machining (EDM) into SKF 6205-2RS JEM deep-groove ball
bearings at the drive end; accelerometers on the motor housing at 12 o'clock.

Day 1 subset (0 hp load, ~1797 rpm, 0.007" faults, drive-end accelerometer):

| file | CWRU name | condition | native fs |
|---|---|---|---|
| `97.mat`  | Normal_0   | healthy baseline | 48 kHz* |
| `105.mat` | IR007_0    | inner-race fault | 12 kHz |
| `118.mat` | B007_0     | ball fault | 12 kHz |
| `130.mat` | OR007@6_0  | outer-race fault, @6:00 | 12 kHz |

\*The normal baseline is not on the 12 kHz page, and the data itself shows it is sampled at
48 kHz (see [Day 1 observations](#day-1-observations-on-real-data)). The loader resamples it to
12 kHz (polyphase, anti-aliased) so every class shares one sampling rate.

Drive-end bearing geometry (CWRU "Bearing Information" page): ball diameter
d = 0.3126 in, pitch diameter D = 1.537 in, contact angle 0°, n = 9 balls (the ball count
isn't on the page, but n = 9 reproduces CWRU's published BPFO multiple 3.5848 exactly).

> **Citation.** Case Western Reserve University Bearing Data Center,
> <https://engineering.case.edu/bearingdatacenter>. See also W. A. Smith and R. B. Randall,
> "Rolling element bearing diagnostics using the Case Western Reserve University data:
> A benchmark study," *Mechanical Systems and Signal Processing* 64–65 (2015) 100–131.

## The math

### 1. Discrete Fourier transform

For N samples x[n] taken at rate f_s,

$$X[k] = \sum_{n=0}^{N-1} w[n]\,x[n]\,e^{-j2\pi kn/N},\qquad f_k = k\,\frac{f_s}{N}.$$

The DFT projects the signal onto complex sinusoids; |X[k]| measures how much of frequency
f_k is present. Resolution is f_s/N, so a 1 s record gives 1 Hz bins. A finite record
implicitly multiplies by a rectangle, which smears energy into neighbouring bins
(leakage); a Hann taper w[n] trades a slightly wider main lobe for much lower sidelobes.
`fft_spectrum` reports a single-sided amplitude spectrum, $2|X[k]|/\sum w[n]$, so a sine of
amplitude A on a bin reads ≈ A (tested).

### 2. Why the plain FFT isn't enough, and why the envelope is

A defect does not create a tone at the defect frequency. Each ball-defect contact is a
short impact that rings the bearing housing at a **high structural resonance** f_res
(kHz), decaying in milliseconds. The measured signal is approximately

$$x(t) \approx \Big[\sum_m A_m\,h(t - mT)\Big] + \text{noise},\qquad h(t) = e^{-t/\tau}\sin(2\pi f_\text{res}t),$$

with T = 1/f_defect. In the spectrum this is a cluster of lines around f_res spaced by
f_defect — the defect rate only appears as *sideband spacing*, buried among gear-mesh,
shaft harmonics and noise. The useful information lives in the **amplitude modulation**.

**Envelope analysis** (the high-frequency resonance technique):

1. Band-pass x(t) around the resonance band to reject low-frequency machine vibration.
2. Form the analytic signal with the Hilbert transform,
   $$z(t) = x(t) + j\,\mathcal{H}\{x\}(t),\qquad \mathcal{H}\{x\}(t) = \frac{1}{\pi}\,\mathrm{p.v.}\!\int \frac{x(\tau)}{t-\tau}\,d\tau.$$
   In the frequency domain the Hilbert transform is a −90° phase shift ($-j\,\mathrm{sgn}(f)$),
   so Z(f) keeps only positive frequencies ($Z = 2X$ for f > 0, 0 for f < 0).
3. For a narrow-band signal $x = a(t)\cos\phi(t)$, $\mathcal{H}\{x\} \approx a(t)\sin\phi(t)$,
   so $|z(t)| = a(t)$: the envelope strips off the kHz carrier and leaves the slow train of
   impact amplitudes.
4. The FFT of that envelope — the **envelope spectrum** — has lines at f_defect and its
   harmonics.

`tests/test_features.py::test_envelope_spectrum_peaks_at_defect_frequency` builds exactly
this signal (3 kHz ringing re-excited at 162.19 Hz + noise): the raw FFT peaks above
1 kHz, the envelope spectrum peaks at 162.19 Hz ± 1 Hz.

For an inner-race fault the defect rotates with the shaft, moving in and out of the load
zone, so the BPFI lines also carry **±1× shaft-speed sidebands**; ball faults are
modulated by the cage (FTF).

### 3. Kurtosis — a measure of impulsiveness

$$\beta_2 = \frac{E[(x-\mu)^4]}{\sigma^4}$$

The fourth moment weights large excursions heavily. Gaussian noise gives exactly 3, a pure
sine 1.5, and a signal made of rare sharp impacts on a quiet background gives ≫ 3 (all
three are unit tests). A healthy bearing is close to Gaussian; early spalls add impacts and
push kurtosis up. Crest factor (peak / RMS; √2 for a sine) tells a similar story more
crudely. Both depend on the frequency band, which is why spectral kurtosis is on the
roadmap for choosing the envelope band automatically.

### 4. Characteristic defect frequencies

Shaft frequency f_r, n rolling elements of diameter d on pitch diameter D, contact angle
α; outer race stationary. The cage (and the ball centres) orbit at the mean of the race
surface speeds, giving

$$\text{FTF} = \frac{f_r}{2}\Big(1 - \frac{d}{D}\cos\alpha\Big)\quad\text{(cage / fundamental train)}$$

Each of the n balls passes a fixed point on the outer race once per cage revolution:

$$\text{BPFO} = n\cdot\text{FTF} = \frac{n f_r}{2}\Big(1 - \frac{d}{D}\cos\alpha\Big)$$

A point on the inner race rotates at f_r relative to the cage's FTF, so it meets balls at
$n(f_r - \text{FTF})$:

$$\text{BPFI} = \frac{n f_r}{2}\Big(1 + \frac{d}{D}\cos\alpha\Big)$$

(hence BPFO + BPFI = n·f_r — a unit test.) A ball spins about its own axis at

$$\text{BSF} = \frac{D f_r}{2d}\Big(1 - \Big(\frac{d}{D}\cos\alpha\Big)^2\Big),$$

and a ball defect strikes *both* races each spin revolution, so ball faults often show up
at **2×BSF**. CWRU's "rolling element" multiple (4.7135) is 2×BSF.

For the CWRU drive-end bearing (as multiples of f_r) this code gives BPFI 5.4152,
BPFO 3.5848, FTF 0.3983, 2×BSF 4.7135 — matching CWRU's table (tested; their FTF is
quoted as 0.39828, ours rounds to 0.39831). At 1796 rpm (f_r = 29.93 Hz):
BPFO 107.30 Hz, BPFI 162.10 Hz, BSF 70.54 Hz, FTF 11.92 Hz.

### 5. Defect band energy

`defect_band_energies` sums squared envelope-spectrum amplitude in ±2 Hz windows around
k·f_defect for k = 1..3, normalised by total envelope-spectrum energy. That turns
"is there a line at BPFI?" into a number a classifier can use.

## Day 1 observations on real data

Measured with `scripts/inspect_day1.py` (full table and discussion in
[docs/day1-observations.md](docs/day1-observations.md)). Shaft 1796–1797 rpm → BPFO 107.30 Hz,
BPFI 162.10–162.19 Hz.

| file | condition | kurtosis | envelope peak (20–400 Hz) | largest defect band |
|---|---|---|---|---|
| 97.mat | normal | 2.79 | 119.64 Hz (4× shaft) | none (all < 0.4 %) |
| 105.mat | inner race | 5.50 | **161.70 Hz** (BPFI 162.19) | BPFI, 41.5 % |
| 118.mat | ball | 2.97 | 215.39 Hz (≈ 2×BPFO 214.61, not a ball line) | BPFO, 5.8 % (weak) |
| 130.mat | outer race | 7.62 | **107.61 Hz** (BPFO 107.30) | BPFO, 66.1 % |

- The envelope spectrum finds the inner- and outer-race faults at their predicted defect
  frequencies with no per-file tuning.
- The ball fault is not recognised as a ball fault: its weak envelope peak lands near
  2×BPFO instead of a ball-spin line — a known hard case in CWRU.
- The normal baseline file is sampled at 48 kHz (its shaft line only lands on 29.9 Hz at
  that rate), so it is resampled to 12 kHz before comparing.

## Package layout

```
src/bearing_fault/
  features.py   segmentation, windowing, time stats, FFT, envelope spectrum,
                defect frequencies, band energies, extract_features()
  data.py       CWRU file catalog, .mat loader, resampling to a common fs
scripts/
  download_cwru.py   fetch the Day 1 subset into data/
  inspect_day1.py    real-data feature sanity check
tests/          pytest, synthetic signals with known answers
```

## Roadmap

- **Day 1 (this):** DSP feature library + tests, CWRU download/loader, real-data sanity check, CI.
- **Day 2:** classic models — logistic regression and random forest on segment-level
  features (time stats + defect band energies) vs. a majority-class / RMS-threshold
  baseline. Split by *recording*, not by overlapping segment, to avoid leakage.
- **Day 3:** small 1D CNN on raw segments; compare with the feature model and check
  generalisation across motor loads (train 0–2 hp, test 3 hp).
- **Day 4:** browser demo on Vercel — pick a signal, see its waveform, FFT, envelope
  spectrum with BPFO/BPFI/BSF markers, and the predicted fault.
- **Day 5:** polish — spectral kurtosis / kurtogram band selection, more fault sizes and
  loads, docs, results write-up.

## Limitations

- **Seeded, not natural, faults.** CWRU faults are EDM-machined pits in a lab rig; real
  spalls grow gradually and look different. High accuracy on CWRU does not imply field
  performance.
- **Small, easy benchmark.** Few recordings per class, one test rig, and many published
  near-100% results come from overlapping segments of the same recording ending up in
  train and test. Day 2 will split by recording.
- **Inconsistent sampling rates.** Normal baseline data is 48 kHz while the 12 kHz fault
  data is not; mixing them naively leaks the sampling rate into the label. We resample.
- **Fixed envelope band.** Day 1 uses a hand-picked 2–5 kHz band; the best band differs by
  file. Ball faults in particular are not clearly diagnosed by this simple pipeline (see
  below).
- Constant speed only; no order tracking for variable-speed machines.

## License

MIT
