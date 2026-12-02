# bearing-fault

[![CI](https://github.com/MechStudents2029/bearing-fault/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/bearing-fault/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-bearing--fault.vercel.app-orange)](https://bearing-fault.vercel.app)

Detect and classify rolling-element bearing faults from vibration signals, using classical
signal processing (FFT, Hilbert envelope spectrum, kurtosis, bearing defect frequencies)
as the foundation for machine-learning classifiers.

**[Live demo](https://bearing-fault.vercel.app)**: pick a real CWRU vibration window and see its
waveform, FFT, envelope spectrum with bearing defect-frequency markers, features, and the
random forest's prediction for a bearing it never trained on ([Day 4](#day-4-browser-demo)).

[![Demo: inner-race fault IR007_0 at 0 hp, envelope spectrum peaking at BPFI = 162.2 Hz](docs/screenshots/demo-ir007.png)](https://bearing-fault.vercel.app/?rec=105&w=0)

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
pytest                               # synthetic-signal + results-consistency tests, no data needed
python scripts/download_cwru.py      # Day 2 set: 40 public .mat files, ~134 MB, into data/ (gitignored)
python scripts/inspect_day1.py       # Day 1 feature sanity check on real data
python scripts/train_classic.py      # Day 2 baselines vs models -> docs/day2-results.{json,md}
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[cnn]"
python scripts/train_cnn.py          # Day 3 CNN vs random forest -> docs/day3-results.{json,md}
python scripts/export_demo.py        # Day 4 demo data -> web/public/demo-data.json
```

`python scripts/download_cwru.py --set day1` fetches only the four Day 1 files (~13 MB).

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

Day 2 set (`DAY2_FILES`, 40 recordings): the normal baseline at all four motor loads
(0/1/2/3 hp, `97`–`100.mat`) plus inner-race, ball and outer-race (@6:00) faults of all
three 12k drive-end fault sizes — 0.007", 0.014", 0.021" — at all four loads (36 files).
Each fault size is a separately seeded bearing, which is what makes a held-out-size test
meaningful.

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

## Day 2: classic models on DSP features

Full generated tables: [docs/day2-results.md](docs/day2-results.md) (raw numbers:
[docs/day2-results.json](docs/day2-results.json)); reproduce with
`python scripts/train_classic.py` (~30 s on a laptop CPU).

**Method.** Every recording is resampled to 12 kHz and cut into non-overlapping windows of
4096 samples (0.34 s; 2.93 Hz FFT bins so each ±2 Hz defect band holds at least one bin)
→ 1146 windows. Each window gets the Day 1 feature vector: RMS, peak, crest factor,
kurtosis, skewness, and normalised envelope-spectrum energy (2–5 kHz band-pass) around
FTF, BPFO, BPFI and BSF (k = 1..3), using the recording's own shaft speed. Models
(scikit-learn, CPU):

- **Baselines:** majority class; nearest centroid on standardised RMS + kurtosis.
- **Logistic regression** (standardised features) and **random forest** (300 trees,
  `min_samples_leaf=2`), both `class_weight="balanced"` because normal has 4 recordings
  vs 12 per fault class.

**Split — why not random windows.** Windows cut from one recording are near-copies of each
other, so a random window split puts the same recording on both sides of the split.
Every split below keeps each recording entirely in train or entirely in test:

1. **Hold out load *and* fault size (main result, 12 folds).** Test = the inner/ball/outer
   recordings of one fault size at one load + the normal recording at that load. Train =
   the other two fault sizes at the other three loads + the other normal recordings. The
   tested bearings and operating condition are never seen during training.
2. **Hold out one load (4 folds).** Train on three loads, test on the fourth. The same
   seeded bearings appear in training at other loads.
3. **Random-window 75/25 split — optimistic / leaky**, reported only for comparison.

**Results (measured, seed 0; pooled over all held-out folds):**

| model | split 1: acc | split 1: macro-F1 | split 2: acc | split 2: macro-F1 | split 3 (leaky): acc |
|---|---|---|---|---|---|
| majority class (baseline) | 25.8 % | 17.0 % | 30.4 % | 17.6 % | 30.3 % |
| nearest centroid, RMS + kurtosis (baseline) | 44.1 % | 40.5 % | 64.0 % | 62.4 % | 65.2 % |
| logistic regression | 62.7 % | 63.6 % | 89.4 % | 89.9 % | 89.5 % |
| **random forest** | **76.8 %** | **78.1 %** | **97.7 %** | **98.1 %** | 97.2 % |

Per-class recall, split 1 (normal / inner / ball / outer): random forest
100 / 66.8 / 83.0 / 60.3 %; logistic regression 100 / 70.8 / 51.4 / 33.3 %;
nearest-centroid baseline 100 / 3.4 / 47.1 / 33.3 %.

Random-forest confusion matrix, split 1 (rows = true, columns = predicted):

| true \ pred | normal | inner | ball | outer |
|---|---|---|---|---|
| normal | 303 | 0 | 0 | 0 |
| inner | 0 | 233 | 116 | 0 |
| ball | 0 | 12 | 289 | 47 |
| outer | 2 | 0 | 136 | 210 |

Random-forest feature importance (permutation: drop in held-out macro-F1 when shuffled,
mean over split-1 folds): env_bpfi 0.159, peak 0.098, rms 0.072, env_bpfo 0.041,
env_ftf 0.012, kurtosis 0.007, env_bsf 0.005, crest factor 0.004, skewness 0.000.

**What the numbers say.**

- Holding out a load barely hurts (97.7 % vs 97.2 % on the leaky split): on CWRU, motor
  load changes the signal much less than which bearing you are looking at.
- Holding out a **fault size** is where it breaks. Per fold, the random forest gets 100 %
  on every 0.007" fold and 78–88 % on the 0.021" folds, but only 42.6–50 % on the 0.014"
  folds: there it recalls **0 %** of inner-race and outer-race windows (all called "ball")
  while recalling ball and normal perfectly. Trained on 0.007" + 0.021" bearings, the
  amplitude and envelope cues for the 0.014" inner/outer faults fall outside what it learnt.
- Normal is recalled 100 % by every learned model in every split, so fault *detection*
  (healthy vs faulty) is easy here; fault *identification* across bearings is not.
- The forest leans on envelope energy at BPFI and on amplitude (peak, RMS) — amplitude is
  partly a property of the particular seeded bearing, which is one reason it doesn't
  transfer across fault sizes.
- Window length matters less than the split: at 2048 / 4096 / 8192 samples the random
  forest scores 69.3 / 76.8 / 73.6 % on the load-and-size split and 93.9 / 97.7 / 96.8 % on
  the load split. Details, plus per-fault-size feature medians showing why OR014@6 and
  IR014 get called "ball", in [docs/day2-notes.md](docs/day2-notes.md).
- Day 2 first ran only the 0.007" files: there even the RMS + kurtosis nearest-centroid
  baseline hit 100 % on held-out loads, because each class was one bearing with its own
  vibration level. That is why the 0.014"/0.021" files were added.

## Day 3: 1-D CNN on raw windows vs the random forest

Full generated tables: [docs/day3-results.md](docs/day3-results.md) (raw numbers incl.
per-epoch training curves: [docs/day3-results.json](docs/day3-results.json)); notes:
[docs/day3-notes.md](docs/day3-notes.md). Reproduce with
`pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[cnn]"`
then `python scripts/train_cnn.py` (~2 min on an 8-core CPU).

**Architecture** (`src/bearing_fault/cnn.py`, 21,604 parameters). Input: one 4096-sample
window (0.34 s at 12 kHz), standardised to zero mean / unit variance *per window*.

| layer | output (channels × samples) |
|---|---|
| conv k=64, stride 8, 16 ch + BatchNorm + ReLU + maxpool 2 | 16 × 256 |
| conv k=3, 32 ch + BN + ReLU + maxpool 2 | 32 × 128 |
| conv k=3, 64 ch + BN + ReLU + maxpool 2 | 64 × 64 |
| conv k=3, 64 ch + BN + ReLU + maxpool 2 | 64 × 32 |
| global average pool → dropout 0.3 → linear | 4 logits |

The wide first kernel (64 samples ≈ 5 ms, the length of one impact's ringing) follows
WDCNN (W. Zhang et al., *Sensors* 17 (2017) 425). Training: class-weighted cross-entropy
(same balancing as Day 2), AdamW lr 1e-3, batch 64, a **fixed 30 epochs** (no early
stopping — there is no extra bearing to validate on, and stopping on the test fold would
leak), random circular shifts as augmentation, seed 0, deterministic CPU kernels. The CNN
trains on 50 %-overlapping windows of the *training* recordings only and is tested on the
same non-overlapping windows, in the same folds, as the random forest (which is refit in
each fold inside the same script and reproduces its Day 2 numbers exactly).

**Convolution and backprop, briefly.** A conv layer computes, for output channel c,

$$y_c[t] = \sum_{c'}\sum_{k=0}^{K-1} w_{c,c'}[k]\,x_{c'}[s\,t + k],$$

a sliding dot product (cross-correlation) of the input with a learned kernel — a bank of
matched filters. A kernel shaped like a decaying resonance responds strongly wherever an
impact occurs, whatever its position; ReLU + max-pooling keep "an impact happened around
here", and later layers combine those into patterns of impacts. Global average pooling
makes the output shift-invariant, so the window's phase relative to the defect impacts
doesn't matter. Backprop uses the same operation: with δ_c[t] = ∂L/∂y_c[t],

$$\frac{\partial L}{\partial w_{c,c'}[k]} = \sum_t \delta_c[t]\,x_{c'}[s\,t+k],\qquad
\frac{\partial L}{\partial x_{c'}[n]} = \sum_c\sum_{t,k:\,s t+k=n} \delta_c[t]\,w_{c,c'}[k],$$

i.e. the weight gradient correlates the input with the upstream error, and the input
gradient is a (transposed) convolution of the error with the flipped kernel. At the top,
softmax + cross-entropy gives the simple error p − onehot(y) for the logits.

**Results (measured, seed 0; same folds as Day 2, pooled):**

| model | load + size held out: acc | macro-F1 | load held out: acc | macro-F1 |
|---|---|---|---|---|
| random forest, 9 DSP features (Day 2) | 76.8 % | 78.1 % | 97.7 % | 98.1 % |
| 1-D CNN, raw windows | 65.1 % | 62.5 % | 99.2 % | 99.4 % |

**The CNN loses to the random forest on the main, cross-bearing split** and is only
slightly better when the test bearings were seen at other loads. Per-class recall on the
load + size split (normal / inner / ball / outer): CNN 100 / 46.4 / 99.4 / 19.3 %, random
forest 100 / 66.8 / 83.0 / 60.3 %. Accuracy on fault windows by held-out size
(0.007" / 0.014" / 0.021"): CNN 86.0 / 45.4 / 33.6 %, random forest 100.0 / 33.3 / 76.7 %.

CNN confusion matrix, load + size split (rows = true, columns = predicted):

| true \ pred | normal | inner | ball | outer |
|---|---|---|---|---|
| normal | 303 | 0 | 0 | 0 |
| inner | 0 | 162 | 125 | 62 |
| ball | 0 | 0 | 346 | 2 |
| outer | 0 | 169 | 112 | 67 |

**What the numbers say.**

- The CNN fits every training set almost perfectly (99.9–100 % training accuracy in all 16
  folds) and then calls most unseen-bearing faults "ball": with 8 fault bearings per
  training set, it learns those bearings rather than the fault physics.
- It mixes up inner and outer race (231 windows) — something the forest never does,
  because the BPFI/BPFO envelope energies hand it that distinction directly.
- It does better than the forest on the 0.014" folds (the forest's blind spot: inner-race
  recall 37.9 % vs 0 %), but collapses on 0.021" (inner 0.9 %, outer 0 %).
- **Seed 0 is the CNN's best of five seeds.** Over seeds 0–4 the CNN scores
  60.6 ± 2.9 % accuracy / 56.9 ± 3.8 % macro-F1 on the load + size split; the forest
  76.5 ± 0.2 % / 77.9 ± 0.2 % (`scripts/cnn_seed_sweep.py`). Same failure pattern every
  seed: outer-race recall 0–19 %.
- Keeping absolute vibration level (one training-set scale instead of per-window
  z-scoring) gives 67.0 % / 65.5 % — still ~10 points behind the forest — and makes the CNN
  call 89 unseen-bearing fault windows "normal", which per-window scaling never does.
- Training accuracy hits ≥ 99 % within 2–3 epochs in every fold, so more training is not
  the lever. Details for all three in [docs/day3-notes.md](docs/day3-notes.md).
- Hand-built physics features beat a generic learned front end on 40 recordings. More
  bearings, or feeding the CNN the envelope signal, are the obvious next tests.

## Day 4: browser demo

**Live: <https://bearing-fault.vercel.app>** — pick a condition (normal / inner race / ball /
outer race), fault size and motor load, and see one real CWRU window's waveform, FFT,
Hilbert envelope spectrum with BPFO/BPFI/BSF/FTF markers (1×–3×), the nine features, and
the random forest's prediction next to the true label.

What is live and what is precomputed:

- **Live in the browser** (`web/src/dsp.ts`, no dependencies): radix-2 FFT, Hann-tapered
  amplitude spectrum, the 4th-order Butterworth band-pass applied forwards and backwards
  exactly like `scipy.signal.sosfiltfilt` (same odd padding and initial state), the Hilbert
  envelope, defect frequencies, and all nine features. The page prints them beside the
  Python values; `web/test/dsp.test.ts` checks the TypeScript against the Python pipeline on
  a real window and on every window the demo ships.
- **Precomputed in Python** (`scripts/export_demo.py`): the prediction. Each window carries
  the class probabilities from the Day 2 forest (seed 0) of the leave-load-and-size-out
  fold that held its recording out, so the model has never seen that bearing or that load.
  Normal recordings sit in three such folds and show all three. The script refuses to write
  anything unless its refit reproduces the committed Day 2 confusion matrix exactly.
- **Metrics** on the page are copied from `docs/day2-results.json`
  (`tests/test_demo_data.py` checks they are identical).

The demo ships 20 recordings (all 10 condition/size combinations at 0 hp and 2 hp), two
4096-sample windows each, as float32 (~0.9 MB of JSON): the first window, plus the first
misclassified window if the recording has one, else its middle window. Each recording also
shows how many of *all* its windows the out-of-fold forest got right, so the two picks
can't flatter it — e.g. IR014 and OR014@6 at 0 hp and 2 hp score 0/29 (called "ball"), and
B021 at 2 hp 8/29.

How to read each panel, and why the 0.014" bearings fail (the envelope still peaks on BPFI
for IR014, but there is no BPFO line at all for OR014@6):
[docs/day4-demo.md](docs/day4-demo.md).

Regenerate and run locally:

```bash
python scripts/export_demo.py        # needs data/ (download_cwru.py); writes web/public/demo-data.json
cd web && npm ci && npm test && npm run dev
```

## Package layout

```
src/bearing_fault/
  features.py   segmentation, windowing, time stats, FFT, envelope spectrum,
                defect frequencies, band energies, extract_features()
  data.py       CWRU file catalog (Day 1 / Day 2 sets), .mat loader, resampling to a common fs
  dataset.py    windows -> feature matrix / raw window table with recording/load/fault-size
                metadata; leakage-free splits
  models.py     baselines, logistic regression, random forest, metrics
  cnn.py        Day 3 1-D CNN (PyTorch, optional [cnn] extra): model, training, predict
scripts/
  download_cwru.py   fetch the Day 1 or Day 2 file set into data/
  inspect_day1.py    real-data feature sanity check
  train_classic.py   Day 2 training/evaluation -> docs/day2-results.{json,md}
  train_cnn.py       Day 3 CNN vs random forest, same folds -> docs/day3-results.{json,md}
  export_demo.py     Day 4 demo data: real windows + out-of-fold forest predictions -> web/public/
web/            Day 4 browser demo (Vite + TypeScript): src/dsp.ts DSP port, src/main.ts page,
                test/ vitest checks against the Python pipeline; deployed on Vercel
tests/          pytest, synthetic signals with known answers (no real data needed)
```

## Roadmap

- **Day 1 (done):** DSP feature library + tests, CWRU download/loader, real-data sanity check, CI.
- **Day 2 (done):** classic models — logistic regression and random forest on window
  features vs. majority-class and RMS + kurtosis nearest-centroid baselines, evaluated on
  held-out loads and held-out fault sizes (see [Day 2](#day-2-classic-models-on-dsp-features)).
- **Day 3 (done):** small 1-D CNN on raw windows vs the random forest on the same
  held-out-load and held-out-fault-size folds — it loses on unseen bearings (see
  [Day 3](#day-3-1-d-cnn-on-raw-windows-vs-the-random-forest)).
- **Day 4 (done):** [browser demo](https://bearing-fault.vercel.app) on Vercel — pick a
  real signal, see its waveform, FFT, envelope spectrum with BPFO/BPFI/BSF markers, the
  features, and the out-of-fold prediction (see [Day 4](#day-4-browser-demo)).
- **Day 5:** polish — spectral kurtosis / kurtogram band selection, more fault sizes and
  loads, docs, results write-up.

## Limitations

- **Seeded, not natural, faults.** CWRU faults are EDM-machined pits in a lab rig; real
  spalls grow gradually and look different. High accuracy on CWRU does not imply field
  performance.
- **Small, easy benchmark.** Few recordings per class, one test rig, and many published
  near-100% results come from overlapping segments of the same recording ending up in
  train and test. Day 2 splits by recording, load and fault size; even so, only 40
  recordings (4 normal) back these numbers, so one bad recording moves a fold a lot.
- **Cross-bearing generalisation is weak.** With a fault size held out, the random forest
  drops to 76.8 % accuracy, and on the 0.014" folds it labels every inner- and outer-race
  window "ball". Ball faults are also the class the envelope features describe worst
  (env_bsf is near-useless; ball windows are recalled at only 28–72 % on 0.021" folds).
- **Normal class is thin.** One normal recording per load (and Normal_0 is half length),
  so normal-vs-fault results rest on 4 recordings.
- **Inconsistent sampling rates.** Normal baseline data is 48 kHz while the 12 kHz fault
  data is not; mixing them naively leaks the sampling rate into the label. We resample.
- **Fixed envelope band.** Day 1 uses a hand-picked 2–5 kHz band; the best band differs by
  file. Ball faults in particular are not clearly diagnosed by this simple pipeline (see
  below).
- **The CNN is undertrained on bearings, not on windows.** It sees thousands of windows
  but only 8 distinct fault bearings per fold, so it overfits to them (65.1 % on unseen
  bearings with seed 0; 57.0–65.1 % across five seeds). Its hyper-parameters were fixed, not tuned; a different architecture or
  schedule might do better, but tuning against the held-out folds would make the number
  meaningless without a further held-out bearing set.
- Constant speed only; no order tracking for variable-speed machines.

## License

MIT
