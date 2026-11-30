# Day 2 notes

Extra measurements behind the Day 2 results ([day2-results.md](day2-results.md)). All
numbers come from `scripts/train_classic.py` on the 40-file Day 2 set, seed 0.

## Window-length sensitivity

`python scripts/train_classic.py --window N --out /tmp/wN` for three window lengths
(non-overlapping windows; the committed results use 4096). Pooled accuracy / macro-F1 in %.

| window (samples @12 kHz) | windows | FFT bin | split | nearest centroid RMS+kurt | logistic regression | random forest |
|---|---|---|---|---|---|---|
| 2048 (0.17 s) | 2331 | 5.86 Hz | hold out load + size | 50.5 / 47.5 | 58.4 / 59.8 | 69.3 / 69.4 |
| 4096 (0.34 s) | 1146 | 2.93 Hz | hold out load + size | 44.1 / 40.5 | 62.7 / 63.6 | 76.8 / 78.1 |
| 8192 (0.68 s) | 554 | 1.46 Hz | hold out load + size | 39.7 / 35.4 | 63.3 / 64.0 | 73.6 / 75.2 |
| 2048 | 2331 | 5.86 Hz | hold out load | 67.1 / 65.4 | 80.8 / 82.7 | 93.9 / 95.0 |
| 4096 | 1146 | 2.93 Hz | hold out load | 64.0 / 62.4 | 89.4 / 89.9 | 97.7 / 98.1 |
| 8192 | 554 | 1.46 Hz | hold out load | 57.8 / 56.6 | 89.5 / 90.4 | 96.8 / 97.3 |

Majority class is 25.8 / 17.0 (load + size) and ~30.4 / 17.6 (load) at every length.

- At 2048 samples the FFT bin (5.86 Hz) is wider than the ±2 Hz defect bands, so a band
  sometimes holds zero bins; the envelope features get noisy and both learned models drop.
- 4096 and 8192 are close; 4096 gives twice as many windows, so it is the default.
- The ordering baseline < logistic regression < random forest holds at every length, and
  so does the gap between holding out a load and holding out a fault size.

## Why the 0.014" folds fail

With a fault size held out, the random forest recalls 0 % of 0.014" inner-race and
outer-race windows (it calls them all "ball"). Median per-window features by class and
fault size (all loads, window 4096, 2-5 kHz envelope band) show why:

| class | size | windows | rms (g) | peak (g) | kurtosis | env_bpfi | env_bpfo | env_bsf |
|---|---|---|---|---|---|---|---|---|
| normal | - | 101 | 0.059 | 0.23 | 2.99 | 0.003 | 0.005 | 0.005 |
| inner | 0.007 | 117 | 0.296 | 1.48 | 5.42 | 0.299 | 0.032 | 0.002 |
| inner | 0.014 | 116 | 0.174 | 1.69 | 21.00 | 0.101 | 0.014 | 0.042 |
| inner | 0.021 | 116 | 0.461 | 2.90 | 7.82 | 0.266 | 0.044 | 0.037 |
| ball | 0.007 | 116 | 0.144 | 0.52 | 2.89 | 0.028 | 0.034 | 0.018 |
| ball | 0.014 | 116 | 0.138 | 0.99 | 7.66 | 0.009 | 0.014 | 0.024 |
| ball | 0.021 | 116 | 0.116 | 0.46 | 3.33 | 0.057 | 0.029 | 0.016 |
| outer | 0.007 | 116 | 0.587 | 3.01 | 7.73 | 0.036 | 0.471 | 0.038 |
| outer | 0.014 | 116 | 0.096 | 0.36 | 3.01 | 0.033 | 0.028 | 0.013 |
| outer | 0.021 | 116 | 0.566 | 5.37 | 20.98 | 0.006 | 0.178 | 0.012 |

- **OR014@6 barely looks like an outer-race fault.** Its RMS (0.096 g) and kurtosis (3.01)
  are close to a healthy bearing's and its BPFO band holds 2.8 % of envelope energy versus
  47 % (0.007") and 18 % (0.021"). Its feature vector sits next to the ball class (RMS
  0.12-0.14 g, BPFO 1.4-3.4 %), so "ball" is the nearest thing the forest has seen.
- **IR014 has a weaker BPFI signature** (10 % of envelope energy vs 27-30 % for the other
  two sizes) and a lower RMS, with very high kurtosis (21). The forest's inner-race rule
  leans on env_bpfi and amplitude learnt from 0.007"/0.021", so IR014 falls on the ball
  side of it.
- Amplitude does not grow monotonically with fault size (outer: 0.587 -> 0.096 -> 0.566 g),
  so RMS/peak are properties of each seeded bearing as much as of the fault type. A model
  that leans on them, as this one does, will not transfer across bearings.

Takeaway for Day 3: compare the CNN on exactly these held-out-size folds; a fixed 2-5 kHz
envelope band is one suspect, so a per-record band (spectral kurtosis) is worth testing.
