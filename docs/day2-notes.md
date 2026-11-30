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
