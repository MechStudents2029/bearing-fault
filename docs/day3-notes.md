# Day 3 notes: 1-D CNN vs random forest

Numbers from `python scripts/train_cnn.py` (seed 0, CPU, ~2 min); full tables in
[day3-results.md](day3-results.md), raw output in [day3-results.json](day3-results.json).
The CNN configuration (architecture, 30 epochs, lr 1e-3, batch 64) was fixed before the
full run and **not tuned on the held-out folds** — there is no separate validation
bearing to tune on, and tuning on the test folds would leak.

## Headline

| split | model | pooled acc | pooled macro-F1 |
|---|---|---|---|
| hold out load + fault size (12 folds) | random forest (9 DSP features) | 76.8 % | 78.1 % |
| hold out load + fault size (12 folds) | 1-D CNN (raw windows) | 65.1 % | 62.5 % |
| hold out load only (4 folds) | random forest | 97.7 % | 98.1 % |
| hold out load only (4 folds) | 1-D CNN | 99.2 % | 99.4 % |

**The CNN loses to the random forest on the split that matters** (unseen bearing + unseen
load) by about 12 accuracy points and 16 macro-F1 points, and wins slightly when the same
bearings appear in training at other loads.

## Observations

- **It memorises the training bearings.** In every one of the 16 folds the CNN ends
  training at 99.9–100 % training accuracy with a mean training loss of 0.001–0.011 (30 epochs, 1188–1741
  training windows per fold). With only 8 fault bearings in each training set, a perfect
  fit says little about a ninth bearing.
- **It defaults to "ball".** Pooled over the 12 load+size folds the CNN recalls ball 99.4 %
  but outer race only 19.3 % and inner race 46.4 %; 237 of the 697 inner/outer windows are
  called ball and 231 are confused between inner and outer (169 outer→inner, 62
  inner→outer). The forest's errors are mostly inner/outer→ball as well (252 windows) but
  it keeps inner and outer apart (0 confusions between them) — the BPFI/BPFO envelope
  energies encode exactly that distinction, and the CNN has to discover it from 8 bearings.
- **Per fault size it fails in a different place.** Accuracy on fault windows:

  | held-out size | random forest | CNN |
  |---|---|---|
  | 0.007" | 100.0 % | 86.0 % |
  | 0.014" | 33.3 % | 45.4 % |
  | 0.021" | 76.7 % | 33.6 % |

  On 0.014" (the forest's blind spot) the CNN recovers 37.9 % of inner-race windows that
  the forest gets 0 % of; neither model recalls a single 0.014" outer-race window. On
  0.021" the CNN collapses: inner 0.9 %, outer 0.0 %, ball 100 % recall — every 0.021"
  fault looks like "ball" to it.
- **Fold to fold it is not stable.** The two 0.007" folds at 0 hp and 1 hp score 71.3 % and
  82.8 % while the 2 hp and 3 hp ones score 100 %; outer-race 0.007" recall pooled is
  57.8 %. The forest scores 100 % on all four 0.007" folds.
- **Normal is still trivially separated**: 303 / 303 normal windows correct for both models.

## Why standardise per window

Each window is scaled to zero mean and unit variance before the CNN sees it, which throws
away absolute vibration level. Day 2 found the forest leans on peak and RMS, which are
largely properties of the individual seeded bearing; removing level forces the CNN to use
waveform shape (impulse timing and ringing). It did not make the CNN transfer better than
the forest here.

## Training curves: the fit is over after 2–3 epochs

From `training_curves` in [day3-results.json](day3-results.json) (training accuracy is
measured on the augmented training batches in train mode):

- Training accuracy reaches ≥ 99 % by **epoch 2 or 3 in all 16 folds**, starting from
  69–81 % after epoch 1. By epoch 5 it is 99.9–100 % everywhere and the mean training loss
  is 0.03–0.08; the remaining 25 epochs only push the loss down to 0.001–0.011.
- How fast it fits says nothing about the held-out bearing: the 0.021" folds reach 99 %
  in 2 epochs, like the 0.007" folds, yet score 42.6–50.9 % held-out vs 71.3–100 %.
- So more epochs or a lower final loss are not the lever. Fewer epochs might generalise
  differently, but picking the epoch count from held-out accuracy would be tuning on the
  test bearings, so it was not done.

## Ablation: keep vibration level (global instead of per-window normalisation)

`python scripts/train_cnn.py --normalise global --tag day3-ablation-global-norm` — same
everything, but each window only has its mean removed and is divided by *one* scale, the
training set's RMS, so loud windows stay loud. Full tables:
[day3-ablation-global-norm.md](day3-ablation-global-norm.md).

| split | CNN, per-window z-score (default) | CNN, global scale | random forest |
|---|---|---|---|
| load + size held out: acc / macro-F1 | 65.1 % / 62.5 % | 67.0 % / 65.5 % | 76.8 % / 78.1 % |
| load held out: acc / macro-F1 | 99.2 % / 99.4 % | 100.0 % / 100.0 % | 97.7 % / 98.1 % |

- Keeping level helps a little on unseen bearings (about +2 accuracy and +3 macro-F1 points) and
  makes the 0.007" folds perfect (100 % of fault windows vs 86.0 %), but the CNN still
  loses to the forest by ~10 accuracy points.
- It introduces a failure the default never had: **89 fault windows called "normal"**
  (35 inner, 40 ball, 14 outer) — a quiet unseen bearing looks healthy when level is a
  cue. Worst fold drops to 27.6 % (3 hp, 0.014") from 42.6 %.
- Per held-out size (fault windows): 100.0 / 27.0 / 45.1 % (0.007" / 0.014" / 0.021"),
  vs 86.0 / 45.4 / 33.6 % for the default: better on 0.021", worse on 0.014".
- The default stays per-window standardisation: a missed fault is the costlier error for
  condition monitoring, and the +1.9-point accuracy gain is less than one fault
  recording's worth of windows (29 of the 1348 pooled test windows = 2.2 points).

## Seed sensitivity: seed 0 was the CNN's best seed

`python scripts/cnn_seed_sweep.py --seeds 0 1 2 3 4` re-runs the main load + size split
with five seeds (CNN init, batch order and shifts; forest bootstrap). Folds, windows and
hyper-parameters are unchanged. Raw output:
[day3-seed-sensitivity.json](day3-seed-sensitivity.json).

| seed | CNN acc | CNN macro-F1 | CNN outer recall | RF acc | RF macro-F1 |
|---|---|---|---|---|---|
| 0 | 65.1 % | 62.5 % | 19.3 % | 76.8 % | 78.1 % |
| 1 | 60.0 % | 56.5 % | 10.6 % | 76.4 % | 77.8 % |
| 2 | 61.0 % | 58.0 % | 14.1 % | 76.6 % | 78.0 % |
| 3 | 59.9 % | 55.2 % | 4.6 % | 76.3 % | 77.6 % |
| 4 | 57.0 % | 52.3 % | 0.0 % | 76.4 % | 77.8 % |
| mean ± sd | 60.6 ± 2.9 % | 56.9 ± 3.8 % | | 76.5 ± 0.2 % | 77.9 ± 0.2 % |

- The headline CNN number (seed 0, 65.1 %) is the **best of the five**; a fairer summary is
  60.6 ± 2.9 % accuracy, 16 points below the forest. The forest barely moves (± 0.2).
- Every seed gives the same failure pattern: normal 100 %, ball 96–99 % recall, outer race
  0–19 %, and 0.021" fault windows at 33.3–33.9 % (essentially only the ball windows right).
- 0.007" accuracy is the most seed-dependent number for the CNN (66.8–86.0 %), even though
  0.007" is the forest's easiest size (99.7–100 %).
