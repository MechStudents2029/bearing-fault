# Day 4 notes: what the browser demo shows and how to read it

Live: <https://bearing-fault.vercel.app> · code: [`web/`](../web) · data export:
[`scripts/export_demo.py`](../scripts/export_demo.py)

## The pipeline on one page

Each view is one real 4096-sample window (0.34 s at 12 kHz) of the CWRU drive-end
accelerometer, the same windows the Day 2 feature table is built from.

1. **Waveform.** Raw acceleration in g. Inner-race windows and the 0.007"/0.021" outer-race
   windows show a visible train of impacts (kurtosis 5.4–25 in the shipped windows); the
   healthy windows look like noise (kurtosis 2.8–3.0), and so, nearly, do the OR014@6, B007
   and B021 windows (2.7–3.6).
2. **FFT (0–6 kHz).** Hann-tapered single-sided amplitude spectrum. Faults mostly add
   energy around kHz structural resonances (the shaded 2–5 kHz band is the one the envelope
   uses), not a line at the defect frequency. That is why the next step exists.
3. **Envelope spectrum (0–600 Hz).** Band-pass 2–5 kHz (4th-order Butterworth, run forwards
   and backwards), take the magnitude of the analytic signal (Hilbert transform), FFT it.
   The impact *rate* now appears as lines. Markers: BPFO (outer race), BPFI (inner race), BSF
   (ball spin) and FTF (cage), solid at 1×, dashed at 2× and 3×, from the bearing geometry
   and the recording's shaft speed. A clean inner-race window (e.g.
   [IR007_0](https://bearing-fault.vercel.app/?rec=105&w=0)) peaks on BPFI (161 Hz bin vs
   BPFI = 162.2 Hz); a clean outer-race window
   ([OR007@6_0](https://bearing-fault.vercel.app/?rec=130&w=0)) on BPFO (108 Hz vs 107.3 Hz)
   and 2× BPFO. The 0.021" inner-race windows also show a line at shaft speed (29.3 Hz).
4. **Features.** The nine inputs of the forest: RMS, peak, crest factor, kurtosis, skewness,
   and the share of envelope-spectrum energy within ±2 Hz of the first three harmonics of
   FTF/BPFO/BPFI/BSF. The browser column is computed on the page; the Python column comes
   from the pipeline. They differ only at float32 rounding level (the demo ships float32
   samples).
5. **Prediction.** Class probabilities from the Day 2 random forest trained in the
   leave-one-load-and-one-fault-size-out fold that held this recording out. Shown next to
   the true label with a correct/wrong tag.

## Live vs precomputed

| piece | where it runs |
|---|---|
| FFT, band-pass, Hilbert envelope, envelope spectrum | browser (`web/src/dsp.ts`) |
| defect frequencies, 9 features | browser, and Python for comparison |
| random-forest prediction + probabilities | **precomputed** in Python, out-of-fold |
| headline accuracy / confusion matrix | copied from `docs/day2-results.json` |

The forest is not run in the browser on purpose: an honest prediction for a window has to
come from a model that never saw its bearing, and that is a different forest in each of the
12 folds. Shipping 12 × 300 trees to score 40 windows would not change a single number.

## Which windows are on the page, and why some are wrong

20 recordings: normal plus every fault class × fault size at 0 hp and 2 hp. Two windows
each: the first window, and the first window the out-of-fold forest got wrong if there is
one (otherwise the middle window). 13 of the 40 shipped windows have a wrong prediction —
far more than the forest's real error rate, because misclassified windows were picked on
purpose. So every recording also shows its score over **all** its windows. Over the 20
recordings that is 500 of 651 out-of-fold predictions correct (76.8 %; normal recordings
count three times, once per fold they are tested in), in line with the 76.8 % pooled
accuracy in `docs/day2-results.json`.

Where it fails (out-of-fold, all windows; from `web/public/demo-data.json`):

- **IR014 and OR014@6 at 0 hp and 2 hp: 0/29 each, all called "ball".** The Day 2 blind
  spot: the forest trained on the 0.007" and 0.021" bearings only. The two fail differently:
  - [IR014_0](https://bearing-fault.vercel.app/?rec=169&w=0): the envelope spectrum still
    peaks on BPFI, so a person reading it gets it right, but its BPFI energy share
    (`env_bpfi` 0.09–0.14 in the shipped windows) is well below the 0.24–0.36 of the
    0.007"/0.021" inner-race windows, and its kurtosis (19–23) far above theirs (5.4–7.9).
    Out of the training range on both axes, it lands on "ball".
  - [OR014@6_0](https://bearing-fault.vercel.app/?rec=197&w=0): there is no clear BPFO line
    in the 2–5 kHz envelope at all (`env_bpfo` 0.02–0.06 vs 0.45–0.54 on OR007@6), and
    kurtosis is ≈ 3, like a healthy bearing. The fault signature is simply weak in this
    band, so no feature here points at the outer race.
- **B021 at 0 hp: 17/29; at 2 hp: 8/29.** The shipped wrong windows are called inner race
  (0 hp) and outer race (2 hp); their BSF energy share is small (0.006–0.020). Ball faults
  only strike a race when the spall rolls into contact, so their envelope lines are weak.
- **OR021@6 at 2 hp: 27/29.** One of the two wrong windows is shipped (#11, called "ball")
  even though its BPFO share (0.204) is as high as the correctly classified window's.
- Normal: correct in every fold (129/129), matching the 100 % normal recall in Day 2.

## Checks

- `tests/test_demo_data.py`: catalog metadata, the band-pass filter, features recomputed in
  Python from the shipped float32 samples, out-of-fold bookkeeping (the fold held out the
  recording's load and size), metrics identical to `docs/day2-results.json`, and the JS test
  fixture equal to the Python pipeline. With `data/` present it re-runs the export and
  requires byte-identical output.
- `web/test/dsp.test.ts` (vitest): FFT against a naive DFT, sine amplitude, and spectra,
  envelope and all nine features against Python on a real IR007_0 window and on all 40
  shipped windows.
- `scripts/export_demo.py` aborts unless its refit reproduces the committed Day 2 pooled
  confusion matrix exactly.
