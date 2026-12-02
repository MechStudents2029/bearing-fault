import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { decodeF32, defectFrequencies, envelope, envelopeSpectrum, extractFeatures, fft, fftSpectrum, sosfiltfilt } from "../src/dsp";

const fx = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url), "utf8"));
const demo = JSON.parse(readFileSync(new URL("../public/demo-data.json", import.meta.url), "utf8"));
const x = decodeF32(fx.samples_f32_b64);

const maxRelErr = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let peak = 0;
  let err = 0;
  for (let i = 0; i < b.length; i++) {
    peak = Math.max(peak, Math.abs(b[i]!));
    err = Math.max(err, Math.abs(a[i]! - b[i]!));
  }
  return err / peak;
};

describe("fft", () => {
  it("matches a naive DFT and round-trips", () => {
    const n = 64;
    const re = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 0.3) + 0.2 * Math.cos(i * 1.7) + (i % 5));
    const im = new Float64Array(n);
    const orig = Float64Array.from(re);
    fft(re, im);
    for (const k of [0, 1, 7, 31, 32, 63]) {
      let sr = 0;
      let si = 0;
      for (let t = 0; t < n; t++) {
        sr += orig[t]! * Math.cos((-2 * Math.PI * k * t) / n);
        si += orig[t]! * Math.sin((-2 * Math.PI * k * t) / n);
      }
      expect(re[k]).toBeCloseTo(sr, 9);
      expect(im[k]).toBeCloseTo(si, 9);
    }
    fft(re, im, true);
    for (let t = 0; t < n; t++) expect(re[t]).toBeCloseTo(orig[t]!, 12);
  });

  it("rejects non-power-of-two lengths", () => {
    expect(() => fft(new Float64Array(6), new Float64Array(6))).toThrow();
  });

  it("reads a bin-centred sine of amplitude A as A (like fft_spectrum)", () => {
    const fs = 1024;
    const sig = Float64Array.from({ length: 1024 }, (_, i) => 0.7 * Math.sin((2 * Math.PI * 100 * i) / fs));
    const { freqs, amp } = fftSpectrum(sig, fs);
    expect(freqs[100]).toBe(100);
    expect(amp[100]).toBeCloseTo(0.7, 9);
  });
});

describe("against the Python pipeline on a real CWRU window (IR007_0)", () => {
  it("FFT amplitude spectrum", () => {
    const { amp } = fftSpectrum(x, fx.fs_hz);
    expect(amp.length).toBe(fx.fft_amp.length);
    expect(maxRelErr(amp, fx.fft_amp)).toBeLessThan(1e-9);
  });

  it("band-pass + Hilbert envelope", () => {
    const env = envelope(x, fx.filter);
    expect(maxRelErr(env.slice(0, 256), fx.envelope_head)).toBeLessThan(1e-7);
  });

  it("envelope spectrum", () => {
    const { amp } = envelopeSpectrum(x, fx.fs_hz, fx.filter);
    expect(maxRelErr(amp.slice(0, fx.envelope_spectrum_amp.length), fx.envelope_spectrum_amp)).toBeLessThan(1e-7);
  });

  it("defect frequencies", () => {
    const df = defectFrequencies(demo.bearing, fx.shaft_hz);
    for (const k of ["FTF", "BPFO", "BPFI", "BSF"] as const) expect(df[k]).toBeCloseTo(fx.defect_frequencies[k], 9);
  });

  it("all nine features", () => {
    const f = extractFeatures(x, fx.fs_hz, fx.shaft_hz, demo.bearing, fx.filter);
    for (const [k, v] of Object.entries(fx.features) as [keyof typeof f, number][]) {
      expect(Math.abs(f[k] - v) / Math.abs(v)).toBeLessThan(1e-6);
    }
  });
});

describe("demo data", () => {
  it("browser features agree with the exported Python features for every window", () => {
    const recs = new Map(demo.recordings.map((r: { id: string }) => [r.id, r]));
    for (const w of demo.windows) {
      const r = recs.get(w.recording) as { shaft_hz: number };
      const f = extractFeatures(decodeF32(w.samples_f32_b64), demo.fs_hz, r.shaft_hz, demo.bearing, demo.filter);
      for (const k of demo.feature_names as (keyof typeof f)[]) {
        // exported features were computed from float64 samples; the demo ships float32.
        expect(Math.abs(f[k] - w.features[k])).toBeLessThan(1e-4 * Math.abs(w.features[k]) + 1e-9);
      }
    }
  });
});

describe("bearing physics and filter sanity", () => {
  it("defect-frequency multiples match CWRU's published drive-end table", () => {
    // engineering.case.edu/bearingdatacenter/bearing-information, multiples of shaft speed;
    // CWRU's "rolling element" multiple is 2 x BSF.
    const df = defectFrequencies(demo.bearing, 1);
    // same tolerances as tests/test_features.py (2 x BSF reproduces 4.7135 to 6e-5)
    expect(Math.abs(df.BPFI - 5.4152)).toBeLessThan(1e-4);
    expect(Math.abs(df.BPFO - 3.5848)).toBeLessThan(1e-4);
    expect(Math.abs(df.FTF - 0.39828)).toBeLessThan(5e-5);
    expect(Math.abs(2 * df.BSF - 4.7135)).toBeLessThan(1e-3);
    // BPFO + BPFI = n * shaft speed for any geometry
    expect(df.BPFO + df.BPFI).toBeCloseTo(demo.bearing.n_balls, 12);
  });

  it("the 2-5 kHz band-pass removes DC and low-frequency tones and passes 3.5 kHz", () => {
    const fs = demo.fs_hz;
    const n = 4096;
    const tone = (f: number) => Float64Array.from({ length: n }, (_, i) => Math.sin((2 * Math.PI * f * i) / fs));
    const rmsMid = (y: Float64Array) => Math.sqrt(y.slice(512, -512).reduce((s, v) => s + v * v, 0) / (n - 1024));
    // a constant offset and a 100 Hz tone are rejected, a 3.5 kHz tone passes at ~unit gain
    // (filtfilt squares the magnitude response, so in-band gain stays ~1, out-of-band drops fast)
    const dc = new Float64Array(n).fill(2.5);
    expect(Math.max(...sosfiltfilt(demo.filter, dc).map(Math.abs))).toBeLessThan(1e-6);
    expect(rmsMid(sosfiltfilt(demo.filter, tone(100)))).toBeLessThan(1e-6);
    expect(rmsMid(sosfiltfilt(demo.filter, tone(3500))) / Math.SQRT1_2).toBeCloseTo(1, 2);
  });

  it("the envelope of an amplitude-modulated 3.5 kHz carrier is its modulation", () => {
    const fs = demo.fs_hz;
    const n = 4096;
    const fm = (30 * fs) / n; // on a bin
    const am = (i: number) => 1 + 0.5 * Math.cos((2 * Math.PI * fm * i) / fs);
    const x = Float64Array.from({ length: n }, (_, i) => am(i) * Math.cos((2 * Math.PI * 3500 * i) / fs));
    const env = envelope(x, demo.filter);
    for (let i = 600; i < n - 600; i += 97) expect(env[i]).toBeCloseTo(am(i), 2);
    const { freqs, amp } = envelopeSpectrum(x, fs, demo.filter);
    let k = 1;
    for (let i = 1; i < amp.length; i++) if (amp[i]! > amp[k]!) k = i;
    expect(freqs[k]).toBeCloseTo(fm, 9);
  });
});
