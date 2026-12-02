import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { decodeF32, defectFrequencies, envelope, envelopeSpectrum, extractFeatures, fft, fftSpectrum } from "../src/dsp";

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
