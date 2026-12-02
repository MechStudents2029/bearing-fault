// Browser port of the bits of bearing_fault.features the demo needs. Every function mirrors
// its Python counterpart (named in each comment); test/dsp.test.ts checks the outputs
// against values exported from the Python pipeline (test/fixture.json).

/** In-place iterative radix-2 complex FFT. Length must be a power of two. */
export function fft(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  if (n !== im.length || (n & (n - 1)) !== 0) throw new Error("fft: length must be a power of two");
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j]!, re[i]!];
      [im[i], im[j]] = [im[j]!, im[i]!];
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const tr = re[b]! * cr - im[b]! * ci;
        const ti = re[b]! * ci + im[b]! * cr;
        re[b] = re[a]! - tr;
        im[b] = im[a]! - ti;
        re[a] = re[a]! + tr;
        im[a] = im[a]! + ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] = re[i]! / n;
      im[i] = im[i]! / n;
    }
  }
}

const mean = (x: ArrayLike<number>): number => {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i]!;
  return s / x.length;
};

/** Periodic Hann window, scipy.signal.get_window("hann", n, fftbins=True). */
export function hann(n: number): Float64Array {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  return w;
}

/** features.fft_spectrum: single-sided, Hann-tapered, coherent-gain corrected amplitude. */
export function fftSpectrum(x: ArrayLike<number>, fs: number): { freqs: Float64Array; amp: Float64Array } {
  const n = x.length;
  const w = hann(n);
  const m = mean(x);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  let wsum = 0;
  for (let i = 0; i < n; i++) {
    re[i] = (x[i]! - m) * w[i]!;
    wsum += w[i]!;
  }
  fft(re, im);
  const nb = Math.floor(n / 2) + 1;
  const amp = new Float64Array(nb);
  const freqs = new Float64Array(nb);
  for (let k = 0; k < nb; k++) {
    amp[k] = (Math.hypot(re[k]!, im[k]!) / wsum) * (k === 0 ? 1 : 2);
    freqs[k] = (k * fs) / n;
  }
  if (n % 2 === 0) amp[nb - 1] = amp[nb - 1]! / 2;
  return { freqs, amp };
}

export interface FilterSpec {
  sos: number[][]; // [b0, b1, b2, a0, a1, a2] per section, a0 = 1
  zi: number[][]; // scipy.signal.sosfilt_zi(sos)
  padlen: number;
}

/** scipy.signal.sosfilt (direct form II transposed), with per-section initial state. */
export function sosfilt(sos: number[][], x: Float64Array, zi: number[][]): Float64Array {
  let y = Float64Array.from(x);
  sos.forEach((s, k) => {
    const [b0, b1, b2, , a1, a2] = s as [number, number, number, number, number, number];
    let z0 = zi[k]![0]!;
    let z1 = zi[k]![1]!;
    const out = new Float64Array(y.length);
    for (let i = 0; i < y.length; i++) {
      const xi = y[i]!;
      const yi = b0 * xi + z0;
      z0 = b1 * xi - a1 * yi + z1;
      z1 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
    y = out;
  });
  return y;
}

/** scipy.signal.sosfiltfilt with its default odd extension of length padlen. */
export function sosfiltfilt(spec: FilterSpec, x: ArrayLike<number>): Float64Array {
  const n = x.length;
  const p = spec.padlen;
  if (n <= p) throw new Error("sosfiltfilt: signal shorter than padlen");
  const ext = new Float64Array(n + 2 * p);
  for (let i = 0; i < p; i++) ext[i] = 2 * x[0]! - x[p - i]!;
  for (let i = 0; i < n; i++) ext[p + i] = x[i]!;
  for (let i = 0; i < p; i++) ext[p + n + i] = 2 * x[n - 1]! - x[n - 2 - i]!;
  const scaled = (v: number) => spec.zi.map((z) => z.map((c) => c * v));
  const fwd = sosfilt(spec.sos, ext, scaled(ext[0]!));
  fwd.reverse();
  const bwd = sosfilt(spec.sos, fwd, scaled(fwd[0]!));
  bwd.reverse();
  return bwd.slice(p, p + n);
}

/** features.envelope: |analytic signal| of the band-passed, mean-removed signal (scipy.signal.hilbert). */
export function envelope(x: ArrayLike<number>, spec: FilterSpec): Float64Array {
  const m = mean(x);
  const centred = Float64Array.from(x, (v) => v - m);
  const xf = sosfiltfilt(spec, centred);
  const n = xf.length;
  const re = Float64Array.from(xf);
  const im = new Float64Array(n);
  fft(re, im);
  // h: 1 at DC (and Nyquist for even n), 2 for positive frequencies, 0 for negative.
  for (let k = 1; k < n; k++) {
    const h = k < n / 2 ? 2 : k === n / 2 ? 1 : 0;
    re[k] = re[k]! * h;
    im[k] = im[k]! * h;
  }
  fft(re, im, true);
  const env = new Float64Array(n);
  for (let i = 0; i < n; i++) env[i] = Math.hypot(re[i]!, im[i]!);
  return env;
}

/** features.envelope_spectrum. */
export function envelopeSpectrum(x: ArrayLike<number>, fs: number, spec: FilterSpec) {
  return fftSpectrum(envelope(x, spec), fs);
}

export interface Geometry {
  n_balls: number;
  ball_diameter_in: number;
  pitch_diameter_in: number;
  contact_angle_deg: number;
}

/** features.defect_frequencies (outer race stationary). */
export function defectFrequencies(g: Geometry, shaftHz: number): Record<"FTF" | "BPFO" | "BPFI" | "BSF", number> {
  const r = (g.ball_diameter_in / g.pitch_diameter_in) * Math.cos((g.contact_angle_deg * Math.PI) / 180);
  return {
    FTF: (shaftHz / 2) * (1 - r),
    BPFO: ((g.n_balls * shaftHz) / 2) * (1 - r),
    BPFI: ((g.n_balls * shaftHz) / 2) * (1 + r),
    BSF: ((g.pitch_diameter_in * shaftHz) / (2 * g.ball_diameter_in)) * (1 - r * r),
  };
}

/** features.band_energy: sum of amp^2 within k*centre +/- halfWidth, k = 1..harmonics. */
export function bandEnergy(freqs: Float64Array, amp: Float64Array, centre: number, halfWidth: number, harmonics: number): number {
  let total = 0;
  for (let k = 1; k <= harmonics; k++) {
    const c = k * centre;
    for (let i = 0; i < freqs.length; i++) {
      if (freqs[i]! >= c - halfWidth && freqs[i]! <= c + halfWidth) total += amp[i]! ** 2;
    }
  }
  return total;
}

export type Features = Record<
  "rms" | "peak" | "crest_factor" | "kurtosis" | "skewness" | "env_ftf" | "env_bpfo" | "env_bpfi" | "env_bsf",
  number
>;

/** features.extract_features: time statistics + normalised envelope defect-band energies. */
export function extractFeatures(
  x: ArrayLike<number>,
  fs: number,
  shaftHz: number,
  g: Geometry,
  spec: FilterSpec,
  halfWidth = 2,
  harmonics = 3,
): Features {
  const n = x.length;
  const m = mean(x);
  let s2 = 0;
  let s3 = 0;
  let s4 = 0;
  let sq = 0;
  let pk = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    const d = v - m;
    s2 += d * d;
    s3 += d * d * d;
    s4 += d * d * d * d;
    sq += v * v;
    pk = Math.max(pk, Math.abs(v));
  }
  const m2 = s2 / n;
  const rms = Math.sqrt(sq / n);
  const { freqs, amp } = envelopeSpectrum(x, fs, spec);
  let tot = 0;
  for (let i = 1; i < amp.length; i++) tot += amp[i]! ** 2;
  tot = tot || 1;
  const df = defectFrequencies(g, shaftHz);
  const e = (c: number) => bandEnergy(freqs, amp, c, halfWidth, harmonics) / tot;
  return {
    rms,
    peak: pk,
    crest_factor: pk / rms,
    kurtosis: s4 / n / (m2 * m2),
    skewness: s3 / n / m2 ** 1.5,
    env_ftf: e(df.FTF),
    env_bpfo: e(df.BPFO),
    env_bpfi: e(df.BPFI),
    env_bsf: e(df.BSF),
  };
}

/** Decode the little-endian float32 base64 blobs written by scripts/export_demo.py. */
export function decodeF32(b64: string): Float32Array {
  const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}
