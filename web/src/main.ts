import { decodeF32, defectFrequencies, envelopeSpectrum, extractFeatures, fftSpectrum, type FilterSpec, type Geometry } from "./dsp";

interface Prediction { fold: string; held_out_load_hp: number; held_out_fault_size_in: number; pred: string; proba: number[] }
interface Win { recording: string; window_index: number; start_sample: number; samples_f32_b64: string; features: Record<string, number>; predictions: Prediction[] }
interface Rec { id: string; file: string; name: string; label: string; fault_size_in: number; load_hp: number; rpm: number; shaft_hz: number; native_fs_hz: number; n_windows: number; n_predictions: number; n_correct: number; recording_accuracy: number }
interface Pooled { n: number; accuracy: number; macro_f1: number; recall: Record<string, number>; confusion: number[][]; labels: string[] }
interface Demo {
  fs_hz: number; window_samples: number; labels: string[]; feature_names: string[];
  bearing: Geometry & { name: string }; filter: FilterSpec & { band_hz: [number, number] };
  band_energy: { half_width_hz: number; harmonics: number };
  model: { params: string; inference: string };
  metrics: { source: string; random_forest_pooled: Pooled; random_forest_fold_min_accuracy: number; n_windows_total: number; n_recordings_total: number };
  recordings: Rec[]; windows: Win[];
}

const NAMES: Record<string, string> = { normal: "normal", inner: "inner race", ball: "ball", outer: "outer race" };
const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const color = (lab: string) => css(`--${lab}`);
const pct = (v: number) => `${(100 * v).toFixed(1)} %`;
const $ = (id: string) => document.getElementById(id)!;

const MARKERS: { key: "FTF" | "BPFO" | "BPFI" | "BSF"; color: string; label: string }[] = [
  { key: "BPFO", color: "#4cc3c3", label: "BPFO (outer race)" },
  { key: "BPFI", color: "#f0a742", label: "BPFI (inner race)" },
  { key: "BSF", color: "#c792ea", label: "BSF (ball spin)" },
  { key: "FTF", color: "#8d97a5", label: "FTF (cage)" },
];

type Plot = {
  x: ArrayLike<number>; y: ArrayLike<number>; xmax: number; xmin?: number; xlabel: string;
  vlines?: { x: number; color: string; dash: boolean; label?: string }[]; shade?: [number, number]; lineColor?: string;
};

function draw(canvas: HTMLCanvasElement, p: Plot): void {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const g = canvas.getContext("2d")!;
  g.scale(dpr, dpr);
  const L = 54, R = 10, T = 10, B = 28;
  const xmin = p.xmin ?? 0;
  let ymin = Infinity, ymax = -Infinity;
  for (let i = 0; i < p.x.length; i++) {
    if (p.x[i]! < xmin || p.x[i]! > p.xmax) continue;
    ymin = Math.min(ymin, p.y[i]!); ymax = Math.max(ymax, p.y[i]!);
  }
  if (ymin >= 0) ymin = 0;
  const pad = (ymax - ymin) * 0.05 || 1;
  ymax += pad; if (ymin < 0) ymin -= pad;
  const sx = (v: number) => L + ((v - xmin) / (p.xmax - xmin)) * (W - L - R);
  const sy = (v: number) => T + (1 - (v - ymin) / (ymax - ymin)) * (H - T - B);
  g.clearRect(0, 0, W, H);
  g.font = "11px ui-sans-serif, system-ui, sans-serif";
  g.fillStyle = css("--muted"); g.strokeStyle = "#262c35"; g.lineWidth = 1;
  if (p.shade) { g.fillStyle = "rgba(240,167,66,0.08)"; g.fillRect(sx(p.shade[0]), T, sx(p.shade[1]) - sx(p.shade[0]), H - T - B); g.fillStyle = css("--muted"); }
  for (let k = 0; k <= 5; k++) {
    const xv = xmin + ((p.xmax - xmin) * k) / 5, yv = ymin + ((ymax - ymin) * k) / 4;
    g.beginPath(); g.moveTo(sx(xv), T); g.lineTo(sx(xv), H - B); g.stroke();
    g.textAlign = "center"; g.fillText(xv >= 1000 ? `${(xv / 1000).toFixed(xv % 1000 ? 1 : 0)}k` : `${+xv.toFixed(3)}`, sx(xv), H - B + 14);
    if (k <= 4) { g.beginPath(); g.moveTo(L, sy(yv)); g.lineTo(W - R, sy(yv)); g.stroke(); g.textAlign = "right"; g.fillText(yv.toPrecision(2), L - 6, sy(yv) + 4); }
  }
  g.textAlign = "right"; g.fillText(p.xlabel, W - R, H - 2);
  for (const v of p.vlines ?? []) {
    if (v.x > p.xmax) continue;
    g.strokeStyle = v.color; g.lineWidth = v.dash ? 1 : 1.8; g.globalAlpha = v.dash ? 0.6 : 0.95; g.setLineDash(v.dash ? [4, 4] : []);
    g.beginPath(); g.moveTo(sx(v.x), T); g.lineTo(sx(v.x), H - B); g.stroke();
    if (v.label) { g.fillStyle = v.color; g.textAlign = "left"; g.fillText(v.label, sx(v.x) + 3, T + 10); }
  }
  g.lineWidth = 1;
  g.setLineDash([]); g.globalAlpha = 1;
  g.strokeStyle = p.lineColor ?? "#d7dce3"; g.lineWidth = 1.1; g.beginPath();
  let started = false;
  for (let i = 0; i < p.x.length; i++) {
    if (p.x[i]! < xmin || p.x[i]! > p.xmax) continue;
    const X = sx(p.x[i]!), Y = sy(p.y[i]!);
    if (started) g.lineTo(X, Y); else { g.moveTo(X, Y); started = true; }
  }
  g.stroke();
}

function probRows(labels: string[], proba: number[]): string {
  return labels.map((lab, j) => `<div class="prob"><span>${NAMES[lab]}</span><div class="bar"><div style="width:${100 * proba[j]!}%;background:${color(lab)}"></div></div><span>${(100 * proba[j]!).toFixed(1)}%</span></div>`).join("");
}

async function main(): Promise<void> {
  const D: Demo = await (await fetch("./demo-data.json")).json();
  const q = new URLSearchParams(location.search);
  const first = D.recordings.find((r) => r.id === q.get("rec")) ?? D.recordings.find((r) => r.id === "105")!;
  const state = { label: first.label, size: first.fault_size_in || 0.007, load: first.load_hp, slot: Math.min(Number(q.get("w") ?? 0) || 0, 1) };
  const sizes = [0.007, 0.014, 0.021];
  const loads = [...new Set(D.recordings.map((r) => r.load_hp))].sort();

  const current = (): Rec => D.recordings.find((r) => r.label === state.label && r.load_hp === state.load && (r.label === "normal" || Math.abs(r.fault_size_in - state.size) < 1e-9))!;

  function renderPicker(): void {
    const seg = (name: string, opts: { v: string | number; t: string; on: boolean; dis?: boolean }[]) =>
      `<div class="group"><label>${name}</label><div class="seg">${opts.map((o) => `<button data-k="${name}" data-v="${o.v}" class="${o.on ? "on" : ""}" ${o.dis ? "disabled" : ""}>${o.t}</button>`).join("")}</div></div>`;
    const rec = current();
    const wins = D.windows.filter((w) => w.recording === rec.id);
    $("picker").innerHTML =
      seg("condition", D.labels.map((l) => ({ v: l, t: NAMES[l]!, on: state.label === l }))) +
      seg("fault size", sizes.map((s) => ({ v: s, t: `${s.toFixed(3)}"`, on: state.label !== "normal" && state.size === s, dis: state.label === "normal" }))) +
      seg("motor load", loads.map((l) => ({ v: l, t: `${l} hp`, on: state.load === l }))) +
      seg("window", wins.map((w, i) => ({ v: i, t: `#${w.window_index}`, on: state.slot === i })));
    $("picker").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      const k = b.dataset.k!, v = b.dataset.v!;
      if (k === "condition") state.label = v;
      if (k === "fault size") state.size = Number(v);
      if (k === "motor load") state.load = Number(v);
      if (k === "window") state.slot = Number(v); else if (k !== "window") state.slot = 0;
      render();
    }));
  }

  function render(): void {
    renderPicker();
    const rec = current();
    const win = D.windows.filter((w) => w.recording === rec.id)[state.slot]!;
    history.replaceState(null, "", `?rec=${rec.id}&w=${state.slot}`);
    const x = decodeF32(win.samples_f32_b64);
    const fs = D.fs_hz;

    // ---- live DSP ----
    const t0 = performance.now();
    const t = Float64Array.from(x, (_, i) => (win.start_sample + i) / fs);
    const spec = fftSpectrum(x, fs);
    const envS = envelopeSpectrum(x, fs, D.filter);
    const feats = extractFeatures(x, fs, rec.shaft_hz, D.bearing, D.filter, D.band_energy.half_width_hz, D.band_energy.harmonics);
    const ms = performance.now() - t0;
    const df = defectFrequencies(D.bearing, rec.shaft_hz);

    draw($("wave") as HTMLCanvasElement, { x: t, y: x, xmin: t[0]!, xmax: t[t.length - 1]!, xlabel: "time (s)", lineColor: color(rec.label) });
    draw($("fft") as HTMLCanvasElement, { x: spec.freqs, y: spec.amp, xmax: 6000, xlabel: "Hz", shade: D.filter.band_hz });
    const vlines = MARKERS.flatMap((m) => [1, 2, 3].map((h) => ({ x: h * df[m.key], color: m.color, dash: h > 1, label: h === 1 ? m.key : undefined })));
    draw($("env") as HTMLCanvasElement, { x: envS.freqs, y: envS.amp, xmin: 0, xmax: 600, xlabel: "Hz", vlines });
    $("legend").innerHTML =
      MARKERS.map((m) => `<span><i style="background:${m.color}"></i>${m.label} ${df[m.key].toFixed(1)} Hz</span>`).join("") +
      `<span>shaft ${rec.shaft_hz.toFixed(2)} Hz (${rec.rpm.toFixed(0)} rpm)</span>`;

    // ---- precomputed prediction ----
    const preds = win.predictions;
    const allRight = preds.every((p) => p.pred === rec.label);
    const main = preds[0]!;
    const verdict = preds.length === 1
      ? `Predicted <b style="color:${color(main.pred)}">${NAMES[main.pred]}</b> <span class="tag ${allRight ? "ok" : "bad"}">${allRight ? "correct" : "wrong"}</span>`
      : `Predicted ${[...new Set(preds.map((p) => p.pred))].map((p) => `<b style="color:${color(p)}">${NAMES[p]}</b>`).join(" / ")} <span class="tag ${allRight ? "ok" : "bad"}">${preds.filter((p) => p.pred === rec.label).length}/${preds.length} folds correct</span>`;
    $("result").innerHTML = `
      <div>
        <h2>Recording</h2>
        <div class="verdict">True: <b style="color:${color(rec.label)}">${NAMES[rec.label]}</b>${rec.label !== "normal" ? ` · ${rec.fault_size_in.toFixed(3)}"` : ""} · ${rec.load_hp} hp</div>
        <p class="small">CWRU <code>${rec.file}</code> (${rec.name})${rec.native_fs_hz !== fs ? `, recorded at ${rec.native_fs_hz / 1000} kHz and resampled to 12 kHz` : ""}.
        Window #${win.window_index} of ${rec.n_windows}, samples ${win.start_sample}–${win.start_sample + D.window_samples - 1}.</p>
        <p class="small">Out-of-fold forest on <b>all ${rec.n_windows}</b> windows of this recording: ${rec.n_correct}/${rec.n_predictions} predictions correct (${pct(rec.recording_accuracy)}).</p>
      </div>
      <div>
        <h2>Random forest prediction (precomputed)</h2>
        <div class="verdict">${verdict}</div>
        ${preds.map((p) => `<div class="fold"><div class="small">Fold ${p.fold}: trained without any ${p.held_out_load_hp} hp recording and without the ${p.held_out_fault_size_in.toFixed(3)}" bearings</div>${probRows(D.labels, p.proba)}</div>`).join("")}
      </div>`;

    // ---- features ----
    const rows = D.feature_names.map((k) => {
      const live = feats[k as keyof typeof feats], py = win.features[k]!;
      return `<tr><td>${k}</td><td>${live.toPrecision(5)}</td><td>${py.toPrecision(5)}</td><td>${(Math.abs(live - py) / Math.abs(py)).toExponential(1)}</td></tr>`;
    }).join("");
    $("features").innerHTML = `<h2>Features (the forest's 9 inputs)</h2>
      <table><thead><tr><th>feature</th><th>browser (live, ${ms.toFixed(0)} ms incl. spectra)</th><th>Python pipeline</th><th>rel. diff</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="small">env_* = share of envelope-spectrum energy within ±${D.band_energy.half_width_hz} Hz of the first ${D.band_energy.harmonics} harmonics of each defect frequency, after a ${D.filter.band_hz[0] / 1000}–${D.filter.band_hz[1] / 1000} kHz Butterworth band-pass.
      The demo ships float32 samples; the Python column was computed from the original float64 data, hence the tiny differences.</p>`;
  }

  // ---- committed metrics ----
  const M = D.metrics.random_forest_pooled;
  $("metrics").innerHTML = `<h2>How good is the forest overall? (from ${D.metrics.source})</h2>
    <div class="cols"><div>
      <p>Held out one motor load <b>and</b> one fault size (12 folds, ${M.n} pooled test windows from ${D.metrics.n_recordings_total} recordings):
      accuracy <b>${pct(M.accuracy)}</b>, macro-F1 <b>${pct(M.macro_f1)}</b>, worst fold ${pct(D.metrics.random_forest_fold_min_accuracy)}.</p>
      <p class="small">Recall: ${M.labels.map((l) => `${NAMES[l]} ${pct(M.recall[l]!)}`).join(", ")}. The 0.014" inner- and outer-race bearings are its blind spot (mostly called "ball"); pick them above to see it.</p>
      <p class="small">Model: random forest, ${D.model.params}. Inference: ${D.model.inference}.
      This page shows ${D.recordings.length} recordings (0 hp and 2 hp loads), two windows each: the first window, and the first misclassified window if the recording has one (otherwise its middle window).</p>
    </div><div>
      <table><thead><tr><th>true \\ pred</th>${M.labels.map((l) => `<th>${NAMES[l]}</th>`).join("")}</tr></thead>
      <tbody>${M.confusion.map((row, i) => `<tr><td>${NAMES[M.labels[i]!]}</td>${row.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>
    </div></div>`;

  render();
  let rt = 0;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = window.setTimeout(render, 150); });
}

main().catch((e) => { document.body.insertAdjacentHTML("afterbegin", `<pre style="color:#ef6461">${String(e)}</pre>`); });
