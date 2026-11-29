#!/usr/bin/env python3
"""Day 1 sanity check on real CWRU data: time stats + envelope-spectrum peaks vs defect freqs.

Usage: python scripts/inspect_day1.py [--data data] [--seg 12000]
Prints a markdown table; nothing is written to disk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bearing_fault import features as F  # noqa: E402
from bearing_fault.data import DEFAULT_DATA_DIR, load_day1  # noqa: E402

BAND = (2000.0, 5000.0)  # band-pass before envelope (Hz); below Nyquist of the 12 kHz data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--seg", type=int, default=12_000, help="samples per segment for stats")
    args = ap.parse_args()

    recs = load_day1(args.data)
    print("| file | label | samples @12k | RPM (file) | RMS (g) | kurtosis (median of segs) | crest | env peak 20-400 Hz | peak / median (20-400 Hz) | nearest candidate line |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        fs = r.fs
        x = r.de
        segs = F.segment(x, args.seg)
        kurt = float(np.median(F.kurtosis(segs)))
        crest = float(np.median(F.crest_factor(segs)))
        df = F.defect_frequencies(F.CWRU_DRIVE_END, r.shaft_hz)
        fe, ae = F.envelope_spectrum(x, fs, band=BAND)
        pk = F.peak_frequency(fe, ae, 20, 400)
        cands = {(f"{h}x {k}" if h > 1 else k): h * v for k, v in df.items() for h in (1, 2, 3)}
        cands.update({f"{k}x shaft": k * r.shaft_hz for k in range(1, 9)})
        m = (fe >= 20) & (fe <= 400)
        prom = float(ae[m].max() / np.median(ae[m]))
        name, val = min(cands.items(), key=lambda kv: abs(kv[1] - pk))
        print(
            f"| {r.meta.filename} | {r.meta.label} ({r.meta.name}) | {x.size} | {r.rpm:.0f} | "
            f"{F.rms(x):.4f} | {kurt:.2f} | {crest:.2f} | {pk:.2f} Hz | {prom:.1f} | {name} = {val:.2f} Hz |"
        )
    print()
    print("Normalised envelope-spectrum energy in +/-2 Hz around k*f, k=1..3 (band-pass "
          f"{BAND[0]:.0f}-{BAND[1]:.0f} Hz, whole record):")
    print()
    print("| file | label | BPFO | BPFI | BSF | FTF | largest |")
    print("|---|---|---|---|---|---|---|")
    for r in recs:
        e = F.defect_band_energies(r.de, r.fs, r.shaft_hz, band=BAND)
        print(f"| {r.meta.filename} | {r.meta.label} | {e['BPFO']:.4f} | {e['BPFI']:.4f} | "
              f"{e['BSF']:.4f} | {e['FTF']:.4f} | {max(e, key=e.get)} |")
    r0 = recs[0]
    print()
    print(f"Defect frequencies at {r0.rpm:.0f} rpm (shaft {r0.shaft_hz:.2f} Hz):",
          {k: round(float(v), 2) for k, v in F.defect_frequencies(F.CWRU_DRIVE_END, r0.shaft_hz).items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
