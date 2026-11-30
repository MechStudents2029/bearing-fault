#!/usr/bin/env python3
"""Download CWRU files: --set day1 (0 hp only) or --set day2 (default; 0-3 hp loads).

Both sets are normal + 0.007in IR / ball / OR@6, 12k drive end.

Files are public .mat files from the Case Western Reserve University Bearing Data Center
(https://engineering.case.edu/bearingdatacenter). No login or API key is required.

Usage: python scripts/download_cwru.py [--out data] [--set day1|day2]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bearing_fault.data import DEFAULT_DATA_DIR, FILE_SETS  # noqa: E402


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "bearing-fault/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 16):
            fh.write(chunk)
    tmp.rename(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    ap.add_argument("--set", choices=sorted(FILE_SETS), default="day2", help="which file set to fetch")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in FILE_SETS[args.set]:
        dest = args.out / f.filename
        if dest.exists() and not args.force:
            print(f"skip  {f.filename:8s} {f.name:10s} (exists)")
            continue
        print(f"fetch {f.filename:8s} {f.name:10s} <- {f.url}")
        download(f.url, dest)
        print(f"      {dest.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
