"""Numbers quoted in the README's Day 4 section and docs/day4-demo.md must come from the
committed demo export (web/public/demo-data.json) and docs/day2-results.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = json.loads((ROOT / "web" / "public" / "demo-data.json").read_text())
DAY2 = json.loads((ROOT / "docs" / "day2-results.json").read_text())
README = (ROOT / "README.md").read_text()
NOTES = (ROOT / "docs" / "day4-demo.md").read_text()
RECS = {r["name"]: r for r in DEMO["recordings"]}


def score(name: str) -> str:
    r = RECS[name]
    return f"{r['n_correct']}/{r['n_predictions']}"


def wrong(w: dict) -> bool:
    label = next(r["label"] for r in DEMO["recordings"] if r["id"] == w["recording"])
    return any(p["pred"] != label for p in w["predictions"])


@pytest.mark.parametrize("name", ["IR014_0", "IR014_2", "OR014@6_0", "OR014@6_2"])
def test_014_blind_spot_scores(name):
    assert score(name) == "0/29"
    assert "IR014 and OR014@6 at 0 hp and 2 hp: 0/29" in NOTES
    assert "IR014 and OR014@6 at 0 hp and 2 hp score 0/29" in README


def test_other_quoted_recording_scores():
    assert score("B021_2") == "8/29" and "B021 at 2 hp 8/29" in README
    assert f"B021 at 0 hp: {score('B021_0')}; at 2 hp: {score('B021_2')}" in NOTES
    assert f"OR021@6 at 2 hp: {score('OR021@6_2')}" in NOTES
    normal = [r for r in DEMO["recordings"] if r["label"] == "normal"]
    n_ok, n = sum(r["n_correct"] for r in normal), sum(r["n_predictions"] for r in normal)
    assert n_ok == n and f"({n_ok}/{n})" in NOTES


def test_subset_totals_and_pooled_accuracy():
    ok = sum(r["n_correct"] for r in DEMO["recordings"])
    n = sum(r["n_predictions"] for r in DEMO["recordings"])
    assert f"{ok} of {n} out-of-fold predictions correct ({100 * ok / n:.1f} %" in NOTES
    pooled = DAY2["protocols"]["leave_load_and_size_out"]["random_forest"]["pooled"]["accuracy"]
    assert f"in line with the {100 * pooled:.1f} %" in NOTES
    n_wrong = sum(wrong(w) for w in DEMO["windows"])
    assert f"{n_wrong} of the {len(DEMO['windows'])} shipped windows" in NOTES
    assert f"{len(DEMO['recordings'])} recordings" in README


def _range(name_prefix: str, feature: str) -> tuple[float, float]:
    ids = {r["id"] for r in DEMO["recordings"] if re.fullmatch(name_prefix, r["name"])}
    vals = [w["features"][feature] for w in DEMO["windows"] if w["recording"] in ids]
    return min(vals), max(vals)


@pytest.mark.parametrize(
    "prefix,feature,quoted",
    [
        (r"IR014_\d", "env_bpfi", "0.09–0.14"),
        (r"IR0(07|21)_\d", "env_bpfi", "0.24–0.36"),
        (r"IR014_\d", "kurtosis", "19–23"),
        (r"IR0(07|21)_\d", "kurtosis", "5.4–7.9"),
        (r"OR014@6_\d", "env_bpfo", "0.02–0.06"),
        (r"OR007@6_\d", "env_bpfo", "0.45–0.54"),
        (r"Normal_\d", "kurtosis", "2.8–3.0"),
        (r"(OR014@6|B007|B021)_\d", "kurtosis", "2.7–3.6"),
    ],
)
def test_quoted_feature_ranges(prefix, feature, quoted):
    lo, hi = _range(prefix, feature)
    q_lo, q_hi = map(float, quoted.split("–"))
    digits = len(quoted.split("–")[0].split(".")[1]) if "." in quoted else 0
    # the quoted range is the shipped range rounded to the quoted precision
    assert q_lo <= round(lo, digits) + 1e-9 and round(hi, digits) - 1e-9 <= q_hi
    assert abs(q_lo - lo) < 10 ** -digits and abs(q_hi - hi) < 10 ** -digits
    assert quoted in NOTES
