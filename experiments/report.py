"""Validate the full trial manifest and recompute paired summary statistics."""

from __future__ import annotations

import argparse
import csv
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .benchmark import FILLS, MAPS, MEASURE, POLICIES, SEEDS, WARMUP

CELLS = tuple(product(MAPS, FILLS))
METRICS = (
    "jobs",
    "work",
    "waits",
    "inactive",
    "end_age_p95",
    "max_age",
    "longest_wait",
    "robots",
    "backtracks",
    "blocked",
    "peak_depth",
    "progress",
    "inheritances",
    "free",
)


def read(path: Path):
    rows = {}
    with path.open(encoding="utf8", newline="") as handle:
        for r in csv.DictReader(handle):
            name, fill, seed, p = r["map"], int(r["fill"]), int(r["seed"]), r["policy"]
            key = ((name, fill), seed, p)
            if key in rows:
                raise ValueError(f"Duplicate trial {key}")
            if (int(r["warmup"]), int(r["steps"])) != (WARMUP, MEASURE):
                raise ValueError(f"Different scoring window {key}")
            if not re.fullmatch("[0-9a-f]{64}", r["trace_sha256"]):
                raise ValueError(f"Missing trace digest {key}")
            values = {metric: int(r[metric]) for metric in METRICS}
            n = values["robots"]
            if not 0 < n <= 4096 or n != round(values["free"] * fill / 100):
                raise ValueError(f"Incorrect fleet size {key}")
            if (
                any(x < 0 for k, x in values.items() if k != "progress")
                or values["jobs"] + values["waits"] > n * MEASURE
                or values["inactive"] > n
                or values["max_age"] > WARMUP + MEASURE
                or values["end_age_p95"] > values["max_age"]
                or values["peak_depth"] >= n
                or values["backtracks"] > values["inheritances"]
            ):
                raise ValueError(f"Out of bounds {key}")
            rows[key] = [values[m] for m in METRICS]
    expected = set(product(CELLS, SEEDS, POLICIES))
    if expected != set(rows):
        raise ValueError(
            f"Incomplete manifest, {len(expected ^ set(rows))} missing or extra trials"
        )
    arrays = {}
    for p in POLICIES:
        values = np.array([[rows[cell, s, p] for s in SEEDS] for cell in CELLS])
        arrays[p] = dict(zip(METRICS, values.transpose(2, 0, 1), strict=True))
        if np.any(arrays[p]["robots"] != arrays["plain"]["robots"][:, :1]):
            raise ValueError("Mismatched paired fleets")
    return arrays


def compare(a, b, picks):
    """Median over map-fill groups. Seed clusters are resampled jointly."""

    def relative(x, y):
        return 100 * ((x + 1) / (y + 1) - 1)

    point = relative(a.mean(axis=1), b.mean(axis=1))
    samples = relative(a[:, picks].mean(axis=2), b[:, picks].mean(axis=2))
    bounds = np.percentile(np.median(samples, axis=0), [2.5, 97.5])
    return {
        "median_pct": float(np.median(point)),
        "ci95_pct": bounds.tolist(),
        "wins": int((point > 0).sum()),
        "ties": int((point == 0).sum()),
        "per_cell_pct": point.tolist(),
    }


def summary(arrays):
    picks = np.random.default_rng(90210).integers(len(SEEDS), size=(10000, len(SEEDS)))
    data = {}
    for p, v in arrays.items():
        n = v["robots"]
        data[p] = {
            "mean_jobs_per_tick": float(v["jobs"].mean() / MEASURE),
            "work_per_robot_tick": float((v["work"] / n).mean() / MEASURE),
            "wait_rate": float((v["waits"] / n).mean() / MEASURE),
            "inactive_rate": float((v["inactive"] / n).mean()),
            "end_age_p95": float(v["end_age_p95"].mean()),
            "jobs_per_tick_by_cell": (v["jobs"].mean(axis=1) / MEASURE).tolist(),
            "gridlocked_windows": int(np.count_nonzero(v["jobs"] == 0)),
        }
    contrasts = {
        p: compare(arrays["neural"]["jobs"], arrays[p]["jobs"], picks)
        for p in POLICIES
        if p != "neural"
    }
    count = int(arrays["plain"]["robots"].sum()) * len(POLICIES)
    return {
        "cells": list(CELLS),
        "policies": data,
        "neural_vs": contrasts,
        "trials": len(CELLS) * len(SEEDS) * len(POLICIES),
        "verified_moves": count * (MEASURE + WARMUP),
        "measured_moves": count * MEASURE,
    }


def render(values):
    return json.dumps(values, sort_keys=True, indent=2, allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/trials.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stats = summary(read(args.csv))
    content = render(stats)
    if args.check:
        if args.output.read_text(encoding="utf8") != content:
            raise SystemExit("Summary is stale. Rerun python -m experiments.report")
    else:
        args.output.write_text(content, encoding="utf8")
    for p, v in stats["neural_vs"].items():
        print(p, round(v["median_pct"], 3), [round(x, 3) for x in v["ci95_pct"]], v["wins"])
    print(stats["verified_moves"], "audited transitions")


if __name__ == "__main__":
    main()
