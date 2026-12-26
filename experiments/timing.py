"""Single-caller wall clock latency. One Python call per tick, without recording."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .benchmark import MEASURE, SEEDS, WARMUP, options, read_map
from .train import dump

SIZES = (
    ("empty-32-32", 10),
    ("random-64-64-20", 25),
    ("warehouse-10-20-10-2-1", 25),
    ("warehouse-10-20-10-2-2", 40),
)
CHOICES = ("pibt", "linear", "neural")


def measure(data: Path, trials: Path, repetitions: int = 3):
    with trials.open(encoding="utf8") as f:
        reference = {
            (r["map"], int(r["fill"]), int(r["seed"]), r["policy"]): r
            for r in csv.DictReader(f)
        }
    results = []
    for name, fill in SIZES:
        start = perf_counter_ns()
        g = read_map(data, name)
        setup = (perf_counter_ns() - start) / 1e6
        n = round(g.free * fill / 100)
        print(name, n, "robots", flush=True)
        times = {p: [] for p in CHOICES}
        for r, seed in enumerate(SEEDS[:repetitions]):
            order = CHOICES[r % len(CHOICES) :] + CHOICES[: r % len(CHOICES)]
            for p in order:
                s = g.start(n, seed=seed, **options(p))
                s.run(WARMUP)
                before = s.stats
                for _ in range(MEASURE):
                    start = perf_counter_ns()
                    s.run(1)
                    elapsed = perf_counter_ns() - start
                    times[p].append(elapsed)
                expected = reference[name, fill, seed, p]
                after = s.stats
                for attr in (
                    "jobs",
                    "work",
                    "progress",
                    "waits",
                    "backtracks",
                    "inheritances",
                    "blocked",
                ):
                    if getattr(after, attr) - getattr(before, attr) != int(expected[attr]):
                        raise ValueError(f"Metrics differ for {name}, {p}, {seed}, {attr}")
        row = dict(map=name, fill=fill, robots=n, setup_ms=round(setup, 2), policies={})
        for p, samples in times.items():
            values = np.array(samples) * 1e-3
            row["policies"][p] = dict(
                samples=len(values),
                median_us=round(float(np.median(values)), 3),
                p95_us=round(float(np.percentile(values, 95)), 3),
            )
        print(row["policies"], flush=True)
        results.append(row)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=Path("data"))
    p.add_argument("--trials", type=Path, default=Path("results/trials.csv"))
    p.add_argument("--out", type=Path, default=Path("runs/timing.json"))
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    dump(args.out, measure(args.maps, args.trials))
