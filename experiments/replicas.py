"""Post-hoc training-seed sensitivity, separate from the fixed primary evaluation.

The released models were both selected from run 173. Reuse its two complete
trial groups. Evaluate the validation winners of every remaining run without
changing the deployed policies or the primary analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from aisleflux import PARAMETERS

from .benchmark import FILLS, MAPS, SEEDS, Trial, read_map, run_case
from .report import CELLS, compare, read
from .select import SEEDS as FITS
from .train import dump

PRIMARY = 173
REPLICAS = tuple(s for s in FITS if s != PRIMARY)


def export(source, dest):
    saved = {}
    for fit, p in product(REPLICAS, PARAMETERS):
        run = source / f"drain-{p}-{fit}"
        params = json.loads((run / "best.json").read_text(encoding="utf8"))
        winner = json.loads((run / "selection.json").read_text(encoding="utf8"))
        saved[f"{p}-{fit}"] = dict(**params, seed=fit, generation=winner["generation"])
    dump(dest, saved)


def replicate(directory, params, output, workers):
    with (
        output.open("x", encoding="utf8", newline="") as f,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        writer = None
        for name in MAPS:
            layout = read_map(directory, name)
            cases = product(FILLS, SEEDS, REPLICAS, PARAMETERS)

            def run(case, layout=layout, name=name):
                fill, seed, fit, p = case
                trial = Trial(name, fill, seed, p)
                record = run_case(layout, trial, params=params[f"{p}-{fit}"]["weights"])
                return {"training_seed": fit, **record}

            for record in pool.map(run, cases):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=tuple(record), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(record)
            f.flush()
            print(name, "replicas verified", flush=True)


def analyze(primary, extra):
    main = read(primary)
    jobs = {}
    with extra.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            k = (
                int(r["training_seed"]),
                r["policy"],
                (r["map"], int(r["fill"])),
                int(r["seed"]),
            )
            if k in jobs or int(r["steps"]) != 1024 or int(r["warmup"]) != 256:
                raise ValueError("Invalid replica manifest")
            jobs[k] = int(r["jobs"])
    if set(jobs) != set(product(REPLICAS, PARAMETERS, CELLS, SEEDS)):
        raise ValueError("Incomplete replica manifest")
    picks = np.random.default_rng(90210).integers(len(SEEDS), size=(10000, len(SEEDS)))
    results = {}
    for fit in FITS:
        data = {"pibt": main["pibt"]["jobs"]}
        for p in PARAMETERS:
            if fit == PRIMARY:
                data[p] = main[p]["jobs"]
            else:
                data[p] = np.array([[jobs[fit, p, cell, s] for s in SEEDS] for cell in CELLS])
        results[str(fit)] = {
            p: compare(data["neural"], data[p], picks) for p in ("pibt", "linear")
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=Path("data"))
    parser.add_argument("--params", type=Path, default=Path("results/replicas.json"))
    parser.add_argument(
        "--source", type=Path, help="export additional validation winners from training runs"
    )
    parser.add_argument("--primary", type=Path, default=Path("results/trials.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/replicas.csv"))
    parser.add_argument("--check", action="store_true", help="only recompute statistics")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.source:
        export(args.source, args.params)
    if not args.check:
        params = json.loads(args.params.read_text(encoding="utf8"))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        replicate(args.maps, params, args.output, args.workers)
    for fit, stats in analyze(args.primary, args.output).items():
        for p, comparison in stats.items():
            print(fit, p, comparison["median_pct"], comparison["ci95_pct"], comparison["wins"])


if __name__ == "__main__":
    main()
