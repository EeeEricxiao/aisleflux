"""Held-out lifelong tasks on eight public Moving AI layouts.

Only --download accesses the network. Verified map archives stay outside the
package. Scenario files are deliberately unused: the workload is lifelong.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from aisleflux import Layout, weights
from aisleflux.audit import audit
from aisleflux.maps import generate

MAPS = json.loads(Path(__file__).with_name("maps.json").read_text(encoding="utf8"))
BASE = "https://www.movingai.com/benchmarks/mapf/"
SEEDS = tuple(range(2026122700, 2026122716))
FILLS = (10, 25, 40)
POLICIES = ("plain", "pibt", "keep", "lane", "linear", "memoryless", "undrained", "neural")
WARMUP = 256
MEASURE = 1024


@dataclass(frozen=True)
class Trial:
    map: str
    fill: int
    seed: int
    policy: str
    warmup: int = WARMUP
    steps: int = MEASURE


def read_map(directory: Path, name: str, download: bool = False) -> Layout:
    if name not in MAPS:
        raise ValueError("Unknown benchmark layout")
    path = directory / (name + ".map.zip")
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(BASE + path.name, timeout=60) as response:
            data = response.read(1_000_001)
        if len(data) > 1_000_000:
            raise ValueError("Unexpected map archive size")
        candidate = path.with_suffix(".part")
        candidate.write_bytes(data)
    else:
        candidate = path
    with zipfile.ZipFile(candidate) as archive, archive.open(name + ".map") as fp:
        raw = fp.read(65536)
    if hashlib.sha256(raw).hexdigest() != MAPS[name]:
        raise ValueError(f"Unexpected contents of {name}.map")
    if candidate != path:
        candidate.replace(path)
    rows = raw.decode("ascii").splitlines()
    if rows[0] != "type octile" or rows[3] != "map":
        raise ValueError("Invalid octile file")
    return Layout([row.translate(str.maketrans("@T", "##")) for row in rows[4:]])


def options(label):
    if label not in POLICIES:
        raise ValueError(label)
    if label == "plain":
        return dict(policy="pibt", drain=False)
    if label == "undrained":
        return dict(policy="neural", drain=False)
    if label == "memoryless":
        w = weights()
        # Zero the six decaying traffic features in both the skip and MLP paths.
        # Last movement and time since progress remain available.
        w[24:30] = 0
        w[32:-8].reshape(32, 8)[24:30, :] = 0
        return dict(policy="neural", params=w)
    return dict(policy=label)


def run_case(layout: Layout, t: Trial, *, params=None):
    k = round(layout.free * t.fill / 100)
    recipe = options(t.policy)
    if params is not None:
        if t.policy not in ("linear", "neural"):
            raise ValueError("Custom parameters require a learned policy")
        recipe["params"] = params
    sim = layout.start(k, seed=t.seed, **recipe)
    prefix = sim.run(t.warmup, record=True)
    before = sim.stats
    suffix = sim.run(t.steps, record=True)
    after = sim.stats
    # Audit the complete trajectory, seeded workload, and scoring window.
    trace = np.concatenate((prefix[:-1], suffix), axis=0)
    report = audit(layout.rows, trace, seed=t.seed, warmup=t.warmup)
    if (report.jobs, report.waits, report.max_age) != (
        after.jobs - before.jobs,
        after.waits - before.waits,
        after.max_age,
    ):
        raise RuntimeError(f"Trace disagrees with counters for {t}")
    result = asdict(t)
    result.update(
        robots=k,
        free=layout.free,
        jobs=report.jobs,
        work=after.work - before.work,
        progress=after.progress - before.progress,
        waits=report.waits,
        inactive=report.inactive,
        end_age_p95=report.end_age_p95,
        max_age=report.max_age,
        longest_wait=report.longest_wait,
        inheritances=after.inheritances - before.inheritances,
        backtracks=after.backtracks - before.backtracks,
        blocked=after.blocked - before.blocked,
        peak_depth=after.peak_depth,
        trace_sha256=hashlib.sha256(trace.astype("<u2", copy=False)).hexdigest(),
    )
    return result


def suite(
    output: Path, directory: Path, workers: int = 4, download: bool = False, smoke: bool = False
):
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    writer = None
    maps = ["racks", "scatter"] if smoke else MAPS
    count = 0
    with (
        output.open("x", newline="", encoding="utf8") as stream,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for name in maps:
            g = generate(name) if smoke else read_map(directory, name, download)
            trials = [
                Trial(name, f, s, p, 16 if smoke else WARMUP, 64 if smoke else MEASURE)
                for f, s, p in product(FILLS, SEEDS[:2] if smoke else SEEDS, POLICIES)
            ]
            for row in pool.map(lambda t, g=g: run_case(g, t), trials):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                count += 1
                if count % 64 == 0:
                    stream.flush()
                    print(
                        f"{count:4d} traces verified, {name}, {time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--maps", type=Path, default=Path("data"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--download", action="store_true", help="Fetch missing public maps")
    p.add_argument("--smoke", action="store_true", help="Two small synthetic layouts only")
    args = p.parse_args()
    print(
        suite(args.output, args.maps, args.workers, args.download, args.smoke),
        "verified trials",
    )


if __name__ == "__main__":
    main()
