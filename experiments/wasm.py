"""Compile a standalone SIMD WebAssembly planner and check all outputs against native C."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from dataclasses import astuple
from pathlib import Path

import numpy as np

from aisleflux import POLICIES, Layout, weights
from aisleflux.audit import audit
from aisleflux.maps import FAMILIES, generate

ROOT = Path(__file__).resolve().parents[1]


def compile_wasm(zig: str, dest: Path):
    flags = [
        "cc",
        "-target",
        "wasm32-freestanding",
        "-std=c17",
        "-O3",
        "-msimd128",
        "-ffreestanding",
        "-fno-stack-protector",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-nostdlib",
        "-Wl,--no-entry",
        "-Wl,--export-memory",
        "-Wl,--strip-all",
        "-Wl,--export-dynamic",
        "-Wl,--export=__heap_base",
        "-Wl,-z,stack-size=131072",
    ]
    dest.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [zig, *flags, "native/aisleflux.c", "-o", str(dest.resolve())], cwd=ROOT, check=True
    )


def models():
    return {p: weights(p).tolist() for p in ("neural", "linear")}


def episode(g, seed, robots, policy, drain, ticks=97, assignments=None):
    sim = g.start(robots, policy=policy, seed=seed, drain=drain, assignments=assignments)
    watch = seed % robots
    sim.watch(watch)
    frames = np.empty((ticks + 1, robots, 2), dtype="<u2")
    frames[0] = sim.run(0, record=True)[0]
    info = np.empty((ticks, 5, 36), dtype="<i4")
    for t in range(ticks):
        frames[t + 1] = sim.run(1, record=True)[1]
        info[t] = sim.inspect()
    audit(g.rows, frames, seed=seed, assignments=assignments)
    return dict(
        rows=g.rows,
        seed=seed,
        robots=robots,
        policy=policy,
        drain=drain,
        ticks=ticks,
        assignments=assignments,
        watch=watch,
        stats=astuple(sim.stats),
        frames=hashlib.sha256(frames).hexdigest(),
        decisions=hashlib.sha256(info).hexdigest(),
    )


def verify(binary: Path):
    cases = []
    for i, f in enumerate(FAMILIES):
        g = generate(f, seed=517 + i)
        for j, p in enumerate(POLICIES):
            cases.append(
                episode(
                    g,
                    (0, 2**31 + 27, 2**32 - 1)[j % 3],
                    round(g.free * (j + 1) / 7),
                    p,
                    (i + j) % 2 == 0,
                )
            )
    cases.append(
        episode(
            Layout(["..", ".."]), 1, 4, "neural", True, 128, [[0, 1], [1, 3], [3, 2], [2, 0]]
        )
    )
    cases.append(episode(Layout(["...", "..#"]), 11, 2, "pibt", True, 128, [[1, 2], [2, 0]]))
    n = 1024
    cases.append(
        episode(Layout("." * n), 99, n, "pibt", False, 3, [[j, (j + 1) % n] for j in range(n)])
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps({"models": models(), "cases": cases}), encoding="utf8")
        subprocess.run(
            ["node", str(ROOT / "web/parity.mjs"), str(binary.resolve()), str(path)], check=True
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zig", default="zig")
    p.add_argument("--output", type=Path, default=Path("build/aisleflux.wasm"))
    p.add_argument("--skip-build", action="store_true")
    args = p.parse_args()
    if not args.skip_build:
        compile_wasm(args.zig, args.output)
    verify(args.output)


if __name__ == "__main__":
    main()
