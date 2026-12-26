"""Simulate a warehouse, audit a portable replay, or reproduce it byte for byte."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .core import DIRECTIONS, FEATURES, POLICIES, Layout
from .maps import FAMILIES, generate
from .replay import Replay


def simulate(args):
    layout = (
        Layout.read(args.layout)
        if args.layout
        else generate(args.family, width=args.width, height=args.height, seed=args.map_seed)
    )
    drain = not args.no_drain
    s = layout.start(args.robots, seed=args.seed, policy=args.policy, drain=drain)
    if args.watch is not None:
        if args.ticks == 0:
            raise ValueError("Watching requires at least one tick")
        s.watch(args.watch)
    frames = s.run(args.ticks, record=True)
    replay = Replay(layout.rows, args.seed, args.policy, drain, frames)
    report = replay.audit(args.warmup)
    data = {
        "policy": args.policy,
        "drain": drain,
        "seed": args.seed,
        "episode": asdict(s.stats),
        "verified_window": {**asdict(report), "jobs_per_tick": report.throughput},
    }
    if args.watch is not None:
        proposals = {}
        for d, (tile, available, score, executed, *f) in zip(
            DIRECTIONS, s.inspect().tolist(), strict=True
        ):
            if tile != -1:
                proposals[d] = {
                    "tile": tile,
                    "available": bool(available),
                    "executed": bool(executed),
                    "score": score,
                    "features": {k: v / 32 for k, v in zip(FEATURES, f, strict=True)},
                }
        data["last_decision"] = {"robot": args.watch, "actions": proposals}
    if args.save:
        replay.save(args.save)
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="simulate and independently audit every transition")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--layout", type=Path, help="ASCII grid or a Moving AI octile file")
    source.add_argument("--family", choices=FAMILIES, default="racks")
    run.add_argument("--map-seed", type=int, default=0)
    run.add_argument("--width", type=int, default=22)
    run.add_argument("--height", type=int, default=18)
    run.add_argument("--robots", type=int, default=72)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--ticks", type=int, default=512)
    run.add_argument("--warmup", type=int, default=0)
    run.add_argument("--policy", choices=POLICIES, default="neural")
    run.add_argument("--no-drain", action="store_true")
    run.add_argument(
        "--watch", type=int, help="inspect the final decision for a zero-based robot index"
    )
    run.add_argument("--save", type=Path, help="new .aflux replay file")
    check = commands.add_parser("audit", help="independent motion and job checks")
    check.add_argument("file", type=Path)
    check.add_argument("--warmup", type=int, default=0)
    check.add_argument(
        "--reproduce", action="store_true", help="also rerun and require identical frames"
    )
    args = p.parse_args(argv)
    try:
        if args.command == "run":
            output = simulate(args)
        else:
            replay = Replay.load(args.file)
            result = replay.audit(args.warmup)
            output = {"verified_window": {**asdict(result), "jobs_per_tick": result.throughput}}
            if args.reproduce:
                replay.reproduce()
                output["reproduced"] = True
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
