"""Export a single fixed policy per architecture, using validation data only."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from aisleflux import PARAMETERS

from .train import Config, dump

SEEDS = (41, 97, 173)


def select(source: Path, destination: Path):
    histories = {}
    for policy in PARAMETERS:
        winners = []
        for seed in SEEDS:
            folder = source / f"drain-{policy}-{seed}"

            def read(name, folder=folder):
                return json.loads((folder / f"{name}.json").read_text(encoding="utf8"))

            cfg = read("config")
            if asdict(Config(policy=policy, seed=seed, workers=cfg["workers"])) != cfg:
                raise ValueError(f"Unexpected schedule for {folder}")
            history = read("history")
            if [r["generation"] for r in history] != list(range(0, 641, 40)):
                raise ValueError(f"Incomplete validation history for {folder}")
            winner = max(history, key=lambda entry: entry["relative_jobs"])
            if winner != read("selection"):
                raise ValueError(f"Selection inconsistent for {folder}")
            model = read("best")
            if (model["abi"], model["policy"], model["scale"], len(model["weights"])) != (
                1,
                policy,
                256,
                PARAMETERS[policy],
            ):
                raise ValueError(f"Unexpected model format for {folder}")
            winners.append((winner["relative_jobs"], seed, winner, model))
            histories[f"{policy}-{seed}"] = {"config": cfg, "history": history}
        _, seed, selection, params = max(winners, key=lambda item: item[0])
        folder = destination / "src" / "aisleflux" / "models"
        folder.mkdir(exist_ok=True, parents=True)
        params.update(seed=seed, generation=selection["generation"])
        dump(folder / f"{policy}.json", params)
        print(policy, seed, selection)
    for seed in SEEDS:
        if (
            len(
                {histories[f"{p}-{seed}"]["history"][-1]["train_decisions"] for p in PARAMETERS}
            )
            != 1
        ):
            raise ValueError("Training budget mismatch")
    results = destination / "results"
    results.mkdir(exist_ok=True, parents=True)
    dump(results / "training.json", {"numpy": np.__version__, "runs": histories})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    select(args.source, args.destination)
