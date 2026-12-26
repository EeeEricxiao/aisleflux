"""Learn a fixed-point edge scorer from closed-loop throughput.

Every member of a mirrored population sees the same scenario panel. Population
rollouts are parallel but the update consumes scores in a fixed order.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from aisleflux import PARAMETERS, Layout
from aisleflux.maps import FAMILIES, generate


@dataclass(frozen=True)
class Config:
    policy: str = "neural"
    seed: int = 41
    generations: int = 640
    pairs: int = 48
    panel: int = 6
    horizon: int = 192
    validate_every: int = 40
    workers: int = 8
    learning_rate: float = 0.018
    sigma: float = 0.085


@dataclass(frozen=True)
class Case:
    layout: Layout
    count: int
    seed: int
    horizon: int
    family: str


def bank(seed: int, per_family: int, validation: bool = False):
    rng = np.random.default_rng(seed)
    return {
        f: [
            generate(
                f,
                width=int(rng.integers(25, 31) if validation else rng.integers(12, 25)),
                height=int(rng.integers(23, 31) if validation else rng.integers(12, 23)),
                seed=int(rng.integers(2**32)),
            )
            for _ in range(per_family)
        ]
        for f in FAMILIES
    }


def panel(layouts, rng: np.random.Generator, n: int, horizon: int, validation: bool = False):
    cases = []
    families = list(FAMILIES)
    for i in range(n):
        if i % len(families) == 0:
            rng.shuffle(families)
        f = families[i % len(families)]
        pool = layouts[f]
        g = pool[int(rng.integers(len(pool)))]
        ratio = (
            (0.12, 0.24, 0.36, 0.48, 0.60)[(i // len(families)) % 5]
            if validation
            else rng.uniform(0.14, 0.62)
        )
        cases.append(Case(g, round(ratio * g.free), int(rng.integers(2**32)), horizon, f))
    return tuple(cases)


def quantize(params: np.ndarray) -> np.ndarray:
    return np.rint(params * 256).clip(-2048, 2048).astype(np.int16)


def evaluate(cases, policy, weights):
    results = []
    for case in cases:
        sim = case.layout.start(case.count, seed=case.seed, policy=policy, params=weights)
        sim.run(case.horizon)
        st = sim.stats
        total = case.count * case.horizon
        # Progress is a dense reward. Work is credited only on delivery.
        potential = (0.7 * st.progress + 0.3 * st.work) / total
        results.append((potential, st.jobs / case.horizon, st.waits / total))
    return np.array(results)


def fitness(results):
    return float(np.mean(np.log(0.12 + np.maximum(0.0, results[:, 0]))))


def ranks(x):
    """Centered ranks with exact average ranks for tied quantized policies."""
    _, ids, counts = np.unique(np.ravel(x), return_inverse=True, return_counts=True)
    mid = np.cumsum(counts) - 0.5 * (counts + 1)
    return mid[ids] / (x.size - 1) - 0.5


def initialize(policy, seed):
    rng = np.random.default_rng(seed)
    theta = np.zeros(PARAMETERS[policy])
    if policy == "neural":
        theta[32:-8] = rng.normal(0, 0.25, 256)
        theta[-8:] = rng.normal(0, 0.12, 8)
    return theta


def model(policy, params):
    return {"abi": 1, "policy": policy, "scale": 256, "weights": quantize(params).tolist()}


def dump(dst: Path, record):
    staged = dst.with_suffix(".part")
    staged.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf8")
    staged.replace(dst)


def train(cfg: Config, dest: Path):
    if (
        min(cfg.generations, cfg.pairs, cfg.panel, cfg.horizon, cfg.validate_every, cfg.workers)
        < 1
    ):
        raise ValueError("Training schedule must be positive")
    dest.mkdir(exist_ok=False, parents=True)
    dump(dest / "config.json", asdict(cfg))
    t0 = perf_counter()
    train_layouts = bank(10251, 20)
    valid = panel(bank(19312, 12, True), np.random.default_rng(191), 120, 512, True)
    rng = np.random.default_rng(cfg.seed)
    sampling = np.random.default_rng(cfg.seed + 1)
    theta = initialize(cfg.policy, cfg.seed + 2)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    ema = theta.copy()
    best = -np.inf
    steps = 0
    history = []
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:

        def validate(policy, params):
            def one(case):
                return evaluate((case,), policy, params)[0]

            return np.stack(list(pool.map(one, valid)))

        reference = validate("pibt", None)
        for k in range(cfg.generations + 1):
            if k % cfg.validate_every == 0 or k == cfg.generations:
                current = validate(cfg.policy, quantize(ema))
                # One pseudo-job avoids a singular ratio in gridlock.
                gain = (current[:, 1] + 1 / 512) / (reference[:, 1] + 1 / 512)
                log_gain = float(np.mean(np.log(gain)))
                entry = {
                    "generation": k,
                    "train_decisions": steps,
                    "relative_jobs": float(np.exp(log_gain) - 1),
                    "reward": fitness(current),
                    "wait_fraction": float(current[:, 2].mean()),
                    "family_jobs": {
                        f: float(
                            np.exp(np.mean(np.log(gain[[c.family == f for c in valid]]))) - 1
                        )
                        for f in FAMILIES
                    },
                }
                history.append(entry)
                dump(dest / "history.json", history)
                dump(dest / "latest.json", model(cfg.policy, ema))
                if log_gain > best:
                    best = log_gain
                    dump(dest / "best.json", model(cfg.policy, ema))
                    dump(dest / "selection.json", entry)
                print(
                    f"{k:4d}  {steps / 1e6:8.1f}M   jobs {entry['relative_jobs']:+7.2%}   "
                    f"wait {entry['wait_fraction']:.2%}   elapsed {perf_counter() - t0:.1f}s",
                    flush=True,
                )
            if k == cfg.generations:
                break
            # Perturb and evaluate the final integer representation, not a float surrogate.
            schedule = 0.5 + 0.5 * np.cos(np.pi * k / cfg.generations)
            sigma = cfg.sigma * (0.24 + 0.76 * schedule)
            lr = cfg.learning_rate * (0.15 + 0.85 * schedule)
            noise = rng.standard_normal((cfg.pairs, len(theta)))
            population = quantize(theta + sigma * np.concatenate((noise, -noise)))
            cases = panel(train_layouts, sampling, cfg.panel, cfg.horizon)
            outcomes = list(
                pool.map(
                    lambda w, cases=cases: fitness(evaluate(cases, cfg.policy, w)), population
                )
            )
            r = ranks(np.array(outcomes))
            grad = ((r[: cfg.pairs] - r[cfg.pairs :]) @ noise) / cfg.pairs
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            theta += (
                lr * (m / (1 - 0.9 ** (k + 1))) / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
            )
            theta = np.clip(theta, -4.0, 4.0)
            ema = 0.85 * ema + 0.15 * theta
            steps += len(population) * sum(c.count * c.horizon for c in cases)
    return history


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("dest", type=Path)
    for name, default in asdict(Config()).items():
        args.add_argument(
            "--" + name.replace("_", "-"),
            default=default,
            type=type(default),
            choices=tuple(PARAMETERS) if name == "policy" else None,
        )
    opts = vars(args.parse_args())
    dest = opts.pop("dest")
    train(Config(**opts), dest)


if __name__ == "__main__":
    main()
