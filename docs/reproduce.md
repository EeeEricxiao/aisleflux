# Reproducing AisleFlux

The shortest check is to install the package, download a replay from the [lab](https://eeeericxiao.github.io/aisleflux/), then run `aisleflux audit run.aflux --reproduce`. This checks the workload, legality, and every predicted position and goal. A prebuilt x64 Windows wheel, a source distribution and an offline simulator are available in [Releases](https://github.com/EeeEricxiao/aisleflux/releases).

## Source checkout

Run commands from the repository root with a C17 compiler available. A recent Python, a virtual environment and a normal package installer suffice. For the exact experiment environment we used CPython 3.12.14, NumPy 2.4.6 and Windows x64. The first native benchmark build used Zig CC 0.14.1 with `-O3 -DNDEBUG`. The independent wheel build used MSVC 19.44 and the CMake release configuration.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# PowerShell users can run .venv\Scripts\Activate.ps1 instead
python -m pip install --upgrade pip
python -m pip install ".[dev,web]" numpy==2.4.6 ruff==0.17.8
python -m pytest -q
python -m experiments.report --check
python -m experiments.benchmark runs/smoke.csv --smoke
```

The pinned NumPy version in this recipe targets Python 3.12. For the library on other Python versions, omit that pin. Standard wheels package the C library next to the Python files and include both selected policies. Build with `python -m build` and reinstall after changing native code.

The benchmark writer creates a new output file and refuses to silently replace one. Use fresh output paths for repeated trials. The Python experiments are run from a full checkout.

## Public layouts

Read the [fixed protocol](protocol.md) before comparing scores. The following is the only step that needs to fetch layout data. It retrieves eight archives from [Moving AI Lab](https://www.movingai.com/benchmarks/mapf/index.html). Only the expected map member is read. It must match its [pinned SHA-256 digest](../experiments/maps.json).

```bash
python -m experiments.benchmark runs/trials.csv --maps data --workers 4 --download
python -m experiments.report --csv runs/trials.csv --output runs/summary.json
python -m experiments.timing --maps data --trials runs/trials.csv --out runs/timing.json
```

Omit `--download` to use local archives without a network connection. A full run verifies 3,072 trajectories. With limited memory start with `--workers 1`. The largest cached distance matrix alone is around 182 MiB. Several arrays are also needed for each concurrent trace. The CSV retains one digest per trajectory instead of shipping gigabytes of raw frames. Digests cover the uncompressed, little-endian frame bytes, including warm-up and frame zero.

```python
from hashlib import sha256
from pathlib import Path


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


print(fingerprint("runs/trials.csv"))
assert fingerprint("runs/trials.csv") == fingerprint("results/trials.csv")
```

The recorded CSV uses LF line endings. The first run and an independent repeat using the installed MSVC wheel both yielded `a244446bf61e1a330c82004fcb0717a69d435f49245dcaeb26acd3b429650d25`. Latency varies by machine and background load. Timings measure one call to `run(1)`, including Python validation and the native planner. The planner is warmed up for 256 ticks per seed. We rotate the baseline order and check final counters against the trial records. No rendering, auditing, recording or map preparation occurs inside a timed call.

### Trial columns

- `map,fill,seed,policy,warmup,steps,robots,free` define the workload.
- `jobs,work,progress,waits` count deliveries, shortest-path length credited at delivery, signed distance reductions and stationary actions in the scoring window.
- `inactive` counts robots with no measured delivery. `end_age_p95` is the within-run higher 95th percentile of unfinished job ages. `max_age` counts the elapsed age at the arrival step. `longest_wait` is the longest stationary streak. Both maxima include the full prefix.
- `inheritances,backtracks,blocked` count delegated moves, failed pushes and ticks where the oldest robot did not reduce distance during measurement. `peak_depth` is the largest number of delegated edges in a single chain over the full episode.

## Train from scratch

The trainer only uses synthetic layouts. Both classes of policies see the same panel sequence and the same number of simulated decisions for a given seed. There is no GPU requirement. The following commands perform six full fits. Adjust worker count to your machine. The score reduction is in population order.

```python
from pathlib import Path
from experiments.train import Config, train
from experiments.select import select

source = Path("runs/fits")
for seed in (41, 97, 173):
    for policy in ("neural", "linear"):
        cfg = Config(policy=policy, seed=seed, workers=12)
        train(cfg, source / f"drain-{policy}-{seed}")

# Stage copies separately so the bundled parameters stay untouched.
select(source, Path("runs/selected"))
```

The files `config.json`, `history.json`, `selection.json` and `best.json` in each run directory record the settings, validation curve, selected generation and integer checkpoint. `latest.json` holds the last validation checkpoint. Reinstall if you choose to substitute your own model files. Floating-point optimizer and random-generator behavior may vary between library versions. Exported integer inference is deterministic.

We repeated both full seed-173 fits in a separate Python environment using the MSVC-built Windows wheel and ten workers in place of the original twelve. Both architectures produced byte-identical `history.json`, `selection.json`, `best.json` and `latest.json` files with NumPy 2.4.6 on the same machine.

To check a small slice of the training path without a full fit, run

```bash
python -m experiments.train runs/quick --generations 2 --pairs 2 --horizon 20 --workers 2
```

### Training-seed sensitivity

This secondary check was added after the primary models were frozen and evaluated. We retain results for seed 173 from the main experiment. Each of the other four validation winners is evaluated over the same 384 paired workloads. These results do not feed back into model selection.

```bash
python -m experiments.replicas --check --output results/replicas.csv
python -m experiments.replicas --maps data --workers 4 --output runs/replicas.csv
```

Use `--source runs/fits --params runs/other-weights.json` with the second command to export the extra checkpoints from your own fits.

## WebAssembly and the offline page

Use Node 24 and Zig 0.14.1. For example, install Zig with `python -m pip install ziglang==0.14.1` and use the executable in that package. For a standalone Zig installation already on PATH, omit `--zig`.

```python
import os
from pathlib import Path
import subprocess
import sys
import ziglang

zig = Path(ziglang.__file__).parent / ("zig.exe" if os.name == "nt" else "zig")
subprocess.run([sys.executable, "-m", "experiments.wasm", "--zig", str(zig)], check=True)
```

```bash
python -m experiments.site --skip-build --check
python -m playwright install chromium
python -m experiments.check_site
```

The first command checks byte equality with `docs/index.html`. Omit `--check` to regenerate the standalone page. The browser test runs offline, manipulates the actual map editor and verifies downloads with the Python package. The parity suite compares all native and WebAssembly position/goal pairs, integer scores, features, executed flags and counters across 33 cases. The WASM target requires SIMD. It has no host imports.

For the C ABI stress test on a machine with Clang and sanitizers, use

```bash
clang -std=c17 -O1 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer native/aisleflux.c native/check.c -o check
./check
```

## Portable replay format

An `.aflux` file starts with one newline-terminated JSON object containing `format` set to `aisleflux/1`, `rows`, `seed`, `policy`, `drain`, `robots` and `ticks`. The payload contains little-endian unsigned 16-bit pairs in time-major, robot-major order. Each pair holds the row-major position and active goal. The initial state is frame zero and goals are renewed within the arrival frame. The exact payload length is `4 * robots * (ticks + 1)` bytes.

Replays are for seeded runs of the bundled policies. For custom initial jobs or experimental weights, retain the arrays and pass the matching seed and assignments to `aisleflux.audit.audit`. The lab numbers robots from one. The API uses zero-based robot indices.
