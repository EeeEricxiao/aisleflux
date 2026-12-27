# AisleFlux

**A neural traffic planner that fits in 592 bytes of weights.** Run a warehouse in your browser, select a robot and see which inputs changed its next move.

[**Open the simulator**](https://eeeericxiao.github.io/aisleflux/) · [Benchmark explorer](https://eeeericxiao.github.io/aisleflux/#study) · [中文说明](README.zh-CN.md) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md)

[![Verify](https://github.com/EeeEricxiao/aisleflux/actions/workflows/verify.yml/badge.svg)](https://github.com/EeeEricxiao/aisleflux/actions/workflows/verify.yml)
[![MIT](https://img.shields.io/badge/license-MIT-117868)](LICENSE)

[![A 96-robot warehouse at tick 96. Robot 7 is moving east. The inspector shows every candidate and the two policies have completed 394 and 324 jobs.](docs/media/dispatch.png)](https://eeeericxiao.github.io/aisleflux/)

A robot gets a new destination after every delivery. Shortest paths alone can send entire fleets into opposing traffic. AisleFlux learns to rank local moves using occupancy, competing shortest paths and recent motion. A deterministic reservation algorithm decides which moves can happen together.

Try **Traffic** to see the last 32 ticks, **Edit floor** to add a bottleneck, then **Inspect score breakdown** to see all eight hidden units. The browser runs the C planner in a Web Worker and independently checks every transition. No server, model download or API key is needed. You can also open [the standalone HTML](https://github.com/EeeEricxiao/aisleflux/releases/latest/download/aisleflux.html) offline.

## What changed on held-out maps?

We fit the model on procedural grids no larger than 24 × 22. We then froze both learned policies and replayed **3,072 trials on eight public layouts**, including a 170 × 84 warehouse with 3,910 robots. An independent NumPy checker verified 2,792,816,640 robot transitions and job renewals.

| Full neural policy compared with | Median change in completed jobs | Paired 95% interval | Map–fill wins |
| --- | ---: | ---: | ---: |
| PIBT with the same dead-end rule | **+23.23%** | +20.92 to +28.40% | 24/24 |
| Alternating lane heuristic | +16.30% | +15.24 to +17.54% | 23/24 |
| Trained linear scorer | +0.82% | +0.26 to +1.08% | 17/24 |
| Same network without its traffic field | +3.64% | +1.19 to +4.97% | 23/24 |

The linear scorer captures much of the benefit. The nonlinear branch mattered more on specific bottlenecks. At 40% fill on `warehouse-10-20-10-2-1` it improved delivery count by 23.56% over linear. On `room-32-32-4` at 25% fill it lost 2.11%. Even with neural guidance, 0.60% of robots on average had no delivery in the measured window.

Each cell averages 16 paired job streams at one map and one fill. We add one job to each mean to handle gridlock, compute percentage differences and report their median across 24 cells. Intervals resample workload seeds on these fixed layouts. See the [pre-evaluation protocol](docs/protocol.md), [trial CSV with trajectory digests](results/trials.csv) and [complete estimates](results/summary.json).

### How sensitive is the result to training?

After the main evaluation, we ran the four remaining validation winners on the same workloads, adding [1,536 independently audited replays](results/replicas.csv). Each row compares networks fitted with the same training seed. The selected row is the original experiment. We kept the deployed weights fixed.

| Training seed | Neural vs. PIBT + drain | Neural vs. linear | Paired 95% interval vs. linear |
| --- | ---: | ---: | ---: |
| 41 | +18.83% | +0.03% | −0.10 to +0.08% |
| 97 | +23.41% | +0.49% | +0.32 to +0.80% |
| 173 (selected) | +23.23% | +0.82% | +0.26 to +1.08% |

The advantage over the hand-coded distance policy persists in all three fits. The advantage over linear is smaller and the interval for seed 41 includes zero. These intervals measure job-stream variation within each fit. Three training runs are too few to estimate a population-level training effect. [Check the extra checkpoints](docs/reproduce.md#training-seed-sensitivity).

### The compute trade-off

Median native microseconds per synchronized tick, including one Python call, without trajectory recording. Each row uses 3,072 measured ticks per policy on a Core Ultra 9 275HX, single caller, Windows x64, Zig CC 0.14.1 `-O3`.

| Robots | PIBT + drain | Linear | Neural | Neural p95 |
| ---: | ---: | ---: | ---: | ---: |
| 102 | 6.0 | 12.7 | 23.0 | 25.5 |
| 818 | 59.5 | 107.5 | 168.9 | 193.1 |
| 1,425 | 71.3 | 133.0 | 219.9 | 266.3 |
| 3,910 | 261.7 | 494.7 | 775.3 | 1,061.0 |

Neural scoring spends more CPU time per decision. The largest layout also took 243 ms to load and precompute reverse distances, separately from the tick measurements. [Timing script](experiments/timing.py) · [Measurements](results/timing.json)

## Run locally

Use Python 3.10 or newer with a C17 compiler. The build backend can install CMake and Ninja. NumPy is the only Python runtime dependency.

```bash
git clone https://github.com/EeeEricxiao/aisleflux.git
cd aisleflux
python -m pip install .
aisleflux run --family racks --robots 96 --seed 17 --ticks 640 --save run.aflux
aisleflux audit run.aflux --reproduce
```

The command-line generator and browser have separate layout presets. To reproduce the exact scene above, download its replay from the simulator and use the last command. The basic audit checks movement and task invariants. `--reproduce` also runs the installed model and compares every frame.

```python
from aisleflux import Layout
from aisleflux.audit import audit
from aisleflux.maps import generate

floor = generate("docks", width=24, height=16, seed=8)
fleet = floor.start(80, seed=17, policy="neural")
fleet.watch(6)  # zero-based robot index
trace = fleet.run(640, record=True)
print(audit(floor.rows, trace, seed=17))
print(fleet.inspect()[:, :4])  # tile, available, integer score, executed

# Free floor, wall, and explicit job stations.
custom = Layout(["o....", ".#.#.", "....o"])
print(custom.start(4).run(1, record=True))
```

## How it works

- **Local preference.** A shared 32 → 8 → 1 clipped-ReLU network plus a linear shortcut produces a residual on top of shortest-path progress. All 296 weights are signed fixed-point integers. The same source runs natively and in WebAssembly.
- **Coordination.** An iterative implementation of priority inheritance with backtracking (PIBT) resolves reservations. The optional drain rule prioritizes evacuation from crowded dead-end corridors. Failed branches yield a wait instead of an illegal move.
- **Training.** Mirrored evolution strategies evaluate quantized weights in closed-loop traffic. The linear comparison uses matching scenario panels, seeds and simulator budgets. [Training curves and checkpoint histories](results/training.json)
- **Verification.** An independent checker reconstructs starts and each robot's job stream, rejects nonlocal moves, overlaps and reverse-edge swaps. Separate tests compare BFS distances, score arithmetic and complete native/WebAssembly traces.

## Scope

This is a discrete planning experiment. It models point robots, synchronous steps and immediate task reassignment. It omits acceleration, turning time, footprint, communication delays and physical safety systems. There is no guarantee of optimal routes or eventual delivery on arbitrary layouts. Two robots filling a two-cell hallway cannot pass. The implementation caps layouts at 16,384 cells and 10,000 traversable tiles, fleets at 4,096 and episodes at 65,535 ticks. Distance storage is quadratic in traversable tiles.

## Credits and license

The planning layer builds on [Okumura et al., Priority Inheritance with Backtracking](https://arxiv.org/abs/1901.11282). [Zhang et al., Guidance Graph Optimization](https://arxiv.org/abs/2402.01446) provides related work on learning guidance for persistent traffic. Our model scores local actions, trained with [evolution strategies](https://arxiv.org/abs/1703.03864).

The eight [Moving AI Lab layouts](https://www.movingai.com/benchmarks/mapf.html) are credited to Nathan Sturtevant and contributors under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). The repository contains their checksums and our measurements. The experiment uses custom lifelong jobs on these layouts. See [Stern et al., SoCS 2019](https://arxiv.org/abs/1906.08291) for the standard benchmark definitions.

Original code, trained parameters and demonstration are provided under [MIT](LICENSE).
