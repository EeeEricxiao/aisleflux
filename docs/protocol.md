# Held-out traffic study

This protocol is fixed before evaluating the eight Moving AI layouts. We ask whether a small neural scorer improves throughput over distance-only priority inheritance with the same corridor rule. The comparison with a separately trained linear scorer measures the additional value of the nonlinear branch.

## What counts as a job

One tick is a synchronous north, east, south, west or wait transition on a unit grid. A job completes when a robot enters its current goal tile. Its next goal becomes active in that same output frame. All traversable cells in the public layouts are potential goals. A cell may be the destination of multiple robots. Each robot gets an independent indexed job stream that skips its previous destination. Paired trials use the same initial placement and the same ordered list of jobs for each robot. Faster robots can reach a longer prefix of that list.

## Training and model selection

- Six procedural families cover open floors, racks, scattered obstacles, gates, blocks and side docks. The bank has 20 draws per family. Widths are 12–24 and heights 12–22. Training fills are sampled uniformly from 14% to 62%. Each generation evaluates 48 mirrored pairs on the same six 192-tick episodes.
- Both learned policies train for 640 generations using the same panel seeds. Run seeds are 41, 97 and 173. Validate the moving average every 40 generations including generation zero. Use 120 fixed 512-tick episodes drawn from a separate 25–30 by 23–30 bank and five fills.
- For each policy, select the single checkpoint maximizing mean log validation deliveries relative to PIBT with drainage. Add one job to each count before taking logs. Ties favor lower seed, then earlier checkpoint. The test measures these two fixed policies. It does not estimate uncertainty over fitting a new model.
- No external test map, test job stream or per-layout outcome is used to set weights, thresholds or checkpoint choice.

## Test matrix

Eight layouts × three fills × 16 paired seeds × eight configurations give **3,072 full replays**. The fills are 10%, 25% and 40% of traversable tiles, rounded to the nearest integer with ties to even. Seeds are the consecutive integers 2026122700 through 2026122715. Each replay begins from a fresh random placement. We record 256 warm-up ticks and measure the next 1,024 ticks. We keep every trial including gridlock. The separate NumPy verifier checks even the warm-up frames.

| Key | Proposal order | Spur drainage |
| --- | --- | --- |
| `plain` | shortest remaining path, seeded tie break | off |
| `pibt` | same as plain | on |
| `keep` | tie preference for vacant cells, then heading | on |
| `lane` | alternating row and column directions, then vacant cells and heading | on |
| `linear` | learned 32-parameter residual | on |
| `memoryless` | neural model with its six traffic-field channels zeroed | on |
| `undrained` | neural model | off |
| `neural` | full 296-parameter model | on |

`memoryless` keeps the robot's last direction and time since progress. This is an inference-time ablation without retraining. All eight use the same reservation and backtracking implementation.

## Reporting

1. The primary comparison is the median of 24 cell-level percentage changes, neural versus `pibt`. A cell is one map at one fill. Average measured deliveries over 16 seeds for each policy, add one job to both means, then compute the relative change. The offset keeps completely blocked cells finite. Report the number of cells with strictly more deliveries and the full raw table as well.
2. Report the same contrast with `linear` and other configurations, macro-average delivered shortest-path work per robot-tick, fraction of wait actions, fraction of robots with no measured delivery, and the mean within-run 95th percentile of unfinished job ages at the horizon. Max job age, longest uninterrupted wait and peak chain depth include warm-up. Work credits a job's full shortest-path distance on delivery, so a job begun before the window contributes its full length.
3. For uncertainty, resample 16 seed indices with replacement 10,000 times using NumPy's default generator seeded with 90210. A resampled index is shared by all maps, fills and policies. Give percentile intervals at 2.5% and 97.5%. These intervals describe workload variation conditional on the selected models and fixed layouts. They do not cover new maps, new training runs or multiple-comparison corrections.
4. Time the compiled planner separately from auditing, recording, model loading and reverse BFS construction. Throughput is jobs per simulated tick. Wall-clock speed is a different quantity.

## Data and attribution

The layouts come from [Moving AI Lab's MAPF collection](https://www.movingai.com/benchmarks/mapf.html) by Nathan Sturtevant and contributors, available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). See [Stern et al., Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks, SoCS 2019](https://arxiv.org/abs/1906.08291). The [archive index](https://www.movingai.com/benchmarks/mapf/index.html) provides the original maps. `experiments/maps.json` pins uncompressed member digests. Raw maps stay outside this repository. We treat `@` and `T` as walls and `.` as floor. We use four-neighbor motion and our own continuous workload. These numbers are **not** scores on the original one-shot scenario files.
