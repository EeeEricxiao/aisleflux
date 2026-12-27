# How one tick works

AisleFlux is a centralized, synchronous planner for **lifelong** traffic. Each grid cell holds at most one point robot. An action is a cardinal step or a wait. Simultaneous rotations of length four or more are legal. Two robots cannot traverse the same edge in opposite directions. Goals are renewed immediately, so robots never disappear from the grid.

## A shared workload

Cells have zero-based row-major tile numbers, including walls. The core compresses traversable cells into one-based vertex IDs, reserving zero for a missing neighbor. Each goal has an immutable reverse BFS table. Let $d_g(a)$ be the shortest distance from $a$ to $g$ ignoring traffic.

The random generator is indexed by the episode seed, robot ID and completed-job index. A partial Fisher–Yates shuffle without replacement supplies starts. After each arrival, a counter draw chooses a station, skipping the current tile. A map containing no `o` stations uses every open tile. The implementation reduces a 32-bit draw modulo the number of eligible stations, which can introduce a tiny sampling bias. Multiple robots can have the same goal. Search ties use a separate indexed draw over tick, robot and direction.

A change in one robot's completion time cannot consume another robot's random numbers. Two policies therefore serve prefixes of the same per-robot queues, potentially of different lengths. The Python [verifier](../src/aisleflux/audit.py) and JavaScript [checker](../web/engine.mjs) reconstruct the streams independently.

## Giving a move a score

For a robot at $a$ and candidate $b$, all policies start with

$$
\Delta = d_g(a)-d_g(b).
$$

The linear policy adds a 32-feature dot product. The neural policy uses the same shortcut plus eight hidden units. Each robot, move and grid shares the parameters. In real-valued notation the score is approximately

$$
s = \Delta + x^\top u + v^\top \mathrm{clip}(W^\top x, 0, 2).
$$

### Integer contract

The model file stores $u$ (32 values), row-major $W$ (32 × 8), then $v$ (8 values). Each parameter is stored in units of 1/256, limited to ±2,048. Every feature is stored in units of 1/32. Let $f=32x$ and $U,H,V$ be the integer parameters. The exact pre-priority score is

$$
z_j = \min(64,\max(0,\lfloor\sum_i f_i H_{ij}/256\rfloor)),
\quad
S = 8192\Delta + \sum_i f_i U_i + \sum_j z_j V_j.
$$

The displayed score is $S/8192$. The absolute bound on $S$ is $8192+32\cdot32\cdot2048+8\cdot64\cdot2048=3{,}153{,}920$. A priority adjustment of $2^{24}$ dominates every possible neural preference. These bounds also leave ample room in signed 32-bit accumulators. Equal scores are broken by the seeded direction order. The integer implementation in [native/aisleflux.c](../native/aisleflux.c) runs unchanged in the Python package and the browser worker.

### Inputs in storage order

All inputs are read from the state at the start of the tick, including accumulated history. Left and right are relative to the proposed direction. The inherited-priority flag additionally reports the proposal context during the current tick.

| Indices | Variables before fixed-point scaling |
| --- | --- |
| 0–3 | Constant 1, progress, waiting, continuing along previous heading |
| 4–7 | Reversing heading, reaching goal, distance ≤ 3, inherited priority |
| 8–11 | Destination occupied by a peer, peer could progress toward us, peer moving in the same direction, peer previously waited |
| 12–15 | Destination degree, occupied neighbors, outgoing edges that reduce distance, vacant ones among them. Each count is divided by 4 |
| 16–19 | Neighbors wanting the destination divided by 4, clear ahead, shorter path ahead, signed alternating lane preference |
| 20–23 | Wall on left or right, robot on left or right |
| 24–29 | Local motion projected along and across the move, occupancy, waiting, forward motion and occupancy one tile ahead |
| 30–31 | Ticks without positive progress capped at 8 and divided by 8, goal distance capped at 32 and divided by 32 |

Each step decays each traffic channel with integer truncation toward zero, $h\leftarrow\mathrm{trunc}(7h/8)$. A departing robot adds four times its signed horizontal and vertical motion, four occupancy units and, when it waits, four waiting units. The **Traffic** overlay in the lab is a separate visualization of raw occupancy over the last 32 ticks. The score inspector displays the actual quantized channels.

## From preferences to a legal transition

The coordination layer implements [priority inheritance with backtracking](https://ijcai.org/proceedings/2019/76). The original planning algorithm is by Okumura, Machida, Défago and Tamura. The following details describe this implementation.

1. Start in robot ID order. After a tick, stable-partition the current order so that robots that completed tasks move to the end. Newer jobs yield to older ones. Normally the first robot ranks distance-reducing moves above all others.
2. For an unassigned root, rank its geometrically valid moves. Reject reserved destinations and immediate reversals against an assigned occupant. Tentatively reserve a destination.
3. A free tile completes the push chain. An assigned occupant that is leaving can close a rotation. An unassigned occupant inherits priority and pushes a new frame onto an explicit stack.
4. A child with no option stays at its source, taking over the tentative reservation. Its parent drops the unsuccessful assignment and rechecks the remaining candidates. A committed child wait persists for the rest of the tick. The procedure never revisits an already consumed candidate.
5. Once all robots have assignments, commit the moves simultaneously, update motion channels and renew the jobs that just finished.

**Why local scores cannot create a collision.** A destination has one owner in the reservation table. The only overwrite is a failed child's wait at its own source, which rolls back its parent's tentative claim before that parent continues. Two opposite moves cannot become a committed pair because the second proposal checks the first robot's tentative destination. A root is unassigned only when no committed move needs its source, so waiting remains a fallback. Every stack push assigns a previously unassigned robot. With at most five alternatives per frame the search terminates after linear work in fleet size for this bounded-degree grid. Traffic decay adds a full pass over the open cells.

### Evacuation of dead ends

A spur starts at a degree-one tip and follows degree-two cells up to its first junction, excluding the junction. A straight line with no junction is excluded. With drainage enabled, occupied spurs are processed first, from entrance to tip. Crowded spurs favor outward actions. A lone occupant favors progress toward its goal. Unnecessary entry into a spur or entry into an occupied one receives a lower preference. These are lexicographic preferences under the same reservation checks.

The spur rule can override oldest-first ordering. This variant is heuristic. We make no completeness or bounded-delay claim. For a minimal counterexample, place two robots at opposite ends of `..` and assign them each other's positions. Every valid tick must leave both in place.

## Fitting integer policies in closed-loop traffic

[Mirrored evolution strategies](https://arxiv.org/abs/1703.03864) optimize a black-box planning loop. In each generation, draw 48 independent Gaussian directions, evaluate both signs on a common six-episode panel, and apply Adam to the rank-weighted signed perturbations. The population is quantized **before** simulation. Equal-fitness policies share the average rank. Common job streams reduce variation due to different workloads.

For an episode of $T$ ticks and $N$ robots, let $P$ sum signed progress over all actions and $D$ credit the initial shortest distance of each completed job. The reward averaged across cases is

$$
\log\left(0.12+\max(0,(0.7P+0.3D)/(NT))\right).
$$

$P$ includes partial progress on unfinished jobs. $D$ pays only at delivery. Validation selects on actual completed jobs. The learning rate starts at 0.018 and perturbation scale at 0.085, both with cosine decay. The moving average retains 85% of its previous value per update. See [training code](../experiments/train.py) and [protocol](protocol.md) for exact schedules, sample sizes and selection.

For related work, [Guidance Graph Optimization](https://arxiv.org/abs/2402.01446) studies optimizing graph weights for lifelong planning and [Online Guidance Graph Optimization](https://arxiv.org/abs/2411.16506) considers changing traffic. Here the learned residual ranks single-step proposals with fixed BFS distances. The benchmark compares variants of this planner and does not establish a ranking against separate implementations of those systems.

## Bounds and memory

For $F$ free tiles, $G$ stations and $N$ robots, reverse BFS preprocessing costs $O(GF)$ on the grid. The current allocator reserves $(F+1)^2$ unsigned 16-bit entries even with sparse stations. The storage cap is 10,000 free cells, about 191 MiB for that matrix. A single layout can be shared across threads. Episode state is private. With free-cell signal decay, a tick costs $O(F+N)$ and recording a trace takes $4N(T+1)$ bytes. For longer experiments use repeated `run` calls without recording, up to 65,535 total ticks per episode.
