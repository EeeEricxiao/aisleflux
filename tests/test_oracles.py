"""Cross-check fixed-point inference, BFS and path accounting from public traces."""

from collections import deque
from functools import cache

import numpy as np
import pytest

from aisleflux import PARAMETERS, Layout
from aisleflux.maps import generate


def oracle(g: Layout):
    cells = "".join(g.rows)

    @cache
    def bfs(goal):
        depth = {goal: 0}
        q = deque([goal])
        while q:
            v = q.popleft()
            for u in (v - 1, v + 1, v - g.width, v + g.width):
                if not 0 <= u < len(cells) or u in depth or cells[u] == "#":
                    continue
                if abs(v % g.width - u % g.width) + abs(v // g.width - u // g.width) != 1:
                    continue
                depth[u] = depth[v] + 1
                q.append(u)
        return depth

    return bfs


def reference(f, w):
    linear, hidden, output = w[:32], w[32:-8], w[-8:]
    z = f[1] * 256 + f @ linear
    if len(w) > 32:
        z += np.clip((f @ hidden.reshape(32, 8)) // 256, 0, 64) @ output
    return z


@pytest.mark.parametrize("policy", PARAMETERS)
@pytest.mark.parametrize("seed", [119, 931])
def test_integer_score_and_distance_oracle(policy, seed):
    g = generate("scatter", width=18, height=19, seed=seed)
    n = g.free // 2
    bfs = oracle(g)
    rng = np.random.default_rng(seed)
    w = rng.integers(-2048, 2049, size=PARAMETERS[policy])
    s = g.start(n, policy=policy, seed=seed, drain=False, params=w)
    positions = s.run(0, record=True)[0].astype(int)
    progress = work = 0
    original = positions[:, 0].copy()
    for step in range(96):
        i = step % n
        s.watch(i)
        after = s.run(1, record=True)[1].astype(int)
        entries = s.inspect().astype(np.int64)
        a, goal = positions[i]
        distances = bfs(goal)
        for b, _, score, used, *f in entries.tolist():
            if b == -1:
                assert used == 0
                continue
            assert f[1] == 32 * (distances[a] - distances[b])
            assert f[31] == min(32, distances[a])
            raw = reference(np.array(f), w)
            assert score - raw in (0, 1 << 24)
        for j, (src, target) in enumerate(positions):
            dst = after[j, 0]
            progress += bfs(target)[src] - bfs(target)[dst]
            if dst == target:
                work += bfs(target)[original[j]]
                original[j] = dst
        positions = after
    assert progress == s.stats.progress
    assert work == s.stats.work


@pytest.mark.parametrize("family", ["open", "racks", "scatter", "blocks", "gates", "docks"])
def test_alone_reaches_first_goal_in_bfs_distance_even_with_extreme_weights(family):
    g = generate(family, seed=721)
    distances = oracle(g)
    rng = np.random.default_rng(777)
    for seed in range(12):
        w = rng.choice([-2048, 2048], 296)
        s = g.start(1, policy="neural", params=w, seed=seed)
        a, goal = s.run(0, record=True)[0, 0].astype(int)
        s.run(distances(goal)[a])
        assert s.stats.jobs == 1
        assert s.stats.work == s.stats.ticks
        assert s.stats.waits == 0
