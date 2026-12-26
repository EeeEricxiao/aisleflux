from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product

import numpy as np
import pytest

from aisleflux import PARAMETERS, POLICIES, Layout
from aisleflux.audit import audit
from aisleflux.maps import FAMILIES, generate


@pytest.mark.parametrize(
    "rows", ["", ["", ""], ["..", "."], ".#", ".#.", "o.", "##", "a.", ".é", ".. "]
)
def test_bad_layout(rows):
    with pytest.raises(ValueError):
        Layout(rows)


def test_input_bounds_and_octile_header(tmp_path):
    for rows in ("." * 10001, "." + "#" * 16384):
        with pytest.raises(ValueError):
            Layout(rows)
    map_path = tmp_path / "input.map"
    map_path.write_text("type octile\nheight 2\nwidth 3\nmap\n..@\nT..\n", encoding="utf8")
    assert Layout.read(map_path).rows == ("..#", "#..")
    map_path.write_text("type octile\nheight 1\nwidth 3\nmap\n..\n", encoding="utf8")
    with pytest.raises(ValueError, match="header"):
        Layout.read(map_path)


@pytest.mark.parametrize(
    "count,opts",
    [
        (0, {}),
        (4, {}),
        (2.1, {}),
        (True, {}),
        (1, {"seed": -1}),
        (1, {"seed": 2**32}),
        (2, {"assignments": [[0, 2], [0, 1]]}),
        (1, {"assignments": [[0, 0]]}),
        (1, {"assignments": [[0, 1]]}),
        (1, {"assignments": [[0, 65538]]}),
        (1, {"assignments": [[0, -1]]}),
        (1, {"assignments": [[0, 2.1]]}),
        (1, {"assignments": [0, 2]}),
        (1, {"policy": "unknown"}),
        (1, {"params": [0] * 32}),
        (1, {"policy": "linear", "params": [2049] * 32}),
        (1, {"policy": "neural", "params": [0] * 295}),
        (1, {"policy": "neural", "params": [-65537] * 296}),
        (1, {"policy": "neural", "params": [1.3] * 296}),
    ],
)
def test_invalid_episodes(count, opts):
    with pytest.raises((TypeError, ValueError)):
        Layout(["o.o"]).start(count, **{"policy": "pibt", **opts})


def test_full_horizon_and_renewal():
    g = Layout("..")
    sim = g.start(1, policy="pibt", seed=2**32 - 1)
    r = sim.run(65535, record=True)
    assert sim.stats.jobs == sim.stats.progress == sim.stats.work == 65535
    assert sim.stats.max_age == 1
    assert audit(g.rows, r, seed=2**32 - 1).jobs == 65535
    np.testing.assert_array_equal(sim.run(0, record=True)[0], r[-1])
    for t in [-1, 1, 2**32, 0.5, True]:
        with pytest.raises((TypeError, ValueError)):
            sim.run(t)


def test_two_cannot_swap_but_four_can_rotate():
    two = Layout("..").start(2, policy="pibt", assignments=[[0, 1], [1, 0]])
    trace = two.run(300, record=True)
    assert two.stats.jobs == 0
    assert (trace[:, :, 0] == [0, 1]).all()
    assert two.stats.waits == 600
    four = Layout(["..", ".."]).start(
        4, policy="pibt", assignments=[[0, 1], [1, 3], [3, 2], [2, 0]]
    )
    trace = four.run(1, record=True)
    assert trace[1, :, 0].tolist() == [1, 3, 2, 0]
    assert four.stats.jobs == 4 and four.stats.peak_depth == 3


def test_no_recursion_limit_in_a_packed_corridor():
    n = 4096
    cells = np.arange(n)
    sim = Layout("." * n).start(
        n, policy="pibt", assignments=np.column_stack((cells, (cells + 1) % n))
    )
    sim.run(1)
    assert sim.stats.peak_depth == sim.stats.backtracks == n - 1
    assert sim.stats.waits == n


def test_drain_exits_a_dead_end_before_permitting_entrance():
    # A leaf at 2, adjacent junction at 1. The oldest robot wants 2.
    g = Layout(["...", "..#"])
    initial = [[1, 2], [2, 0]]
    old = g.start(2, policy="pibt", assignments=initial, drain=False)
    new = g.start(2, policy="pibt", assignments=initial, drain=True)
    old.run(32)
    trace = new.run(32, record=True)
    assert old.stats.jobs == 0
    assert trace[1, 1, 0] == 1
    assert new.stats.jobs > 0
    audit(g.rows, trace, seed=0, assignments=initial)


def test_exhaustive_two_by_two_active_goals():
    """All 2,712 labeled initial states, excluding starts equal to goals."""
    g = Layout(["..", ".."])
    states = 0
    for n in range(1, 5):
        for start in permutations(range(4), n):
            for goals in product(*[[z for z in range(4) if z != x] for x in start]):
                sim = g.start(
                    n, policy="pibt", assignments=list(zip(start, goals, strict=True))
                )
                end = sim.run(1, record=True)[1, :, 0].tolist()
                assert len(set(end)) == n
                assert all((start[i] ^ end[i]) != 3 for i in range(n))
                assert all(
                    (start[i], end[i]) != (end[j], start[j]) for i in range(n) for j in range(i)
                )
                assert end[0] != start[0]
                states += 1
    assert states == 2712


@pytest.mark.parametrize("policy", list(PARAMETERS))
def test_zero_residual_is_exactly_pibt(policy):
    g = generate("scatter", width=25, height=27, seed=941)
    for drain in (False, True):
        baseline = g.start(201, seed=99, policy="pibt", drain=drain)
        neutral = g.start(
            201, seed=99, policy=policy, params=[0] * PARAMETERS[policy], drain=drain
        )
        np.testing.assert_array_equal(
            baseline.run(256, record=True), neutral.run(256, record=True)
        )
        assert baseline.stats == neutral.stats


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("policy", POLICIES)
def test_rollout_matches_independent_checker_and_chunking(family, policy):
    g = generate(family, seed=77, width=17, height=14)
    k = round(0.55 * g.free)
    options = {"seed": 2**31 + 721, "policy": policy}
    if policy in PARAMETERS:
        options["params"] = np.random.default_rng(103).integers(-2048, 2049, PARAMETERS[policy])
    full = g.start(k, **options)
    trace = full.run(321, record=True)
    segment = g.start(k, **options)
    segment.watch(k - 1)
    prefix = segment.run(117, record=True)
    choice = segment.inspect()
    assert choice[:, 3].sum() == 1
    assert choice[choice[:, 3] == 1, 0][0] == prefix[-1, -1, 0]
    assert np.abs(choice[:, 4:]).max() <= 32
    segment.watch(None)
    suffix = segment.run(204, record=True)
    np.testing.assert_array_equal(prefix, trace[:118])
    np.testing.assert_array_equal(suffix, trace[117:])
    assert segment.stats == full.stats
    report = audit(g.rows, trace, seed=options["seed"])
    assert report.jobs == full.stats.jobs
    assert report.waits == full.stats.waits
    assert report.max_age == full.stats.max_age
    report = audit(g.rows, trace, seed=options["seed"], warmup=117)
    assert report.ticks == 204
    assert report.jobs == np.count_nonzero(suffix[1:, :, 0] == suffix[:-1, :, 1])


def test_inspection_requires_a_stepped_frame():
    s = Layout(["...", "..."]).start(4, policy="keep")
    with pytest.raises(RuntimeError):
        s.inspect()
    for index in [-1, 4]:
        with pytest.raises(ValueError):
            s.watch(index)
    s.watch(2)
    s.run(0)
    with pytest.raises(RuntimeError):
        s.inspect()
    s.run(1)
    assert s.inspect().shape == (5, 36)
    s.watch(None)
    with pytest.raises(RuntimeError):
        s.inspect()


def test_shared_immutable_graph_threaded():
    g = generate("docks")

    def rollout(seed):
        return g.start(90, seed=seed, policy="keep").run(97, record=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(rollout, range(12)))
    for seed, actual in enumerate(parallel):
        np.testing.assert_array_equal(actual, rollout(seed))
