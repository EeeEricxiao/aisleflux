import numpy as np
import pytest

from aisleflux import Layout
from aisleflux.audit import InvalidTrace, audit


@pytest.mark.parametrize(
    "rows,trace,match",
    [
        ("...# ", [[[0, 2]]], "tile"),
        ("...", [[[-1, 2]]], "outside"),
        ("...", [[[3, 1]]], "outside"),
        ("..#", [[[2, 1]]], "Wall"),
        ("o.o", [[[0, 1]]], "Non-station"),
        ("...", [[[0, 0]]], "Unrenewed"),
        ("...", [[[0, 2], [0, 1]]], "Vertex"),
        ("...", [[[0, 2], [2, 0]], [[1, 2], [1, 0]]], "Vertex"),
        ("...", [[[0, 2], [1, 0]], [[1, 2], [0, 2]]], "Opposing"),
        (["..", ".."], [[[1, 3]], [[2, 3]]], "Non-local"),
        ("...", [[[0, 1]], [[2, 1]]], "Non-local"),
        ("...", [[[0, 2]], [[1, 0]]], "Incorrect"),
        ("...", [[[0, 1]], [[1, 1]]], "Unrenewed"),
        ("...", [], "shape"),
        ("...", [[[0.0, 1.0]]], "shape"),
    ],
)
def test_reject_corrupted_trajectory(rows, trace, match):
    with pytest.raises(ValueError, match=match):
        audit(rows, trace)


def test_catches_illegal_move_on_chunk_boundary():
    trace = np.tile([[[1, 2]]], (2300, 1, 1))
    trace[1024, 0, 0] = 3
    with pytest.raises(InvalidTrace, match="frame 1024"):
        audit("....", trace)


def test_catches_job_stream_mutations_and_wrong_initial_state():
    g = Layout("..o.oo.")
    sim = g.start(1, policy="pibt", seed=771)
    t = sim.run(3200, record=True)
    a = audit(g.rows, t, seed=771)
    assert a.jobs == sim.stats.jobs
    assert a.max_age == sim.stats.max_age
    with pytest.raises(InvalidTrace, match="Initial positions"):
        audit(g.rows, t, seed=13)
    with pytest.raises(InvalidTrace, match="assignments"):
        audit(g.rows, t, assignments=[[0, 1]])
    t = t[: np.flatnonzero(t[1:, 0, 0] == t[:-1, 0, 1])[-1] + 2].copy()
    t[-1, 0, 1] = next(v for v in (2, 4, 5) if v not in t[-1, 0])
    audit(g.rows, t)
    with pytest.raises(InvalidTrace, match="Unexpected job"):
        audit(g.rows, t, seed=771)


def test_empty_measurement_and_permanent_deadlock():
    g = Layout([".."])
    s = g.start(2, policy="pibt", assignments=[[0, 1], [1, 0]])
    trace = s.run(3000, record=True)
    a = audit(g.rows, trace)
    assert a.longest_wait == a.max_age == a.end_age_p95 == 3000
    assert a.inactive == 2 and a.throughput == 0
    for trace_slice in [trace[:1], trace]:
        empty = audit(g.rows, trace_slice, warmup=len(trace_slice) - 1)
        assert empty.waits == empty.jobs == empty.ticks == 0
        assert empty.throughput == 0


def test_masked_widths_and_high_integer_rejection():
    for v in [np.array([[[2**63, 1]]], dtype=np.uint64), np.array([[[0, -1]]], dtype=np.int64)]:
        with pytest.raises(InvalidTrace):
            audit("..", v)
    for k in [-1, 1, 1.5]:
        with pytest.raises(ValueError):
            audit("..", [[[0, 1]]], warmup=k)
