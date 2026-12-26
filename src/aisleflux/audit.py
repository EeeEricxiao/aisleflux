"""Independent vectorized replay verifier. Deliberately no simulator imports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class Report:
    ticks: int
    robots: int
    jobs: int
    waits: int
    inactive: int
    end_age_p95: int
    max_age: int
    longest_wait: int

    @property
    def throughput(self) -> float:
        return self.jobs / self.ticks if self.ticks else 0.0


class InvalidTrace(ValueError):
    """Raised when a trace violates motion or assignment invariants."""


def _mix(values):
    # Vectorized 32-bit counter mixer. Use explicit truncation independently of C.
    a = np.asarray(values, dtype=np.uint64) & 0xFFFFFFFF
    b = ((a ^ (a >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    c = ((b ^ (b >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (c ^ (c >> 16)).astype(np.int64)


def _reject(bad: np.ndarray, label: str, offset: int):
    if np.any(bad):
        i, j = np.argwhere(bad)[0]
        raise InvalidTrace(f"{label} at frame {i + offset}, robot {j}")


def _starts(seed: int, free: np.ndarray, n: int):
    pool = free.copy()
    draw = _mix(seed ^ (np.arange(1, n + 1, dtype=np.uint64) * 0xC2B2AE35))
    starts = []
    for i, x in enumerate(draw):
        j = i + int(x) % (len(pool) - i)
        starts.append(pool[j])
        pool[j] = pool[i]
    return np.array(starts)


def _goals(seed, robot, number, pos, stations, ordinal):
    # robot and number are 0-based. Ordinal -1 denotes a non-station start.
    omit = ordinal[pos]
    a = (robot.astype(np.uint64) + 1) * 0x9E3779B9
    b = number.astype(np.uint64) * 0x85EBCA6B
    pick = _mix(seed ^ 0xE3271241 ^ a ^ b) % (len(stations) - (omit >= 0))
    return stations[pick + ((omit >= 0) & (pick >= omit))]


def audit(
    rows: Sequence[str],
    trajectory: ArrayLike,
    *,
    seed: int | None = None,
    assignments: ArrayLike | None = None,
    warmup: int = 0,
) -> Report:
    """Check every move and renewal, optionally against the seeded job stream.

    Supply a full episode beginning at frame zero. Warm-up affects jobs, waits,
    inactive robots and throughput only. Age and longest wait include the prefix.
    With no seed we still check that goals are valid and change exactly on delivery.
    """
    if isinstance(rows, str):
        rows = rows.splitlines()
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Expected a non-empty rectangle")
    tiles = np.array(list("".join(rows)))
    if set(tiles) - set("#.o"):
        raise ValueError("Unknown tile")
    width = len(rows[0])
    floor = tiles != "#"
    free = np.flatnonzero(floor)
    stations = np.flatnonzero(tiles == "o") if np.any(tiles == "o") else free
    if len(stations) < 2:
        raise ValueError("Need at least two stations")
    ordinal = np.full(len(tiles), -1, dtype=np.int64)
    ordinal[stations] = np.arange(len(stations))
    trace = np.asarray(trajectory)
    if (
        trace.ndim != 3
        or trace.shape[2] != 2
        or trace.dtype.kind not in "iu"
        or trace.size == 0
    ):
        raise InvalidTrace("Expected integers of shape [steps+1, robots, 2]")
    frames, n, _ = trace.shape
    if n > len(free) or frames > 65536 or len(tiles) > 16384 or n > 4096:
        raise InvalidTrace("Episode exceeds simulator limits")
    if not isinstance(warmup, (int, np.integer)) or not 0 <= warmup < frames:
        raise ValueError("Invalid warmup")
    if seed is not None:
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("Invalid seed")
        seed = int(seed)
    if np.min(trace) < 0 or np.max(trace) >= len(tiles):
        raise InvalidTrace("Tile outside grid")
    agents = np.arange(n, dtype=np.int32)
    if assignments is not None:
        if not np.array_equal(trace[0], np.asarray(assignments)):
            raise InvalidTrace("Initial assignments disagree")
    elif seed is not None:
        start = _starts(seed, free, n)
        if not np.array_equal(trace[0, :, 0], start):
            raise InvalidTrace("Initial positions disagree with seed")
        if not np.array_equal(
            trace[0, :, 1],
            _goals(seed, agents, np.zeros(n, dtype=np.int32), start, stations, ordinal),
        ):
            raise InvalidTrace("Initial goals disagree with seed")

    total = np.zeros(n, dtype=np.int32)
    delivered = total.copy()
    last_delivery = total.copy()
    last_move = total.copy()
    waits = max_age = longest_wait = 0
    block = min(1024, max(2, 2_000_000 // len(tiles)))
    for t in range(0, max(frames - 1, 1), block):
        chunk = trace[t : t + block + 1].astype(np.int32, copy=False)
        pos, goal = chunk[:, :, 0], chunk[:, :, 1]
        _reject(~floor[pos], "Wall", t)
        _reject(ordinal[goal] < 0, "Non-station goal", t)
        _reject(pos == goal, "Unrenewed goal", t)
        # A scatter followed by a gather must be the identity for each row.
        owner = np.full((len(chunk), len(tiles)), -1, dtype=np.int32)
        np.put_along_axis(owner, pos, agents[None, :], axis=1)
        _reject(np.take_along_axis(owner, pos, axis=1) != agents, "Vertex conflict", t)
        if len(chunk) == 1:
            break

        src, dst = pos[:-1], pos[1:]
        dx = np.diff(pos % width, axis=0)
        dy = np.diff(pos // width, axis=0)
        _reject(np.abs(dx) + np.abs(dy) > 1, "Non-local move", t + 1)
        other = np.take_along_axis(owner[:-1], dst, axis=1)
        swaps = (other >= 0) & (src != dst) & (np.take_along_axis(dst, other, axis=1) == src)
        _reject(swaps, "Opposing edge conflict", t + 1)

        hit = dst == goal[:-1]
        _reject(hit != (goal[1:] != goal[:-1]), "Incorrect goal change", t + 1)
        ticks = np.arange(t + 1, t + len(chunk), dtype=np.int32)[:, None]
        ages = np.maximum.accumulate(np.where(hit, ticks, last_delivery), axis=0)
        moved = np.maximum.accumulate(np.where(dst != src, ticks, last_move), axis=0)
        max_age = max(max_age, int((ticks[0] - last_delivery).max()))
        if len(hit) > 1:
            max_age = max(max_age, int((ticks[1:] - ages[:-1]).max()))
        longest_wait = max(longest_wait, int((ticks - moved).max()))
        last_delivery = ages[-1].copy()
        last_move = moved[-1].copy()
        if seed is not None:
            event, robot = np.nonzero(hit)
            index = np.cumsum(hit, axis=0, dtype=np.int32)[event, robot] + total[robot]
            expected = _goals(seed, robot, index, dst[event, robot], stations, ordinal)
            wrong = goal[event + 1, robot] != expected
            if np.any(wrong):
                k = int(np.argmax(wrong))
                raise InvalidTrace(
                    f"Unexpected job at frame {t + event[k] + 1}, robot {robot[k]}"
                )
        total += hit.sum(axis=0, dtype=np.int32)
        offset = max(0, warmup - t)
        delivered += hit[offset:].sum(axis=0, dtype=np.int32)
        waits += int(np.count_nonzero(src[offset:] == dst[offset:]))

    end_age = frames - 1 - last_delivery
    return Report(
        frames - 1 - int(warmup),
        n,
        int(delivered.sum()),
        waits,
        int(np.count_nonzero(delivered == 0)),
        int(np.percentile(end_age, 95, method="higher")),
        max_age,
        longest_wait,
    )
