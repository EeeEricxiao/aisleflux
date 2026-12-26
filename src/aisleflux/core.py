"""Reusable immutable layouts and deterministic, independent simulation episodes."""

from __future__ import annotations

import ctypes as ct
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from operator import index
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._ffi import buffer, check, lib

POLICIES = ("pibt", "keep", "lane", "linear", "neural")
FEATURES = (
    "bias",
    "progress",
    "wait",
    "continue",
    "reverse",
    "finish",
    "near_goal",
    "inherited",
    "occupied",
    "opposed",
    "following",
    "stationary_neighbor",
    "degree",
    "neighbors",
    "shorter_exits",
    "open_exits",
    "demand",
    "clear_ahead",
    "shorter_ahead",
    "lane",
    "wall_left",
    "wall_right",
    "occupied_left",
    "occupied_right",
    "flow",
    "cross_flow",
    "traffic",
    "queue",
    "flow_ahead",
    "traffic_ahead",
    "drought",
    "distance",
)
PARAMETERS = {"linear": 32, "neural": 296}
DIRECTIONS = ("north", "east", "south", "west", "wait")
MAX_TICKS = 65535


def _int(name: str, value: int, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    value = index(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def _array(data: ArrayLike, shape: tuple[int, ...], low: int, high: int, dtype) -> np.ndarray:
    a = np.asarray(data)
    if a.shape != shape or a.dtype.kind not in "iu" or a.min() < low or a.max() > high:
        raise ValueError(f"Expected integers of shape {shape}, each between {low} and {high}")
    return np.array(a, dtype=dtype, order="C", copy=True)


@lru_cache(maxsize=2)
def _bundled(policy: str) -> tuple[int, ...]:
    model = json.loads(
        (Path(__file__).with_name("models") / f"{policy}.json").read_text(encoding="utf8")
    )
    if model["abi"] != 1 or model["policy"] != policy or model["scale"] != 256:
        raise ValueError("Model metadata is incompatible with the simulator")
    return tuple(model["weights"])


def weights(policy: str = "neural") -> NDArray[np.int16]:
    """Return a new copy of a shipped fixed-point policy."""
    if policy not in PARAMETERS:
        raise ValueError(f"Expected one of {tuple(PARAMETERS)}")
    return _array(_bundled(policy), (PARAMETERS[policy],), -2048, 2048, np.int16)


@dataclass(frozen=True, slots=True)
class Stats:
    """Episode totals. Work credits shortest path length only at task completion."""

    ticks: int
    jobs: int
    progress: int
    waits: int
    inheritances: int
    backtracks: int
    peak_depth: int
    max_age: int
    work: int
    blocked: int

    @property
    def throughput(self) -> float:
        return self.jobs / self.ticks if self.ticks else 0.0


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Layout:
    """A 4-neighbor grid. Tile numbers are row-major and include walls."""

    rows: tuple[str, ...]
    width: int
    height: int
    free: int
    stations: int
    _ptr: object

    def __init__(self, rows: Sequence[str]):
        if isinstance(rows, str):
            rows = rows.splitlines()
        rows = tuple(rows)
        if not rows or any(
            not isinstance(r, str) or not r or len(r) != len(rows[0]) for r in rows
        ):
            raise ValueError("Expected a non-empty rectangular sequence of grid rows")
        if len(rows) * len(rows[0]) > 16384:
            check(1)
        if set("".join(rows)) - set("#.o"):
            check(2)
        tiles = "".join(rows).encode("ascii")
        free = len(tiles) - tiles.count(b"#")
        size = lib.af_graph_bytes(free)
        if not size:
            check(1)
        ptr = buffer(size)
        check(lib.af_graph_init(ptr, size, tiles, len(rows[0]), len(rows)))
        for key, val in (
            ("rows", rows),
            ("width", len(rows[0])),
            ("height", len(rows)),
            ("free", free),
            ("stations", tiles.count(b"o") or free),
            ("_ptr", ptr),
        ):
            object.__setattr__(self, key, val)

    @classmethod
    def read(cls, path: str | Path) -> Layout:
        """Read plain ASCII or a Moving AI octile file. Motion is always 4-connected."""
        rows = Path(path).read_text(encoding="utf8").splitlines()
        if rows and rows[0] == "type octile":
            if (
                len(rows) < 5
                or rows[3] != "map"
                or rows[1] != f"height {len(rows) - 4}"
                or rows[2] != f"width {len(rows[4])}"
            ):
                raise ValueError("Invalid octile header")
            rows = [r.translate(str.maketrans("@T", "##")) for r in rows[4:]]
        return cls(rows)

    def start(
        self,
        count: int,
        *,
        seed: int = 0,
        policy: str = "neural",
        params: ArrayLike | None = None,
        assignments: ArrayLike | None = None,
        drain: bool = True,
    ) -> Simulation:
        """Start a fresh episode with optional (start, first goal) tile pairs."""
        return Simulation(
            self,
            count,
            seed=seed,
            policy=policy,
            params=params,
            assignments=assignments,
            drain=drain,
        )


class Simulation:
    """A stateful episode. Each run continues from the last frame."""

    __slots__ = ("_layout", "_count", "_state", "_lock", "_time", "_watched")

    def __init__(
        self,
        layout: Layout,
        count: int,
        *,
        seed: int = 0,
        policy: str = "neural",
        params: ArrayLike | None = None,
        assignments: ArrayLike | None = None,
        drain: bool = True,
    ):
        self._layout = layout
        self._count = count = _int("count", count, 1, min(4096, layout.free))
        seed = _int("seed", seed, 0, 2**32 - 1)
        if policy not in POLICIES:
            raise ValueError(f"Expected one of {POLICIES}")
        if policy in PARAMETERS:
            params = (
                weights(policy)
                if params is None
                else _array(params, (PARAMETERS[policy],), -2048, 2048, np.int16)
            )
        elif params is not None:
            raise ValueError("Heuristic policies do not accept weights")
        if assignments is not None:
            assignments = _array(
                assignments, (count, 2), 0, layout.height * layout.width - 1, np.uint16
            )
        self._state = buffer(lib.af_state_bytes())
        self._lock = Lock()
        self._time = 0
        self._watched = None
        check(
            lib.af_reset(
                layout._ptr,
                self._state,
                count,
                seed,
                POLICIES.index(policy),
                None if params is None else params.ctypes.data,
                None if assignments is None else assignments.ctypes.data,
                int(bool(drain)),
            )
        )

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def count(self) -> int:
        return self._count

    @property
    def stats(self) -> Stats:
        out = (ct.c_int32 * 10)()
        with self._lock:
            lib.af_stats(self._state, out)
        return Stats(*out)

    def run(self, steps: int, *, record: bool = False) -> NDArray[np.uint16] | None:
        """Advance the simulator. Optional trace has shape [steps + 1, count, 2].

        Trace columns contain tile IDs for position and active goal, including
        the new goal in the frame where a robot finishes a job.
        """
        with self._lock:
            steps = _int("steps", steps, 0, MAX_TICKS - self._time)
            trace = np.empty((steps + 1, self._count, 2), dtype=np.uint16) if record else None
            check(
                lib.af_run(
                    self._layout._ptr,
                    self._state,
                    steps,
                    None if trace is None else trace.ctypes.data,
                )
            )
            self._time += steps
            return trace

    def watch(self, robot: int | None) -> None:
        """Record candidate features for one robot (zero-based), or stop watching."""
        with self._lock:
            i = -1 if robot is None else _int("robot", robot, 0, self._count - 1)
            check(lib.af_watch(self._state, i))
            self._watched = None if robot is None else self._time

    def inspect(self) -> NDArray[np.int32]:
        """Return the last watched [tile, available, score, executed, *features] rows."""
        out = np.empty((5, len(FEATURES) + 4), dtype=np.int32)
        with self._lock:
            if self._watched is None or self._watched == self._time:
                raise RuntimeError("Call watch(robot) and run at least one tick first")
            lib.af_inspect(self._state, out.ctypes.data)
        return out
