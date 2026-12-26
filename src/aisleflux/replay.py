"""A portable, bounded replay format with a JSON header and little-endian frames."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audit import Report, audit
from .core import POLICIES, Layout

FORMAT = "aisleflux/1"
MAX_HEADER = 131072


@dataclass(frozen=True, slots=True)
class Replay:
    rows: tuple[str, ...]
    seed: int
    policy: str
    drain: bool
    frames: np.ndarray

    def audit(self, warmup: int = 0) -> Report:
        """Check motion and jobs without calling the planner."""
        return audit(self.rows, self.frames, seed=self.seed, warmup=warmup)

    def reproduce(self) -> None:
        """Require exact agreement with the installed policy, in bounded chunks."""
        s = Layout(self.rows).start(
            self.frames.shape[1], policy=self.policy, seed=self.seed, drain=self.drain
        )
        for t in range(0, len(self.frames), 256):
            observed = self.frames[t : t + 257]
            reference = s.run(len(observed) - 1, record=True)
            if not np.array_equal(observed, reference):
                tick, robot, column = np.argwhere(observed != reference)[0]
                raise ValueError(
                    f"Divergence at frame {t + tick}, robot {robot}, column {column}"
                )

    def save(self, path: str | Path) -> None:
        """Save a seeded episode. Custom first jobs and custom weights are excluded."""
        self.audit()
        if self.policy not in POLICIES or not isinstance(self.drain, bool):
            raise ValueError("Invalid replay policy")
        meta = {
            "format": FORMAT,
            "rows": list(self.rows),
            "seed": int(self.seed),
            "policy": self.policy,
            "drain": self.drain,
            "ticks": len(self.frames) - 1,
            "robots": self.frames.shape[1],
        }
        data = (json.dumps(meta, separators=(",", ":")) + "\n").encode("ascii")
        with Path(path).open("xb") as dest:
            dest.write(data)
            dest.write(np.asarray(self.frames, dtype="<u2", order="C").data)

    @classmethod
    def load(cls, path: str | Path) -> Replay:
        """Parse the shape and exact byte count before attempting simulation."""
        with Path(path).open("rb") as f:
            line = f.readline(MAX_HEADER + 1)
            if len(line) > MAX_HEADER or not line.endswith(b"\n"):
                raise ValueError("Missing or oversized replay header")
            try:
                meta = json.loads(line)
            except (RecursionError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid replay JSON") from exc
            if not isinstance(meta, dict) or meta.get("format") != FORMAT:
                raise ValueError("Unknown replay format")
            for key, lo, hi in (
                ("ticks", 0, 65535),
                ("robots", 1, 4096),
                ("seed", 0, 2**32 - 1),
            ):
                if type(meta.get(key)) is not int or not lo <= meta[key] <= hi:
                    raise ValueError(f"Invalid replay {key}")
            rows = meta.get("rows")
            if (
                not isinstance(rows, list)
                or not rows
                or not isinstance(rows[0], str)
                or not rows[0]
                or len(rows[0]) * len(rows) > 16384
                or any(
                    not isinstance(r, str) or len(r) != len(rows[0]) or set(r) - set("#o.")
                    for r in rows
                )
            ):
                raise ValueError("Invalid replay map")
            if meta.get("policy") not in POLICIES or type(meta.get("drain")) is not bool:
                raise ValueError("Invalid replay policy")
            shape = (meta["ticks"] + 1, meta["robots"], 2)
            size = 4 * shape[0] * shape[1]
            offset = f.tell()
            if f.seek(0, 2) != offset + size:
                raise ValueError("Truncated or extra frame data")
            f.seek(offset)
            frames = np.frombuffer(f.read(size), dtype="<u2").reshape(shape)
        return cls(tuple(rows), meta["seed"], meta["policy"], meta["drain"], frames)
