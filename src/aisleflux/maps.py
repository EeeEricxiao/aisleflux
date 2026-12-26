"""Small connected layouts for training and for the offline simulator."""

from collections import deque

import numpy as np

from .core import Layout

FAMILIES = ("open", "racks", "scatter", "gates", "blocks", "docks")


def _connected(floor: np.ndarray) -> np.ndarray:
    """Keep the largest connected component, breaking ties in row-major order."""
    h, w = floor.shape
    seen = np.zeros_like(floor)
    best = []
    for y, x in zip(*np.nonzero(floor), strict=True):
        if seen[y, x]:
            continue
        queue = deque([(y, x)])
        seen[y, x] = True
        group = []
        while queue:
            a, b = queue.popleft()
            group.append((a, b))
            for i, j in [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]:
                if 0 <= i < h and 0 <= j < w and floor[i, j] and not seen[i, j]:
                    seen[i, j] = True
                    queue.append((i, j))
        if len(group) > len(best):
            best = group
    kept = np.zeros_like(floor)
    for i, j in best:
        kept[i, j] = True
    return kept


def generate(family: str, *, width: int = 22, height: int = 18, seed: int = 0) -> Layout:
    """Generate a 10–64 tile wide and high synthetic layout."""
    if not 10 <= width <= 64 or not 10 <= height <= 64:
        raise ValueError("Synthetic dimensions must be in [10, 64]")
    rng = np.random.default_rng(seed)
    y, x = np.indices((height, width))
    if family == "scatter":
        mask = _connected(rng.random((height, width)) > rng.uniform(0.10, 0.24))
    elif family == "gates":
        mask = np.ones_like(x, dtype=bool)
        for c in {width // 3, 2 * width // 3}:
            mask[:, c] = False
            for k in [
                int(rng.integers(0, height // 2 - 1)),
                int(rng.integers(height // 2, height - 1)),
            ]:
                mask[k : k + int(rng.integers(1, 4)), c] = True
    elif family == "blocks":
        dx, dy = rng.integers(4, 8, size=2)
        thick = int(rng.integers(1, 3))
        mask = (x % dx < thick) | (y % dy < thick) | (x == width - 1) | (y == height - 1)
    elif family in ("racks", "docks"):
        aisle = int(rng.integers(1, 4))
        shelf = int(rng.integers(1, 3))
        length = int(rng.integers(4, 9))
        mask = (
            (x < 2)
            | (x >= width - 2)
            | (y < 2)
            | (y >= height - 2)
            | ((x - 2) % (length + 2) >= length)
            | ((y - 2) % (aisle + shelf) >= shelf)
        )
    elif family == "open":
        mask = np.ones_like(x, dtype=bool)
    else:
        raise ValueError(f"Expected one of {FAMILIES}")
    text = np.where(mask, ".", "#")
    if family == "docks":
        text[:, 0] = text[:, -1] = "o"
    text = np.rot90(text, int(rng.integers(0, 2)) * 2)
    return Layout(["".join(r) for r in text])
