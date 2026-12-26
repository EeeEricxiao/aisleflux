"""Bundle the entire traffic lab, plots and worker into one offline HTML file."""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

from .wasm import ROOT, compile_wasm, models


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def content(binary: Path):
    def read(path):
        return (ROOT / path).read_text(encoding="utf8").strip()

    worker = (
        re.sub(r"^export ", "", read("web/engine.mjs"), flags=re.MULTILINE)
        + "\n"
        + read("web/worker.js")
    )
    data = {
        "wasm": base64.b64encode(binary.read_bytes()).decode("ascii"),
        "models": models(),
        "worker": worker,
        "study": json.loads(read("results/summary.json")),
    }
    html = read("web/index.html")
    for marker, value in {
        "/*theme*/": read("web/theme.css"),
        "/*data*/": compact(data),
        "/*app*/": read("web/app.js"),
    }.items():
        if html.count(marker) != 1:
            raise ValueError(f"Missing or duplicate placeholder {marker}")
        html = html.replace(marker, value)
    return (html + "\n").encode("utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=ROOT / "build/aisleflux.wasm")
    p.add_argument("--zig", default="zig")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "docs/index.html")
    args = p.parse_args()
    if not args.skip_build:
        compile_wasm(args.zig, args.binary)
    data = content(args.binary)
    if args.check:
        if args.output.read_bytes() != data:
            raise SystemExit("Published HTML differs from the build")
    else:
        args.output.write_bytes(data)
    print(f"{len(data):,} bytes, {args.output}")


if __name__ == "__main__":
    main()
