import json
from dataclasses import replace

import numpy as np
import pytest

from aisleflux import Layout
from aisleflux.cli import main
from aisleflux.replay import Replay


@pytest.mark.parametrize("ticks", [0, 1, 255, 256, 257, 1023])
def test_round_trip_and_header(tmp_path, ticks):
    g = Layout([".o..", "....", "o.#."])
    t = g.start(8, seed=124, policy="keep").run(ticks, record=True)
    a = Replay(g.rows, 124, "keep", True, t)
    path = tmp_path / "run.aflux"
    a.save(path)
    b = Replay.load(path)
    np.testing.assert_array_equal(b.frames, a.frames)
    assert b.audit() == a.audit()
    b.reproduce()
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        a.save(path)
    assert original == path.read_bytes()


def test_audit_and_reproduction_are_distinct():
    g = Layout(["...."] * 4)
    s = g.start(7, policy="lane", seed=12)
    a = Replay(g.rows, 12, "lane", True, s.run(103, record=True))
    wrong = replace(a, policy="pibt")
    assert a.audit() == wrong.audit()
    with pytest.raises(ValueError, match="Divergence"):
        wrong.reproduce()


@pytest.mark.parametrize(
    "change",
    [
        {"format": "outdated"},
        {"rows": []},
        {"rows": [".", ".o"]},
        {"rows": ["🚀."]},
        {"rows": ["." * 16385]},
        {"rows": [3]},
        {"seed": 2**32},
        {"robots": 0},
        {"ticks": 0.5},
        {"ticks": True},
        {"drain": 1},
        {"policy": "fifo"},
        {"ticks": 65535},
        {"robots": 4097},
    ],
)
def test_reject_malformed_meta(tmp_path, change):
    path = tmp_path / "invalid.aflux"
    valid = {
        "format": "aisleflux/1",
        "policy": "pibt",
        "rows": [".."],
        "seed": 123,
        "ticks": 0,
        "robots": 1,
        "drain": True,
    }
    path.write_bytes(json.dumps(valid | change).encode() + b"\n" + b"\x00\x00\x01\x00")
    with pytest.raises(ValueError):
        Replay.load(path)


@pytest.mark.parametrize("data", [b"x" * 131073 + b"\n", b"not a replay", b"{{\n", b"null\n"])
def test_reject_bad_headers(tmp_path, data):
    p = tmp_path / "bad.aflux"
    p.write_bytes(data)
    with pytest.raises(ValueError):
        Replay.load(p)


def test_cli_save_reproduce(tmp_path, capsys):
    path = tmp_path / "warehouse.aflux"
    main(
        [
            "run",
            "--policy",
            "keep",
            "--seed",
            "55",
            "--save",
            str(path),
            "--watch",
            "2",
            "--warmup",
            "23",
        ]
    )
    a = json.loads(capsys.readouterr().out)
    main(["audit", str(path), "--reproduce", "--warmup", "23"])
    b = json.loads(capsys.readouterr().out)
    assert b["reproduced"]
    assert a["verified_window"] == b["verified_window"]
    actions = a["last_decision"]["actions"]
    assert sum(row["executed"] for row in actions.values()) == 1
    assert all(len(row["features"]) == 32 for row in actions.values())
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(SystemExit):
        main(["audit", str(path)])
