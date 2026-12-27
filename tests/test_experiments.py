import csv
import json
from pathlib import Path

import numpy as np
import pytest

from aisleflux import PARAMETERS, weights
from experiments.benchmark import POLICIES, options, read_map, suite
from experiments.replicas import PRIMARY, REPLICAS, analyze
from experiments.report import CELLS, compare, read, summary
from experiments.select import SEEDS
from experiments.train import initialize, quantize, ranks

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_all_model_versions_are_selected_by_validation_only():
    records = json.loads((RESULTS / "training.json").read_text(encoding="utf8"))["runs"]
    budgets = []
    for p, size in PARAMETERS.items():
        candidates = []
        ds = []
        for seed in SEEDS:
            r = records[f"{p}-{seed}"]
            assert r["config"]["seed"] == seed and r["config"]["policy"] == p
            assert [e["generation"] for e in r["history"]] == list(range(0, 641, 40))
            candidates.extend(
                (e["relative_jobs"], -seed, -e["generation"]) for e in r["history"]
            )
            ds.append([e["train_decisions"] for e in r["history"]])
        budgets.append(ds)
        _, s, g = max(candidates)
        chosen = json.loads(
            (ROOT / "src/aisleflux/models" / (p + ".json")).read_text(encoding="utf8")
        )
        assert (-s, -g) == (chosen["seed"], chosen["generation"])
        np.testing.assert_array_equal(weights(p), chosen["weights"])
        assert weights(p).shape == (size,)
    assert budgets[0] == budgets[1]


def test_ranks_equal_rewards_and_quantizer():
    np.testing.assert_allclose(ranks(np.array([77, 1, 77, 88.0])), [0, -0.5, 0, 0.5])
    np.testing.assert_array_equal(ranks(np.ones(42)), np.zeros(42))
    x = np.array([-10.0, -0.5 / 256, 0, 1.5 / 256, 8, 10])
    np.testing.assert_array_equal(quantize(x), [-2048, 0, 0, 2, 2048, 2048])
    for name, n in PARAMETERS.items():
        a = initialize(name, 217)
        assert a.shape == (n,)
        np.testing.assert_array_equal(a, initialize(name, 217))


def test_additional_checkpoint_manifest_and_primary_contrast():
    models = json.loads((RESULTS / "replicas.json").read_text(encoding="utf8"))
    history = json.loads((RESULTS / "training.json").read_text(encoding="utf8"))["runs"]
    assert set(models) == {f"{p}-{seed}" for p in PARAMETERS for seed in REPLICAS}
    for label, record in models.items():
        assert len(record["weights"]) == PARAMETERS[record["policy"]]
        best = max(history[label]["history"], key=lambda item: item["relative_jobs"])
        assert best["generation"] == record["generation"]
    results = analyze(RESULTS / "trials.csv", RESULTS / "replicas.csv")
    main = json.loads((RESULTS / "summary.json").read_text(encoding="utf8"))["neural_vs"]
    assert sorted(int(k) for k in results) == list(SEEDS)
    for p in ("pibt", "linear"):
        np.testing.assert_allclose(
            results[str(PRIMARY)][p]["per_cell_pct"], main[p]["per_cell_pct"]
        )


def test_ablation_is_local_and_does_not_change_weights():
    before = weights()
    ablated = options("memoryless")["params"]
    off = before.copy()
    off[24:30] = 0
    off[32 + 24 * 8 : 32 + 30 * 8] = 0
    np.testing.assert_array_equal(off, ablated)
    ablated[:] = 0
    np.testing.assert_array_equal(weights(), before)


def test_full_manifest_and_recomputed_summary():
    rows = read(RESULTS / "trials.csv")
    stats = summary(rows)
    truth = json.loads((RESULTS / "summary.json").read_text(encoding="utf8"))
    assert stats["trials"] == 3072
    assert stats["verified_moves"] == 2792816640
    assert tuple(map(tuple, truth["cells"])) == CELLS
    for name, fields in stats["policies"].items():
        for key, value in fields.items():
            np.testing.assert_allclose(value, truth["policies"][name][key], atol=1e-10)
    for name, fields in stats["neural_vs"].items():
        for key, value in fields.items():
            np.testing.assert_allclose(value, truth["neural_vs"][name][key], atol=1e-10)


def test_paired_statistics_include_gridlock_and_resample_same_seeds():
    a = np.array([[0, 0], [3, 1], [3, 1]])
    b = np.array([[0, 0], [1, 0], [1, 0]])
    estimates = compare(a, b, np.array([[0, 0], [1, 1], [0, 1], [1, 0]]))
    assert estimates["wins"] == 2 and estimates["ties"] == 1
    assert estimates["median_pct"] == 100
    assert estimates["ci95_pct"] == [100, 100]


def test_benchmark_miniature_and_rejection_of_partial_results(tmp_path):
    path = tmp_path / "demo.csv"
    assert suite(path, tmp_path, workers=2, smoke=True) == 96
    with path.open(encoding="utf8") as f:
        trials = list(csv.DictReader(f))
    assert set(r["policy"] for r in trials) == set(POLICIES)
    with pytest.raises(ValueError, match="Different scoring window"):
        read(path)
    with (RESULTS / "trials.csv").open(encoding="utf8") as source:
        record = next(csv.DictReader(source))
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=record.keys())
        writer.writeheader()
        writer.writerow(record)
    with pytest.raises(ValueError, match="Incomplete"):
        read(path)
    with path.open("a", encoding="utf8", newline="") as f:
        csv.DictWriter(f, fieldnames=record.keys()).writerow(record)
    with pytest.raises(ValueError, match="Duplicate"):
        read(path)


def test_verify_map_before_use(tmp_path):
    import zipfile

    name = "empty-32-32"
    with zipfile.ZipFile(tmp_path / f"{name}.map.zip", "w") as z:
        z.writestr(name + ".map", "forged")
    with pytest.raises(ValueError, match="contents"):
        read_map(tmp_path, name)
    with pytest.raises(ValueError, match="Unknown"):
        read_map(tmp_path, "../../other")
