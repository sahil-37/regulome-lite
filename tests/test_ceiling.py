"""Replicate ceiling, pooled bins, peak labels and the deep evaluation (no network)."""
import gzip
import json

import numpy as np
import pytest

from regulome.ceiling import (
    block_stats,
    bootstrap,
    calibration,
    ceiling,
    deep_eval,
    peak_bins,
    pearson,
    pool,
    read_peaks,
    score,
    spearman_brown,
)


def test_ceiling_matches_a_perfect_model_on_simulated_replicates():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=200_000)
    reps = [truth + rng.normal(scale=1.2, size=truth.size) for _ in range(3)]
    pooled = np.mean(reps, axis=0)
    c = ceiling(reps)
    perfect = np.corrcoef(truth, pooled)[0, 1]                 # the best any prediction can do
    assert c["replicates"] == 3 and c["ceiling"] == pytest.approx(perfect, abs=0.005)
    assert spearman_brown(0.5, 1) == 0.5 and spearman_brown(0.5, 2) == pytest.approx(2 / 3)
    assert ceiling(reps[:1])["ceiling"] is None


def test_pool_means_bins_and_requires_every_part_unmasked():
    x = np.arange(8, dtype=float).reshape(1, 8)
    w = np.ones((1, 8), bool)
    w[0, 5] = False
    xs, ws = pool(x, w, 4)
    assert xs.tolist() == [[1.5, 5.5]] and ws.tolist() == [[True, False]]


def test_peak_bins_marks_overlaps(tmp_path):
    p = tmp_path / "p.bed.gz"
    with gzip.open(p, "wt") as fh:
        fh.write("chrA\t40\t100\tx\nchrB\t0\t10\ty\n")
    m = peak_bins(read_peaks(p), "chrA", 10, 32)
    assert m.tolist() == [False, True, True, True] + [False] * 6     # 40..99 -> bins 1..3


def test_score_is_perfect_for_a_perfect_prediction():
    rng = np.random.default_rng(1)
    y = rng.gamma(1.0, 2.0, size=(5, 64, 1))
    w = np.ones((5, 64), bool)
    pk = {"t": y[..., 0] > 3}
    out = score(y, y, w, ["t"], pk, {"t": [y[..., 0], y[..., 0] * 1.0]})
    assert out["t"]["32bp"]["r"] == pytest.approx(1.0) and out["t"]["1kb"]["r"] == pytest.approx(1.0)
    assert out["t"]["peaks"]["auprc"] == pytest.approx(1.0)
    assert out["t"]["32bp"]["fraction_of_ceiling"] == pytest.approx(1.0)


def test_deep_eval_runs_end_to_end(world, tmp_path):
    from regulome.dataset import build
    from regulome.train import train
    root = tmp_path / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], root, 32, {}, raw_dir=world["raw"],
          workers=1, log=lambda *_: None)
    n = len(np.load(root / "mask" / "chrA.npy"))
    (root / "replicates").mkdir()
    tracks = json.loads((root / "meta.json").read_text())["tracks"]
    t = np.load(root / "targets" / "chrA.npy")
    rng = np.random.default_rng(0)
    for i, name in enumerate(tracks):
        for acc in ("R1", "R2"):
            np.save(root / "replicates" / f"{name}.{acc}.chrA.npy", t[:, i] * rng.uniform(0.5, 1.5, size=n))
    (root / "replicates" / "index.json").write_text(json.dumps({k: ["R1", "R2"] for k in tracks}))
    (root / "peaks").mkdir(exist_ok=True)
    with gzip.open(root / "peaks" / f"{tracks[0]}.bed.gz", "wt") as fh:
        fh.write("chrA\t0\t1600\tp\n")
    cfg = {"out": str(tmp_path / "run"), "wandb": None,
           "data": {"root": str(root), "train": ["chrA"], "valid": ["chrA"], "seq_len": 1024, "crop_bins": 4},
           "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0},
           "train": {"batch_size": 4, "lr": 3e-3, "steps": 6, "eval_every": 6, "log_every": 6, "workers": 0,
                     "device": "cpu"}}
    train(cfg, log=lambda *_: None)
    res = deep_eval(tmp_path / "run" / "best.pt", root, chrom="chrA", device="cpu")
    tr = res["tracks"][tracks[0]]
    assert tr["32bp"]["replicates"] == 2 and 0 < tr["32bp"]["ceiling"] <= 1
    assert "auprc" in tr["peaks"] and np.isfinite(res["summary"]["r_32bp"])
    assert res["summary"]["tracks_with_ceiling"] == len(tracks) and "pooled_vs_mean_of_replicates_r" in tr
    ci = bootstrap(res["block_stats"], res["block_stats"], n=50)
    assert ci["b_minus_a"]["r_32bp"]["value"] == 0 and ci["a"]["r_32bp"]["value"] == pytest.approx(
        np.mean([v["32bp"]["r"] for v in res["tracks"].values()]), abs=1e-6)


def test_calibration_shows_flattened_tops():
    y = np.random.default_rng(2).gamma(1.0, 5.0, size=20_000)
    flat = calibration(0.5 * y, y)
    assert all(abs(g["ratio"] - 0.5) < 1e-9 for g in flat)              # uniform under-call: flat ratio
    squashed = calibration(np.minimum(y, 10.0), y)
    assert squashed[-1]["ratio"] < squashed[0]["ratio"]                  # clipped tops: ratio falls at the top


def test_block_bootstrap_point_estimate_and_pairing():
    rng = np.random.default_rng(3)
    y = rng.gamma(1.0, 2.0, size=(40, 32, 2))
    w = np.ones((40, 32), bool)
    noisy = y * rng.uniform(0.3, 1.7, size=y.shape)
    reps = {n: [y[..., t] * rng.uniform(0.5, 1.5, size=(40, 32)) for _ in range(2)] for t, n in enumerate("ab")}
    blocks = [i // 4 for i in range(40)]
    a = block_stats(noisy, y, w, ["a", "b"], None, reps, blocks)
    b = block_stats(y, y, w, ["a", "b"], None, reps, blocks)
    direct = np.mean([pearson(np.log1p(noisy[..., t][w]), np.log1p(y[..., t][w])) for t in range(2)])
    ci = bootstrap(a, b, n=200)
    assert ci["a"]["r_32bp"]["value"] == pytest.approx(direct)
    lo, hi = ci["a"]["r_32bp"]["ci"]
    assert lo <= direct <= hi
    assert ci["b"]["r_32bp"]["value"] == pytest.approx(1.0) and ci["b_minus_a"]["r_32bp"]["ci"][0] > 0


def test_ceiling_is_dropped_when_the_pooled_track_is_not_the_mean_of_its_replicates():
    rng = np.random.default_rng(4)
    y = rng.gamma(1.0, 2.0, size=(10, 64, 1))
    w = np.ones((10, 64), bool)
    good = score(y, y, w, ["t"], None, {"t": [y[..., 0] * 0.9, y[..., 0] * 1.1]})
    bad = score(y, y, w, ["t"], None, {"t": [rng.gamma(1.0, 2.0, size=(10, 64)) for _ in range(2)]})
    assert good["t"]["32bp"]["fraction_of_ceiling"] is not None
    assert bad["t"]["32bp"]["ceiling_invalid"] and bad["t"]["32bp"]["fraction_of_ceiling"] is None


def test_calibration_by_prediction_is_unbiased_by_measurement_noise():
    rng = np.random.default_rng(5)
    truth = rng.gamma(1.0, 5.0, size=(500, 400, 1))
    y = truth * rng.gamma(4.0, 0.25, size=truth.shape)                  # noisy measurement, mean = truth
    w = np.ones((500, 400), bool)
    out = score(truth, y, w, ["t"])["t"]
    assert all(abs(g["ratio"] - 1) < 0.05 for g in out["calibration_by_prediction"])   # truth is calibrated
