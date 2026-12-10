"""Variant scoring and the uncertainty-study statistics, on synthetic data (no network)."""
import numpy as np
import pandas as pd
import pytest

from regulome.model import SeqModel
from regulome.uq_eval import Logistic, average_precision, bootstrap_ap, loci, risk_coverage, spearman
from regulome.variants import assert_held_out, check_alleles, ensemble_stats, score

SEQ_LEN = 1024


def _model(seed=0):
    import torch
    torch.manual_seed(seed)
    return SeqModel(2, SEQ_LEN, 32, 8, channels=(8, 8, 8, 8, 8), n_layers=1, n_heads=2).eval()


def test_check_alleles_swaps_and_drops():
    seq = np.array([0, 1, 2, 3, 0], dtype=np.uint8)                  # A C G T A
    d = pd.DataFrame({"pos": [2, 3, 4], "ref": ["C", "A", "A"], "alt": ["T", "G", "C"],
                      "log2Skew": [0.5, 0.7, 0.9]})
    out = check_alleles(seq, d)
    assert list(out.pos) == [2, 3]                                   # pos 4 is T: matches neither allele
    assert out.loc[1, "ref"] == "G" and out.loc[1, "alt"] == "A" and out.loc[1, "log2Skew"] == -0.7


def test_score_is_zero_for_no_change_and_antisymmetric():
    rng = np.random.default_rng(0)
    seq = rng.integers(0, 4, 5000).astype(np.uint8)
    pos = np.array([1500, 2600, 4000])
    ref, alt = seq[pos - 1], (seq[pos - 1] + 1) % 4
    m = _model()
    assert np.allclose(score(m, seq, pos, ref, ref, radius=64), 0, atol=1e-6)
    fwd = score(m, seq, pos, ref, alt, radius=64)
    seq2 = seq.copy()
    seq2[pos - 1] = alt                                              # the alt genome, scored back to ref
    back = score(m, seq2, pos, alt, ref, radius=64)
    assert fwd.shape == (3, 2) and np.allclose(fwd, -back, atol=1e-5)


def test_ensemble_variance_is_zero_for_identical_seeds():
    rng = np.random.default_rng(1)
    seq = rng.integers(0, 4, 4000).astype(np.uint8)
    pos = np.array([1200, 2500])
    ref, alt = seq[pos - 1], (seq[pos - 1] + 2) % 4
    same = np.stack([score(_model(0), seq, pos, ref, alt, radius=64) for _ in range(3)])
    mu, var = ensemble_stats(same)
    assert np.allclose(var, 0, atol=1e-10)
    diff = np.stack([score(_model(s), seq, pos, ref, alt, radius=64) for s in range(3)])
    assert (ensemble_stats(diff)[1] > 0).all()


def test_held_out_guard():
    assert_held_out(["chr8"], ["chr1", "chr2"])
    with pytest.raises(ValueError):
        assert_held_out(["chr8", "chr2"], ["chr1", "chr2"])


def test_average_precision_and_spearman():
    assert average_precision([1, 0, 1, 0], [4, 3, 2, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([1, 1, 0, 0], [4, 3, 2, 1]) == 1.0
    assert spearman([1, 2, 3, 4], [10, 20, 30, 45]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_loci_chain_nearby_variants():
    ids = loci(np.array(["chr8"] * 4 + ["chr9"]), np.array([100, 20_000, 200_000, 230_000, 100]))
    assert ids[0] == ids[1] and ids[2] == ids[3] and len(set(ids)) == 3


def test_logistic_recovers_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(2 * X[:, 0])))).astype(float)
    p = Logistic(lam=1e-3).fit(X, y).predict(X)
    assert average_precision(y, p) > average_precision(y, X[:, 1]) + 0.2


def _synthetic(n=3000, seed=0):
    """Measured skew = truth; prediction = truth + noise whose size is the reported sd."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=n)
    sd = rng.uniform(0.05, 2.0, n)
    return pd.DataFrame({"mu": truth + rng.normal(size=n) * sd, "sd": sd, "log2Skew": truth,
                         "emVar": np.abs(truth) > 1.5, "active": True, "k562_dnase": rng.random(n),
                         "umap_k100": 1.0, "repeat_frac": 0.0, "locus_id": np.arange(n) // 3})


def test_risk_coverage_rewards_an_informative_gate():
    rc = risk_coverage(_synthetic(), random_reps=5).set_index(["gate", "coverage"])
    assert rc.loc[("sd", 0.4), "spearman_active"] > rc.loc[("random", 0.4), "spearman_active"] + 0.1
    assert rc.loc[("sd", 1.0), "spearman_active"] == pytest.approx(rc.loc[("random", 1.0), "spearman_active"])


def test_bootstrap_ci_contains_the_point_estimate():
    df = _synthetic()
    scores = {"good": df.mu.abs().to_numpy(), "noise": np.random.default_rng(1).random(len(df))}
    out = bootstrap_ap(df, scores, [("good", "noise")], n=100)
    lo, hi = out["diff"]["good - noise"]["ci"]
    assert lo <= out["diff"]["good - noise"]["value"] <= hi and lo > 0
