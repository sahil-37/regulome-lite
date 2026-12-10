"""Research-mode pieces: annotations on a synthetic genome, the combiner, budgets, trust labels."""
import gzip

import numpy as np
import pandas as pd
import pytest

from regulome import prioritize as pz
from regulome.annotate import Annotator, inside, nearest


@pytest.fixture
def resources(tmp_path):
    r = tmp_path / "ann"
    r.mkdir()
    with gzip.open(r / "ncbiRefSeqCurated.txt.gz", "wt") as fh:      # bin name chrom strand txStart txEnd
        fh.write("0\tNM_1\tchrA\t+\t1000\t2000\n0\tNM_2\tchrA\t-\t1500\t2500\n")
    with gzip.open(r / "genomicSuperDups.txt.gz", "wt") as fh:       # bin chrom start end ... otherChrom (col 7)
        fh.write("0\tchrA\t300\t400\tx\t0\t+\tchrB\n0\tchrA\t600\t700\tx\t0\t+\tchrA\n")
    return r


def test_annotator(world, resources):
    v = pd.DataFrame({"chrom": ["chrA", "chrA", "chrA", "chrZ"], "pos": [350, 650, 2400, 10]})
    a = Annotator(world["fasta"], resources, umap=None, download=False).annotate(v)
    assert a.segdup.tolist() == [True, False, False, False]            # same-chromosome copies don't count
    assert a.tss_dist.tolist()[:3] == [650, 350, 100]                  # TSS at 1000 (+) and 2500 (- strand)
    seq = str(Annotator(world["fasta"], resources, umap=None, download=False).genome["chrA"][349 - 50:350 + 50])
    assert a.repeat_frac[0] == pytest.approx(sum(c.islower() for c in seq) / 101)
    assert np.isnan(a.repeat_frac[3]) and a.umap_k100.isna().all()


def test_interval_helpers():
    assert nearest(np.array([10, 20]), np.array([0, 14, 16, 30])).tolist() == [10, 4, 4, 10]
    iv = (np.array([5, 20]), np.array([10, 30]))
    assert inside(iv, np.array([4, 5, 9, 10, 25])).tolist() == [False, True, True, False, True]


def test_poisson_binomial_and_budget():
    p = np.array([0.9, 0.5, 0.1, 0.2])
    d = pz.poisson_binomial(p)
    assert d.sum() == pytest.approx(1) and (np.arange(5) * d).sum() == pytest.approx(p.sum())
    b = pz.budget(p, 2)
    assert b["indices"] == [0, 1] and b["expected"] == pytest.approx(1.4)
    assert b["interval"][0] <= 1.4 <= b["interval"][1]
    assert pz.expected_hits(np.zeros(5))["interval"] == [0, 0]


def test_combiner_learns_and_round_trips():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    y = (rng.random(2000) < 1 / (1 + np.exp(-(2 * X.a - 1)))).astype(float)
    m = pz.Combiner(["a", "b"]).fit(X, y)
    assert m.w[1] > 1 and abs(m.w[2]) < 0.3
    m2 = pz.Combiner.from_json(m.to_json())
    assert np.allclose(m.predict(X), m2.predict(X))
    X.loc[0, "b"] = np.nan                                          # a missing feature sits at the mean
    assert np.isfinite(m2.predict(X)).all()


def test_trust_labels():
    assert pz.trust_label("K562", 1.0, False, True) == ("validated", [])
    lab, why = pz.trust_label("HepG2", 0.5, True, True)
    assert lab == "plausible" and len(why) == 2
    assert pz.trust_label("T-cell", 1.0, False, True)[0] == "plausible"
    assert pz.trust_label("K562", 1.0, False, True, seq_model_held_out=False)[0] == "plausible"
    assert pz.trust_label("neuron", 1.0, False, False)[0] == "exploratory"
    assert "unknown" in pz.trust_label("K562", float("nan"), False, True)[1][0]


def test_direction():
    assert pz.direction(np.array([1., -2, 3]), np.array([.5, 1, 2])).tolist() == [1, 0, 1]


def test_recalibration_keeps_ranking_and_round_trips():
    X = pd.DataFrame({"a": np.linspace(-3, 3, 50)})
    m = pz.Combiner(["a"], mu=[0.0], sd=[1.0], w=[0.0, 1.0])
    raw = m.predict(X)
    m.recalibration = {"x": [0.0, 0.5, 1.0], "y": [0.0, 0.2, 0.6], "tau": 0.1}   # overconfident model, shrunk
    p = pz.Combiner.from_json(m.to_json()).predict(X)
    assert np.array_equal(np.argsort(-raw, kind="mergesort"), np.argsort(-p, kind="mergesort"))
    assert (p <= raw + 1e-12).all() and p.max() < 0.6
    assert np.allclose(m.predict(X, raw=True), raw)
    assert pz.Combiner(["a"]).to_json().get("recalibration") is None and pz.Combiner(["a"]).tau == 0.0


def test_list_level_spread_widens_interval():
    p = np.full(200, 0.5)
    exact, wide = pz.expected_hits(p), pz.expected_hits(p, tau=0.1)
    assert wide["expected"] == exact["expected"] == 100
    assert wide["interval"][0] < exact["interval"][0] and wide["interval"][1] > exact["interval"][1]
    sd = np.sqrt(50 + 100)                                           # binomial 50 + (0.1 * 100)^2
    assert wide["interval"][1] == int(np.ceil(100 + 1.6449 * sd))
    assert pz.budget(p, 10, tau=0.1)["interval"][1] <= 10
