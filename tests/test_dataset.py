"""Dataset builder end to end on a synthetic genome and bigWigs (no network)."""
import numpy as np
import pandas as pd
import pytest
from conftest import BIN, LEN

from regulome.dataset import bin_bigwig, build, encode_sequence, interval_mask, load_meta, one_hot
from regulome.qc import summarize


def test_encode_and_one_hot():
    codes = encode_sequence("ACGTNacgtx")
    assert codes.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    oh = one_hot(codes)
    assert oh.shape == (10, 4) and oh[4].sum() == 0 and (oh.sum(1)[:4] == 1).all()


def test_interval_mask_edges():
    bed = pd.DataFrame({"chrom": ["c", "c", "d"], "start": [0, 64, 0], "end": [1, 96, 999]})
    m = interval_mask(bed, "c", 5, 32)
    assert m.tolist() == [True, False, True, False, False]    # [64,96) covers bin 2 only


def test_bin_bigwig_means_and_missing(world):
    v = bin_bigwig(str(world["raw"] / "SIG1.bigWig"), "chrA", LEN["chrA"] // BIN, BIN)
    assert v.shape == (100,)
    assert np.allclose(v[10:20], 10) and np.allclose(v[:10], 1)
    assert (bin_bigwig(str(world["raw"] / "SIG1.bigWig"), "chrZ", 5, BIN) == 0).all()


def test_build_end_to_end(world):
    out = world["tmp"] / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], out, BIN, {"valid": ["chrB"]},
          raw_dir=world["raw"], workers=1, log=lambda *_: None)
    meta = load_meta(out)
    assert meta["tracks"] == ["t1", "t2"] and meta["chroms"] == LEN and meta["split"] == {"valid": ["chrB"]}
    seq = np.load(out / "seq" / "chrA.npy")
    assert seq.shape == (LEN["chrA"],) and (seq[100:150] == 4).all()
    y = np.load(out / "targets" / "chrA.npy")
    assert y.shape == (100, 2) and y.dtype == np.float16
    assert np.allclose(y[10:20], [10, 50]) and np.allclose(y[30], [1, 5])
    mask = np.load(out / "mask" / "chrA.npy")
    assert mask[:2].all() and not mask[2:].any()
    assert np.load(out / "mask" / "chrB.npy")[-1]
    assert (out / "peaks" / "t1.bed.gz").exists()

    per, corr = summarize(out)
    t1 = per.set_index("track").loc["t1"]
    assert t1.peak_enrichment == pytest.approx(10.0, rel=1e-3)
    assert corr.loc["t1", "t2"] > 0.99           # log1p(x) vs log1p(5x): monotone, not exactly linear
