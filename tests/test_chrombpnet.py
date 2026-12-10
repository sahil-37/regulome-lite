"""The ChromBPNet port: weights written in the Keras HDF5 layout load into the PyTorch module and give the
same outputs as a direct numpy implementation of the Keras layers. (modal_app/chrombpnet_check.py checks
the real ENCODE files against TensorFlow itself.)"""
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
torch = pytest.importorskip("torch")

from regulome import chrombpnet as cb  # noqa: E402

F, N_DIL = 8, 2


def _keras_weights(rng):
    w = {"wo_bias_bpnet_1st_conv": [rng.normal(0, .3, (21, 4, F)), rng.normal(0, .1, F)]}
    for i in range(1, N_DIL + 1):
        w[f"wo_bias_bpnet_{i}conv"] = [rng.normal(0, .2, (3, F, F)), rng.normal(0, .1, F)]
    w["wo_bias_bpnet_prof_out_precrop"] = [rng.normal(0, .2, (75, F, 1)), rng.normal(0, .1, 1)]
    w["wo_bias_bpnet_logcount_predictions"] = [rng.normal(0, .2, (F, 1)), rng.normal(0, .1, 1)]
    return {k: [a.astype(np.float32) for a in v] for k, v in w.items()}


def _write_h5(path, weights):
    with h5py.File(path, "w") as h:
        g = h.create_group("model_weights")
        for layer, (k, b) in weights.items():
            sub = g.create_group(layer).create_group(layer)
            sub["kernel:0"], sub["bias:0"] = k, b


def _conv(x, k, b, dil=1):                       # Keras Conv1D, 'valid': x [L, in], k [width, in, out]
    width = k.shape[0]
    n = x.shape[0] - dil * (width - 1)
    return sum(x[j * dil:j * dil + n] @ k[j] for j in range(width)) + b


def _keras_numpy(x, w):
    h = np.maximum(_conv(x, *w["wo_bias_bpnet_1st_conv"]), 0)
    for i in range(1, N_DIL + 1):
        c = np.maximum(_conv(h, *w[f"wo_bias_bpnet_{i}conv"], dil=2 ** i), 0)
        cut = (len(h) - len(c)) // 2
        h = c + h[cut:len(h) - cut]
    p = _conv(h, *w["wo_bias_bpnet_prof_out_precrop"])[:, 0]
    cut = len(p) // 2 - cb.OUTPUT_LEN // 2
    k, b = w["wo_bias_bpnet_logcount_predictions"]
    return p[cut:cut + cb.OUTPUT_LEN], (h.mean(0) @ k + b)[0]


def test_port_matches_keras_layers(tmp_path):
    rng = np.random.default_rng(0)
    w = _keras_weights(rng)
    _write_h5(tmp_path / "m.h5", w)
    m = cb.load_keras_h5(tmp_path / "m.h5")
    assert m.filters == F and m.n_dil_layers == N_DIL
    codes = rng.integers(0, 5, (2, cb.INPUT_LEN)).astype(np.uint8)          # includes N (4)
    x = cb._one_hot(codes)
    with torch.no_grad():
        p, c = m(torch.from_numpy(x))
    for i in range(2):
        rp, rc = _keras_numpy(x[i].astype(np.float64), w)
        assert np.allclose(p[i].numpy(), rp, atol=1e-4) and abs(c[i].item() - rc) < 1e-4
    cb.save_pt(m, tmp_path / "m.pt", {"fold": 1})
    m2 = cb.load_pt(tmp_path / "m.pt")
    with torch.no_grad():
        assert torch.allclose(m2(torch.from_numpy(x))[1], c)


def test_variant_scores_are_antisymmetric_and_strand_averaged(tmp_path):
    rng = np.random.default_rng(1)
    _write_h5(tmp_path / "m.h5", _keras_weights(rng))
    m = cb.load_keras_h5(tmp_path / "m.h5")
    seq = rng.integers(0, 4, 6000).astype(np.uint8)
    pos = np.array([2500, 3000, 3500])
    ref = seq[pos - 1]
    alt = (ref + 1) % 4
    fwd = cb.score_variants([m], seq, pos, ref, alt)
    back = cb.score_variants([m], seq, pos, alt, ref)
    assert np.allclose(fwd["logfc"], -back["logfc"], atol=1e-5)
    assert np.allclose(fwd["jsd"], back["jsd"], atol=1e-5) and (fwd["jsd"] >= 0).all()
    same = cb.score_variants([m], seq, pos, ref, ref)
    assert np.allclose(same["logfc"], 0) and np.allclose(same["jsd"], 0, atol=1e-6)
    # the reverse-complemented chromosome gives the same effects at the mirrored positions
    rc_seq = (3 - seq)[::-1].copy()
    rpos = len(seq) - pos + 1
    rc = cb.score_variants([m], rc_seq, rpos, 3 - ref, 3 - alt)
    assert np.allclose(rc["logfc"], fwd["logfc"], atol=1e-4)


def test_held_out_folds_use_test_chromosomes_only():
    man = {"folds": {"0": {"split": {"test": ["chr1"], "valid": ["chr8"], "train": ["chr9"]}},
                     "1": {"split": {"test": ["chr8", "chr9"], "valid": ["chr12"], "train": ["chr1"]}}}}
    assert cb.held_out_folds(man, "chr8") == [1] and cb.held_out_folds(man, "chr1") == [0]
    assert cb.held_out_folds(man, "chr12") == []
