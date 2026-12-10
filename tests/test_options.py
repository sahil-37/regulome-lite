"""Model and data options for the ablations and the cross-cell model: Poisson-multinomial loss, pooled
attention, aux input tracks, track selection, 128 bp targets, and the homology mask (no network)."""
import numpy as np
import pandas as pd
import pytest
import torch

from regulome.dataset import build
from regulome.homology import exclude_mask, load_exclude
from regulome.model import PeakHeight, SeqModel, poisson_multinomial_loss
from regulome.train import evaluate_checkpoint, train
from regulome.windows import WindowDataset

SEQ_LEN, CROP = 1024, 4


@pytest.fixture
def ds_root(world):
    out = world["tmp"] / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], out, 32, {}, raw_dir=world["raw"],
          workers=1, log=lambda *_: None)
    return out


def test_poisson_multinomial_is_minimal_at_the_truth():
    torch.manual_seed(0)
    y = torch.rand(2, 16, 3) * 50
    w = torch.ones(2, 16, dtype=torch.bool)
    p = y.clone().requires_grad_(True)
    loss = poisson_multinomial_loss(p, y, w)
    loss.backward()
    assert p.grad.abs().max() < 1e-4                                     # stationary at pred == y
    assert loss < poisson_multinomial_loss(2 * y, y, w)                  # wrong height
    assert loss < poisson_multinomial_loss(y.flip(1), y, w)              # wrong shape


def test_poisson_multinomial_handles_empty_and_masked_windows():
    y, p = torch.zeros(2, 8, 2), torch.rand(2, 8, 2)
    assert torch.isfinite(poisson_multinomial_loss(p, y, torch.ones(2, 8, dtype=torch.bool)))
    assert poisson_multinomial_loss(p, y + 5, torch.zeros(2, 8, dtype=torch.bool)).item() == 0.0


def test_peak_height_is_one_for_a_perfect_prediction():
    y = torch.tensor([[[1.0], [10.0], [100.0]]])
    w = torch.ones(1, 3, dtype=torch.bool)
    ph = PeakHeight([5.0])
    ph.update(y, y, w)
    assert ph.compute().item() == pytest.approx(1.0)
    ph = PeakHeight([5.0])
    ph.update(y / 10, y, w)
    assert ph.compute().item() == pytest.approx(0.1)


def test_pooled_attention_keeps_output_shape():
    kw = dict(n_tracks=3, seq_len=SEQ_LEN, bin_size=32, crop_bins=CROP, channels=(8, 8, 8, 8, 8), n_layers=1,
              n_heads=2)
    seq = torch.randint(0, 5, (2, SEQ_LEN), dtype=torch.uint8)
    assert SeqModel(**kw, attn_pool=4).eval()(seq).shape == SeqModel(**kw).eval()(seq).shape == (2, 24, 3)
    with pytest.raises(ValueError):
        SeqModel(**kw, attn_pool=5)


def test_aux_input_changes_the_prediction():
    m = SeqModel(2, SEQ_LEN, 32, CROP, channels=(8, 8, 8, 8, 8), n_layers=1, n_heads=2, aux_tracks=1).eval()
    seq = torch.randint(0, 4, (1, SEQ_LEN), dtype=torch.uint8)
    a0, a1 = torch.zeros(1, 32, 1), torch.zeros(1, 32, 1)
    a1[0, 10:20] = 50
    assert not torch.allclose(m(seq, a0), m(seq, a1))
    with pytest.raises(ValueError):
        m(seq)


def test_track_selection_aux_and_pooling(ds_root):
    full = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2))
    sel = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.array([1.0, 2.0]),
                        tracks=["t2"], aux=["t1"], aux_scale=np.array([1.0]))
    pooled = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), target_pool=4)
    a, b, c = full[0], sel[0], pooled[0]
    assert torch.allclose(b["y"][:, 0], a["y"][:, 1] / 2)               # t2, divided by its own scale
    assert b["aux"].shape == (SEQ_LEN // 32, 1)                          # aux covers the whole window
    assert c["y"].shape == (24 // 4, 2) and pooled.out_bin_size == 128
    assert torch.allclose(c["y"], a["y"].reshape(6, 4, 2).mean(1))
    with pytest.raises(ValueError):
        WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), tracks=["nope"])


def test_homology_mask_marks_bins_copied_from_training_chroms(ds_root):
    sd = pd.DataFrame({"chrom": ["chrB", "chrB", "chrA"], "start": [100, 900, 0], "end": [300, 1000, 50],
                       "other_chrom": ["chrA", "chrZ", "chrB"], "frac_match": [0.95, 0.99, 0.97]})
    m = exclude_mask(sd, "chrB", 50, 32, train_chroms=["chrA"])
    assert m[3:10].all() and m.sum() == 7                                # 100..300 bp -> bins 3..9; chrZ ignored
    (ds_root / "homology").mkdir()
    np.save(ds_root / "homology" / "chrA.npy", np.r_[np.ones(60, bool), np.zeros(40, bool)])
    ex = load_exclude("homology", ["chrA"], root=ds_root)
    ds = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), exclude=ex)
    it = ds[0]
    assert (it["w2"] <= it["w"]).all() and it["w2"].sum() < it["w"].sum()


def test_training_with_every_option_and_reloading(ds_root, tmp_path):
    (ds_root / "homology").mkdir()
    np.save(ds_root / "homology" / "chrA.npy", np.r_[np.ones(30, bool), np.zeros(70, bool)])
    cfg = {"out": str(tmp_path / "run"), "wandb": None,
           "data": {"root": str(ds_root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                    "crop_bins": CROP, "tracks": ["t2"], "aux": ["t1"], "exclude": "homology"},
           "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0, "attn_pool": 4},
           "train": {"batch_size": 4, "lr": 3e-3, "steps": 12, "eval_every": 12, "log_every": 6, "workers": 0,
                     "device": "cpu", "loss": "poisson_multinomial", "loss_clip": 0}}
    res = train(cfg, log=lambda *_: None)
    best = res["best_valid"]
    assert set(best["pearson"]) == {"t2"} and "pearson_strict_mean" in best and "peak_height_mean" in best
    ev = evaluate_checkpoint(tmp_path / "run" / "best.pt", device="cpu", exclude="homology")
    assert ev["pearson_mean"] == pytest.approx(best["pearson_mean"], abs=1e-4)
    assert ev["pearson_strict_mean"] == pytest.approx(best["pearson_strict_mean"], abs=1e-4)


def test_transfer_evaluation_and_copy_baseline(ds_root, tmp_path):
    from regulome.xcell import evaluate_transfer
    cfg = {"out": str(tmp_path / "x"), "wandb": None,
           "data": {"root": str(ds_root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                    "crop_bins": CROP, "tracks": ["t2"], "aux": ["t1"]},
           "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0},
           "train": {"batch_size": 4, "lr": 3e-3, "steps": 6, "eval_every": 6, "log_every": 6, "workers": 0,
                     "device": "cpu"}}
    train(cfg, log=lambda *_: None)
    out = evaluate_transfer(tmp_path / "x" / "best.pt", ds_root, ["chrA"], ["t2", "missing"], device="cpu",
                            k562_root=ds_root)
    assert out["tracks"] == ["t2"] and np.isfinite(out["model"]["pearson_mean"])
    assert out["copy_k562"]["pearson"]["t2"] == pytest.approx(1.0)     # same dataset: copying is perfect


def test_no_seq_hides_the_dna(ds_root):
    ds = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), no_seq=True)
    assert (ds[0]["seq"] == 4).all()


def test_lowmap_bins_leave_the_loss_and_the_metrics(ds_root):
    from regulome.mappability import load_lowmap
    from regulome.train import make_datasets
    (ds_root / "mappability").mkdir()
    m = np.ones(100, np.float16)
    m[40:44] = 0.2                                                       # a short unmappable stretch
    m[60:80] = 0.0                                                       # and a long one
    np.save(ds_root / "mappability" / "chrA.npy", m)
    low = load_lowmap("mappability", ["chrA"], root=ds_root)
    assert low["chrA"].sum() == 24
    plain = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), stride_bins=1)
    masked = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), stride_bins=1,
                           lowmap=low)
    i = plain.windows.index(("chrA", 40 - CROP - 2))                     # predicts bins 38..61
    j = masked.windows.index(("chrA", 40 - CROP - 2))                    # 4 + 2 of 24 masked: still kept
    assert plain[i]["w"].sum() - masked[j]["w"].sum() == 6
    assert ("chrA", 60 - CROP) in plain.windows and ("chrA", 60 - CROP) not in masked.windows
    cfg = {"data": {"root": str(ds_root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                    "crop_bins": CROP, "mappability": "mappability"}}
    tr, va = make_datasets(cfg, scale=np.ones(2))
    assert set(tr.lowmap) == set(va.lowmap) == {"chrA"}


def test_encode_qc_collects_audits_and_metrics():
    from regulome.encode_qc import experiment_qc, summary

    class Fake:
        def get(self, path, **params):
            if path.startswith("/experiments/"):
                return {"audit": {"ERROR": [{"category": "extremely low read depth"}],
                                  "WARNING": [{"category": "low read length"}, {"category": "low read length"}]}}
            return {"@graph": [
                {"output_type": "alignments", "quality_metrics": [{"NRF": 0.9, "usable_fragments": 4e6},
                                                                  {"NRF": 0.7, "usable_fragments": 9e6}]},
                {"output_type": "peaks", "quality_metrics": ["/quality-metrics/x/", {"frip": 0.3}]}]}

    q = experiment_qc(Fake(), "ENCSR000XXX")
    assert q["audit"] == {"ERROR": ["extremely low read depth"], "NOT_COMPLIANT": [], "WARNING": ["low read length"]}
    s = summary(q)
    assert s["NRF_min"] == 0.7 and s["usable_reads_min"] == 4e6 and s["frip"] == 0.3 and s["spot"] is None


def test_warm_start_freeze_and_aux_dropout(ds_root, tmp_path):
    """Stage A of fine-tuning: copy a trained model's matching weights, train only the heads for
    `freeze_steps`, with the ATAC input dropped for some windows."""
    base = {"wandb": None,
            "data": {"root": str(ds_root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                     "crop_bins": CROP, "tracks": ["t2"], "aux": ["t1"]},
            "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0},
            "train": {"batch_size": 4, "lr": 3e-3, "steps": 4, "eval_every": 4, "log_every": 4, "workers": 0,
                      "device": "cpu"}}
    train({**base, "out": str(tmp_path / "src")}, log=lambda *_: None)
    src = torch.load(tmp_path / "src" / "best.pt", weights_only=False)["model"]
    cfg = {**base, "out": str(tmp_path / "ft"),
           "model": {**base["model"], "aux_dropout": 0.5},
           "train": {**base["train"], "init_from": str(tmp_path / "src" / "best.pt"), "freeze_steps": 4}}
    train(cfg, log=lambda *_: None)
    ft = torch.load(tmp_path / "ft" / "state.pt", weights_only=False)["model"]
    body = [k for k in src if not k.startswith(("head.", "aux."))]
    assert all(torch.equal(src[k], ft[k]) for k in body if "running" not in k and "num_batches" not in k)
    assert any(not torch.equal(src[k], ft[k]) for k in src if k.startswith("head."))   # heads did train
    m = SeqModel(1, SEQ_LEN, 32, CROP, channels=(8, 8, 8, 8, 8), n_layers=1, n_heads=2, aux_tracks=1, dropout=0.0,
                 aux_dropout=1.0)
    seq = torch.randint(0, 4, (2, SEQ_LEN), dtype=torch.uint8)
    a = torch.rand(2, 32, 1) * 50
    m.train()
    assert torch.allclose(m(seq, a), m(seq, torch.zeros_like(a)), atol=1e-5)     # p=1: aux fully hidden
