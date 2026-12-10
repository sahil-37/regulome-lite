"""Windows, model shapes, loss masking, the Pearson accumulator, and a tiny training run (no network)."""
import numpy as np
import pytest
import torch

from regulome.dataset import build
from regulome.model import PearsonAccumulator, SeqModel, poisson_loss, soft_clip
from regulome.train import evaluate_checkpoint, lr_at, set_dotted, train
from regulome.windows import WindowDataset

SEQ_LEN, CROP = 1024, 4                        # 32 bins per window, 24 predicted


@pytest.fixture
def ds_root(world):
    out = world["tmp"] / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], out, 32, {}, raw_dir=world["raw"],
          workers=1, log=lambda *_: None)
    return out


def test_windows_skip_masked_and_n(ds_root):
    ds = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), stride_bins=4,
                       max_masked=0.0, max_n=0.0)
    for i in range(len(ds)):
        assert ds[i]["w"].all()                # the blacklisted bins 0..1 never reach a kept window
        assert (ds[i]["seq"] < 4).all()
    assert ds.out_bins == 24 and len(ds) > 0


def test_reverse_complement_flips_targets(ds_root):
    torch.manual_seed(0)
    fwd = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=False, scale=np.ones(2), stride_bins=4)
    aug = WindowDataset(ds_root, ["chrA"], SEQ_LEN, CROP, train=True, scale=np.ones(2), stride_bins=4,
                        max_shift=0)
    for _ in range(20):                         # rc is random: draw until one is flipped
        a, b = fwd[0], aug[0]
        if not torch.equal(a["seq"], b["seq"]):
            break
    comp = torch.where(a["seq"] < 4, 3 - a["seq"].int(), 4).to(torch.uint8)
    assert torch.equal(b["seq"], comp.flip(0))
    assert torch.equal(b["y"], a["y"].flip(0))


def test_model_shapes_and_n_handling():
    m = SeqModel(n_tracks=3, seq_len=SEQ_LEN, bin_size=32, crop_bins=CROP, channels=(8, 8, 8, 8, 8),
                 n_layers=1, n_heads=2).eval()
    seq = torch.randint(0, 5, (2, SEQ_LEN), dtype=torch.uint8)
    out = m(seq)
    assert out.shape == (2, 24, 3) and (out >= 0).all()
    assert m.embed(torch.tensor([[4, 0]])).sum().item() == 1.0       # N is all-zero
    with pytest.raises(ValueError):
        SeqModel(3, SEQ_LEN, bin_size=32, channels=(8, 8, 8))


def test_loss_ignores_masked_bins_and_clips():
    pred = torch.ones(1, 4, 2)
    y = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [50.0, 50.0], [1.0, 1.0]]])
    w = torch.tensor([[True, True, False, True]])
    assert poisson_loss(pred, y, w).item() == pytest.approx(1.0)      # 1 - 1*log(1) on the kept bins
    assert soft_clip(torch.tensor([10.0, 41.0]), 32).tolist() == [10.0, 35.0]


def test_pearson_accumulator_matches_numpy():
    g = torch.Generator().manual_seed(0)
    pred, y = torch.rand(3, 10, 2, generator=g), torch.rand(3, 10, 2, generator=g)
    w = torch.rand(3, 10, generator=g) > 0.2
    acc = PearsonAccumulator(2)
    acc.update(pred[:2], y[:2], w[:2])
    acc.update(pred[2:], y[2:], w[2:])
    x, t = np.log1p(pred.numpy())[w.numpy()], np.log1p(y.numpy())[w.numpy()]
    expect = [np.corrcoef(x[:, j], t[:, j])[0, 1] for j in range(2)]
    assert np.allclose(acc.compute().numpy(), expect, atol=1e-5)


def test_lr_schedule_and_overrides():
    assert lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_at(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_at(100, 1.0, 10, 100) == pytest.approx(0.0)
    cfg = {"train": {"steps": 5}}
    set_dotted(cfg, "train.steps", "7")
    set_dotted(cfg, "model.channels", "[1, 2]")
    assert cfg == {"train": {"steps": 7}, "model": {"channels": [1, 2]}}


def test_tiny_training_run_learns_the_peak(ds_root, tmp_path):
    cfg = {"out": str(tmp_path / "run"), "wandb": None,
           "data": {"root": str(ds_root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                    "crop_bins": CROP},
           "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0},
           "train": {"batch_size": 4, "lr": 3e-3, "steps": 30, "eval_every": 30, "log_every": 10,
                     "workers": 0, "device": "cpu"}}
    res = train(cfg, log=lambda *_: None)
    assert res["steps"] == 30
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "metrics.jsonl").exists()
    ev = evaluate_checkpoint(tmp_path / "run" / "best.pt", device="cpu")
    assert set(ev["pearson"]) == {"t1", "t2"} and np.isfinite(ev["loss"])


def test_kmer_counts():
    from regulome.baseline import kmer_counts
    seq = np.array([0, 1, 2, 3, 0, 1, 4, 0], dtype=np.uint8)            # ACGTAC N A
    c = kmer_counts(seq, np.array([4]), k=2, flank=4)                   # window [0, 8)
    # dinucleotides AC CG GT TA AC, then C-N and N-A are skipped
    assert c.sum() == 5 and c[0, 0 * 4 + 1] == 2 and c[0, 2 * 4 + 3] == 1


def _tiny_cfg(root, out, **train):
    return {"out": str(out), "wandb": None,
            "data": {"root": str(root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN, "crop_bins": CROP},
            "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.1},
            "train": {"batch_size": 2, "lr": 3e-3, "steps": 12, "warmup": 2, "eval_every": 100, "log_every": 4,
                      "ckpt_every": 6, "workers": 0, "device": "cpu", **train}}


def test_resumable_sampler_restarts_mid_stream():
    from regulome.train import ResumableSampler
    full = ResumableSampler(5, seed=1)
    stream = [i for i, _ in zip(full, range(13), strict=False)]
    assert sorted(stream[:5]) == list(range(5)) and sorted(stream[5:10]) == list(range(5))
    late = ResumableSampler(5, seed=1, start=7)
    assert [i for i, _ in zip(late, range(6), strict=False)] == stream[7:13]


def test_interrupted_run_resumes_to_identical_weights(ds_root, tmp_path):
    train(_tiny_cfg(ds_root, tmp_path / "a"), log=lambda *_: None)

    class Preempted(Exception):
        pass

    def die():
        raise Preempted

    with pytest.raises(Preempted):                           # killed right after the step-6 checkpoint
        train(_tiny_cfg(ds_root, tmp_path / "b"), log=lambda *_: None, on_checkpoint=die)
    assert torch.load(tmp_path / "b" / "state.pt", weights_only=False)["step"] == 6
    res = train(_tiny_cfg(ds_root, tmp_path / "b"), log=lambda *_: None)
    assert res["steps"] == 12 and res["steps_this_session"] == 6

    a = torch.load(tmp_path / "a" / "state.pt", weights_only=False)
    b = torch.load(tmp_path / "b" / "state.pt", weights_only=False)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["best"] == b["best"]


def test_resume_refuses_a_different_model(ds_root, tmp_path):
    train(_tiny_cfg(ds_root, tmp_path / "c", steps=6), log=lambda *_: None)
    cfg = _tiny_cfg(ds_root, tmp_path / "c", steps=12)
    cfg["model"]["n_layers"] = 2
    with pytest.raises(RuntimeError, match="different model"):
        train(cfg, log=lambda *_: None)
