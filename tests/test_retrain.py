"""Retraining loop: pre-flight checks, fine-tuning overrides and the promotion rule (no network)."""
import json

import numpy as np
import pytest

from regulome.dataset import build
from regulome.retrain import finetune_overrides, preflight, promotion
from regulome.train import train

SEQ_LEN, CROP = 1024, 4


@pytest.fixture
def ds_root(world):
    out = world["tmp"] / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], out, 32, {}, raw_dir=world["raw"],
          workers=1, log=lambda *_: None)
    return out


def _cfg(root, train=("chrA",), valid=("chrB",), **extra):
    return {"data": {"root": str(root), "train": list(train), "valid": list(valid), "seq_len": SEQ_LEN,
                     "crop_bins": CROP, "exclude": "homology"}, "train": dict(extra)}


def _status(res):
    return {c["check"]: c["ok"] for c in res["checks"]}


def test_preflight_catches_each_problem(ds_root, world, tmp_path):
    man = tmp_path / "m.tsv"
    world["manifest"].to_csv(man, sep="\t", index=False)
    res = preflight(_cfg(ds_root), manifest=man, test=[])
    s = _status(res)
    assert s["data identity"] and s["held-out chromosomes"]
    assert not s["paralog mask"] and not s["replicate ceiling"] and not res["ok"]
    assert len(res["manifest_sha256"]) == 64

    (ds_root / "homology").mkdir()
    np.save(ds_root / "homology" / "chrB.npy", np.zeros(50, bool))
    reps = ds_root / "replicates"
    reps.mkdir()
    (reps / "index.json").write_text(json.dumps({"t1": ["R1", "R2"]}))
    for a in ("R1", "R2"):
        np.save(reps / f"t1.{a}.chrB.npy", np.ones(50, np.float16))
    assert preflight(_cfg(ds_root), manifest=man, test=[])["ok"]

    assert not _status(preflight(_cfg(ds_root, train=("chrA", "chrB")), test=[]))["held-out chromosomes"]
    bad = world["manifest"].copy()
    bad.loc[bad.accession == "SIG2", "accession"] = "OTHER"
    bad.to_csv(man, sep="\t", index=False)
    assert not _status(preflight(_cfg(ds_root), manifest=man, test=[]))["data identity"]


def test_preflight_rejects_a_warm_start_that_saw_the_validation_chromosome(ds_root, tmp_path):
    base = {"wandb": None, "out": str(tmp_path / "src"),
            "data": {"root": str(ds_root), "train": ["chrA", "chrB"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                     "crop_bins": CROP},
            "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2},
            "train": {"batch_size": 4, "lr": 1e-3, "steps": 1, "eval_every": 1, "log_every": 1, "workers": 0, "device": "cpu"}}
    train(base, log=lambda *_: None)
    res = preflight(_cfg(ds_root, init_from=str(tmp_path / "src" / "best.pt")), test=[])
    assert not _status(res)["warm start held out"] and not res["ok"]


def test_finetune_overrides():
    runs = finetune_overrides("x/best.pt", seeds=(0, 1), freeze_steps=100, steps=500, aux_dropout=0.2)
    assert set(runs) == {"seed0", "seed1"}
    assert "train.freeze_steps=100" in runs["seed1"] and "model.aux_dropout=0.2" in runs["seed1"]
    assert runs["seed0"][-1] == "train.seed=0"
    with pytest.raises(ValueError):
        finetune_overrides("x", freeze_steps=500, steps=500)


def _result(share, ratios=(1.0, 1.0, 1.0)):
    edges = [(0, .5), (.5, .99), (.999, 1)]
    cal = [{"quantiles": list(q), "measured": r, "predicted": 1.0} for q, r in zip(edges, ratios, strict=True)]
    return {"summary": {"ceiling_fraction_32bp": share, "r_32bp": share * 0.8},
            "tracks": {"t1": {"32bp": {}, "calibration_by_prediction": cal},
                       "t2": {"32bp": {"ceiling_invalid": True}, "calibration_by_prediction": cal}}}


def _paired(lo, hi):
    return {"b_minus_a": {"ceiling_fraction_32bp": {"value": (lo + hi) / 2, "ci": [lo, hi]}}}


def test_promotion_rule():
    inc = _result(0.70)
    good = promotion({"seed0": _result(0.75), "seed1": _result(0.74)}, inc,
                     {"seed0": _paired(0.01, 0.08), "seed1": _paired(0.005, 0.07)})
    assert good["promote"] and good["per_seed"]["seed0"]["ceiling_invalid"] == ["t2"]
    mixed = promotion({"seed0": _result(0.75), "seed1": _result(0.71)}, inc,
                      {"seed0": _paired(0.01, 0.08), "seed1": _paired(-0.02, 0.04)})
    assert not mixed["promote"] and "seed1" in mixed["reasons"][0]
    # the top 0.1% group (1.6 here) is exempt, the background group (1.4) is not
    assert promotion({"seed0": _result(0.75, (1.0, 1.0, 1.6))})["promote"]
    cal = promotion({"seed0": _result(0.75, (1.4, 1.0, 1.0))})
    assert not cal["promote"] and cal["per_seed"]["seed0"]["calibration_failures"][0]["quantiles"] == [0, .5]
    assert not promotion({"seed0": _result(0.75)}, inc)["promote"]          # incumbent but no paired CI
