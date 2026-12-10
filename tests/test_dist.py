"""Multi-process training through the real launch path: torchrun -> regulome.cli train (CPU, gloo backend)."""
import json
import os
import socket
import subprocess
import sys

import pytest
import torch
import yaml

from regulome.dataset import build
from regulome.train import ResumableSampler, evaluate_checkpoint, load_checkpoint, train

SEQ_LEN, CROP = 1024, 4


@pytest.fixture
def ds_root(world):
    out = world["tmp"] / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], out, 32, {}, raw_dir=world["raw"],
          workers=1, log=lambda *_: None)
    return out


def _cfg(root, out, **train):
    return {"out": str(out), "wandb": None,
            "data": {"root": str(root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN, "crop_bins": CROP},
            "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0},
            "train": {"batch_size": 2, "lr": 3e-3, "steps": 8, "warmup": 2, "eval_every": 4, "log_every": 2,
                      "ckpt_every": 4, "workers": 0, "device": "cpu", **train}}


def _torchrun(cfg, tmp_path, nproc=2):
    path = tmp_path / f"cfg_{cfg['train'].get('strategy', 'x')}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with socket.socket() as s:                    # a free port for the rendezvous
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | ({"GLOO_SOCKET_IFNAME": "lo0"} if sys.platform == "darwin" else {})
    # explicit IPv4 rendezvous: --standalone resolves localhost to IPv6, which hangs on macOS
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--master_addr=127.0.0.1",
                        f"--master_port={port}", f"--nproc_per_node={nproc}", "-m", "regulome.cli", "train", str(path)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


def test_sampler_ranks_partition_the_global_batch():
    world, batch = 3, 2
    single = ResumableSampler(10, seed=4)
    stream = [i for i, _ in zip(single, range(24), strict=False)]
    per_rank = [[i for i, _ in zip(ResumableSampler(10, 4, rank=r, world=world, batch=batch), range(8),
                                   strict=False)] for r in range(world)]
    for step in range(4):                         # global batch `step` = rank 0's slice, rank 1's, rank 2's
        got = sum((per_rank[r][step * batch:(step + 1) * batch] for r in range(world)), [])
        assert got == stream[step * world * batch:(step + 1) * world * batch]
    late = ResumableSampler(10, 4, start=12, rank=1, world=world, batch=batch)
    assert [i for i, _ in zip(late, range(2), strict=False)] == stream[14:16]


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_two_process_training(ds_root, tmp_path, strategy):
    out = tmp_path / strategy
    r = _torchrun(_cfg(ds_root, out, strategy=strategy), tmp_path)
    assert f"x 2 ({strategy}), global batch 4" in r.stdout
    st = torch.load(out / "state.pt", weights_only=False)
    assert (st["step"], st["samples"], st["world"]) == (8, 32, 2)
    logs = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert {x["gpus"] for x in logs if "gpus" in x} == {2}
    # the unsharded best.pt loads into a plain model and reproduces the score training reported
    model, ck = load_checkpoint(out / "best.pt")
    assert set(ck["model"]) == set(model.state_dict())          # plain names: no "module." or FSDP prefixes
    ev = evaluate_checkpoint(out / "best.pt", device="cpu")
    assert ev["pearson_mean"] == pytest.approx(ck["valid"]["pearson_mean"], abs=1e-4)


def test_resume_two_process_checkpoint_on_one_process(ds_root, tmp_path):
    out = tmp_path / "elastic"
    _torchrun(_cfg(ds_root, out, strategy="ddp"), tmp_path)
    res = train(_cfg(ds_root, out, steps=12), log=lambda *_: None)      # 2 GPUs -> 1 GPU
    assert res["steps"] == 12 and res["steps_this_session"] == 4
    assert torch.load(out / "state.pt", weights_only=False)["samples"] == 32 + 4 * 2
