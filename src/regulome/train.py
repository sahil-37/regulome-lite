"""Training and evaluation: one process, or one process per GPU under torchrun (see dist.py).

    regulome train configs/train/dev.yaml [--set train.steps=200 ...]
    torchrun --nproc_per_node 4 -m regulome.cli train configs/train/k562.yaml --set train.strategy=ddp
    regulome evaluate runs/dev/best.pt --chroms chr22

`train.batch_size` is per process; the global batch is batch_size x number of GPUs.

Writes to `out` (rank 0 only):
    config.yaml     the resolved config
    metrics.jsonl   one line per log step and per evaluation
    state.pt        resumable state: weights, optimizer, step, samples seen, best score, RNG
    best.pt         model-only checkpoint with the best mean validation Pearson
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from regulome.dist import Dist, full_state, load_full_state, unwrap, wrap
from regulome.homology import load_exclude
from regulome.mappability import load_lowmap
from regulome.model import (
    PeakHeight,
    PearsonAccumulator,
    SeqModel,
    n_params,
    poisson_loss,
    poisson_multinomial_loss,
)
from regulome.windows import WindowDataset, load_meta, track_scale


def set_dotted(cfg: dict, key: str, value: str) -> None:
    d = cfg
    *path, last = key.split(".")
    for k in path:
        d = d.setdefault(k, {})
    d[last] = yaml.safe_load(value)


def load_config(path: str | Path, overrides: list[str] = ()) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        k, v = o.split("=", 1)
        set_dotted(cfg, k, v)
    return cfg


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, precision: str):
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" else "fp32"
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def build_model(cfg: dict, n_tracks: int, bin_size: int, aux_tracks: int = 0) -> SeqModel:
    """`bin_size` is the data's stored bin (32 bp); with data.target_pool=p the model outputs p x wider bins."""
    m, dc = cfg["model"], cfg["data"]
    pool = dc.get("target_pool", 1)
    return SeqModel(n_tracks, dc["seq_len"], bin_size * pool, dc["crop_bins"] // pool,
                    channels=tuple(m["channels"]), stem_kernel=m.get("stem_kernel", 15),
                    conv_kernel=m.get("conv_kernel", 5), n_layers=m["n_layers"], n_heads=m["n_heads"],
                    dropout=m.get("dropout", 0.1), attn_pool=m.get("attn_pool", 1), aux_tracks=aux_tracks,
                    aux_dropout=m.get("aux_dropout", 0.0))


def make_datasets(cfg: dict, root=None, valid=None, scale=None, exclude=None, with_train=True):
    """Training and validation windows as the config describes them (tracks, aux inputs, pooling,
    mappability mask)."""
    dc = cfg["data"]
    root = root or dc["root"]
    valid = valid or dc["valid"]
    lowmap = None
    if dc.get("mappability"):
        lowmap = load_lowmap(dc["mappability"], (dc["train"] if with_train else []) + list(valid), root,
                             dc.get("min_mappability", 0.5))
    kw = {"tracks": dc.get("tracks"), "aux": dc.get("aux"), "target_pool": dc.get("target_pool", 1),
          "no_seq": dc.get("no_seq", False), "lowmap": lowmap}
    if scale is None:
        scale = track_scale(root, dc["train"])
    aux_scale = None
    if kw["aux"]:
        t = load_meta(root)["tracks"]
        aux_scale = scale[[t.index(a) for a in kw["aux"]]]
    train_ds = WindowDataset(root, dc["train"], dc["seq_len"], dc["crop_bins"], train=True, scale=scale,
                             aux_scale=aux_scale, **kw) if with_train else None
    valid_ds = WindowDataset(root, valid, dc["seq_len"], dc["crop_bins"], train=False, scale=scale,
                             aux_scale=aux_scale, max_windows=dc.get("max_valid_windows"), exclude=exclude, **kw)
    return train_ds, valid_ds


def compute_loss(pred, y, w, t: dict) -> torch.Tensor:
    """train.loss: poisson (per bin) or poisson_multinomial (count + shape, see model.py)."""
    clip = t.get("loss_clip", 32.0)
    if t.get("loss", "poisson") == "poisson_multinomial":
        return poisson_multinomial_loss(pred, y, w, clip=clip, total_weight=t.get("total_weight", 0.2))
    return poisson_loss(pred, y, w, clip=clip)


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


class _Shard(Dataset):
    """Rank r's share of the validation windows (r, r + world, ...). Padded so every rank runs the same
    number of batches (FSDP forward passes are collective). Padding windows have an all-False mask."""

    def __init__(self, ds, rank: int, world: int):
        self.ds, self.n = ds, len(ds)
        self.idx = [rank + world * i for i in range(math.ceil(self.n / world))]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        item = self.ds[min(j, self.n - 1)]
        if j >= self.n:
            item["w"] = torch.zeros_like(item["w"])
            if "w2" in item:
                item["w2"] = torch.zeros_like(item["w2"])
        return item


@torch.no_grad()
def evaluate(model, ds, device, batch_size=16, precision="auto", loss_clip=None, d: Dist | None = None,
             loss_cfg: dict | None = None) -> dict:
    """Per-track Pearson, peak height (predicted / real over each track's top 1% bins) and mean loss over
    unmasked bins. With an `exclude` mask on the dataset (e.g. segmental duplications) also the Pearson
    without those bins (`pearson_strict`). Under torchrun each rank scores a shard and the sums are
    all-reduced, so every rank returns the same numbers."""
    d = d or Dist(device, distributed=False)
    loss_cfg = loss_cfg or {"loss": "poisson", "loss_clip": loss_clip}
    model.eval()
    acc, acc2 = PearsonAccumulator(len(ds.tracks)), PearsonAccumulator(len(ds.tracks))
    peak = PeakHeight(ds.peak_threshold())
    sums = torch.zeros(2, dtype=torch.float64)                     # loss * weight, weight
    strict = False
    for b in DataLoader(_Shard(ds, d.rank, d.world), batch_size=batch_size, shuffle=False, num_workers=0):
        seq, y, w = b["seq"].to(device), b["y"].to(device), b["w"].to(device)
        aux = b["aux"].to(device) if "aux" in b else None
        with autocast(device, precision):
            pred = model(seq, aux) if aux is not None else model(seq)
        pred = pred.float()
        m = float(w.sum()) * y.shape[-1]
        if m:
            sums += torch.tensor([compute_loss(pred, y, w, loss_cfg).item() * m, m], dtype=torch.float64)
        acc.update(pred, y, w)
        peak.update(pred, y, w)
        if "w2" in b:
            strict = True
            acc2.update(pred, y, b["w2"].to(device))
    acc.s, acc2.s, peak.s = d.all_reduce_sum(acc.s), d.all_reduce_sum(acc2.s), d.all_reduce_sum(peak.s)
    sums = d.all_reduce_sum(sums)
    r, h = acc.compute(), peak.compute()
    model.train()
    out = {"loss": float(sums[0] / sums[1].clamp(min=1)), "pearson": dict(zip(ds.tracks, r.tolist(), strict=True)),
           "pearson_mean": float(r.mean()), "peak_height": dict(zip(ds.tracks, h.tolist(), strict=True)),
           "peak_height_mean": float(h.mean()), "windows": len(ds)}
    if strict:
        r2 = acc2.compute()
        out |= {"pearson_strict": dict(zip(ds.tracks, r2.tolist(), strict=True)),
                "pearson_strict_mean": float(r2.mean()), "bins_kept_strict": float(acc2.s[0, 0] / acc.s[0, 0])}
    return out


class ResumableSampler(torch.utils.data.Sampler):
    """Endless shuffled stream of window indices that can restart at any sample, split across ranks.

    The global stream is fixed by the seed: epoch e is the permutation from Generator(seed + e).
    Each global batch of `batch * world` samples is cut into `world` slices, and rank r takes slice r.
    Starting at sample k reproduces the stream an uninterrupted run would have reached at k. A
    resumed run sees the same batches, and N GPUs x batch b see the same data as 1 GPU x batch N*b.
    """

    def __init__(self, n: int, seed: int = 0, start: int = 0, rank: int = 0, world: int = 1, batch: int = 1):
        self.n, self.seed, self.start = n, seed, start
        self.rank, self.world, self.batch = rank, world, batch

    def _global(self):
        epoch, offset = divmod(self.start, self.n)
        while True:
            perm = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + epoch))
            yield from perm[offset:].tolist()
            epoch, offset = epoch + 1, 0

    def __iter__(self):
        g = self._global()
        if self.world == 1:
            yield from g
            return
        lo, hi = self.rank * self.batch, (self.rank + 1) * self.batch
        while True:
            chunk = [next(g) for _ in range(self.batch * self.world)]
            yield from chunk[lo:hi]

    def __len__(self):
        return 2 ** 62


def _atomic_save(obj, path: Path) -> None:
    """Write to a temp file, then rename: a run killed mid-save never leaves a half-written checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _meta(cfg, ds) -> dict:
    """`scale` is per dataset track (meta.json order), `tracks` the predicted ones, `aux` the inputs."""
    return {"config": cfg, "tracks": ds.tracks, "all_tracks": ds.all_tracks, "scale": ds.scale_all.tolist(),
            "aux": ds.aux_tracks, "bin_size": ds.bin_size}


def _same_run(a: dict, b: dict) -> bool:
    """A checkpoint can be resumed if the model and the data windows are unchanged (paths may differ).
    The GPU count and strategy may change: the data stream is tracked in samples, not steps."""
    keys = ("seq_len", "crop_bins", "train", "valid")
    return a["model"] == b["model"] and all(a["data"].get(k) == b["data"].get(k) for k in keys)


def load_checkpoint(path, device="cpu") -> tuple[SeqModel, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["config"], len(ck["tracks"]), ck["bin_size"], len(ck.get("aux") or []))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


HEAD_PREFIXES = ("head.", "aux.")


def _is_head(name: str) -> bool:
    name = name.removeprefix("_orig_mod.").removeprefix("module.")
    return name.startswith(HEAD_PREFIXES)


def make_optimizer(model, t: dict, device) -> torch.optim.Optimizer:
    """AdamW with two parameter groups, `head` (output head and aux projection) and `body` (stem, conv
    tower, transformer). With `train.freeze_steps` the body's learning rate is held at 0 for that many
    steps (fine-tuning stage A: align the heads first); AdamW then leaves those weights unchanged."""
    kw = {"lr": t["lr"], "weight_decay": t.get("weight_decay", 0.01)}
    if t.get("fused_adam") and device.type == "cuda":
        kw["fused"] = True                    # one CUDA kernel for the whole update, not one per tensor
    if not t.get("freeze_steps"):                       # one group, as checkpoints before this option expect
        return torch.optim.AdamW(model.parameters(), **kw)
    head = [p for n, p in model.named_parameters() if _is_head(n)]
    body = [p for n, p in model.named_parameters() if not _is_head(n)]
    groups = [g for g in ({"params": head, "name": "head"}, {"params": body, "name": "body"}) if g["params"]]
    return torch.optim.AdamW(groups, **kw)


def warm_start(model, path, log=print) -> dict:
    """Copy every parameter whose name and shape match from a checkpoint (e.g. the K562 model) into a
    fresh model. Heads for a different track set don't match and keep their new initialization."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = model.state_dict()
    copied = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
    own.update(copied)
    model.load_state_dict(own)
    skipped = sorted(set(own) - set(copied))
    log(f"warm start from {path}: {len(copied)} tensors copied, {len(skipped)} kept fresh "
        f"({', '.join(skipped[:6])}{' ...' if len(skipped) > 6 else ''})")
    return {"copied": len(copied), "fresh": skipped}


def setup_cuda(t: dict) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = t.get("tf32", True)   # fp32 matmuls on tensor cores
        torch.backends.cudnn.allow_tf32 = t.get("tf32", True)
        torch.backends.cudnn.benchmark = True                       # fixed shapes: pick the fastest conv kernels


def train_step(fwd, model, opt, batch, device, precision, t: dict) -> tuple[torch.Tensor, torch.Tensor]:
    seq = batch["seq"].to(device, non_blocking=True)
    y, w = batch["y"].to(device, non_blocking=True), batch["w"].to(device, non_blocking=True)
    with autocast(device, precision):
        pred = fwd(seq, batch["aux"].to(device, non_blocking=True)) if "aux" in batch else fwd(seq)
    loss = compute_loss(pred.float(), y, w, t)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
    if hasattr(gnorm, "full_tensor"):                     # FSDP: a sharded DTensor
        gnorm = gnorm.full_tensor()
    opt.step()
    return loss.detach(), gnorm.detach()


def train(cfg: dict, log=print, on_checkpoint=None) -> dict:
    """Train, resuming from `out/state.pt` when it exists and matches this config.

    `on_checkpoint` runs on rank 0 after each checkpoint is written (Modal uses it to commit the
    Volume, so a preempted container restarts from the last checkpoint rather than from step 0).
    """
    d_cfg, t = cfg["data"], cfg["train"]
    seed = t.get("seed", 0)
    d = Dist(pick_device(t.get("device", "auto")))
    device = d.device
    log = log if d.main else (lambda *_: None)
    strategy = t.get("strategy", "ddp") if d.enabled else "none"
    precision = t.get("precision", "auto")
    setup_cuda(t)
    out = Path(cfg["out"])
    if d.main:
        out.mkdir(parents=True, exist_ok=True)

    exclude = load_exclude(d_cfg["exclude"], d_cfg["valid"], d_cfg["root"]) if d_cfg.get("exclude") else None
    train_ds, valid_ds = make_datasets(cfg, exclude=exclude)
    torch.manual_seed(seed)                               # identical initial weights on every rank
    model = build_model(cfg, len(train_ds.tracks), train_ds.bin_size, len(train_ds.aux_tracks)).to(device)
    if t.get("init_from"):
        warm_start(model, t["init_from"], log if d.main else (lambda *_: None))
    params = n_params(model)
    model = wrap(model, strategy, d)
    fused_ok = strategy != "fsdp"                         # fused AdamW is only used on plain tensors
    opt = make_optimizer(model, {**t, "fused_adam": t.get("fused_adam") and fused_ok}, device)
    torch.manual_seed(seed + d.rank)                      # different augmentation draws per rank
    np.random.seed(seed + d.rank)

    step, samples, best, best_ev = 0, 0, -1.0, None
    state_path = out / "state.pt"
    if t.get("resume", True) and state_path.exists():
        ck = torch.load(state_path, map_location="cpu", weights_only=False)
        if not _same_run(ck["config"], cfg):
            raise RuntimeError(f"{state_path} is from a different model or data config; "
                               "use a new `out` or set train.resume=false")
        load_full_state(model, opt, ck["model"], ck["optimizer"], d)
        step, best = ck["step"], ck["best"]
        best_ev = ck.get("best_valid")
        samples = ck.get("samples", step * t["batch_size"])
        if d.main and ck.get("world", 1) == d.world:      # exact continuation; other ranks just reseed
            torch.set_rng_state(ck["rng"]["torch"])
            np.random.set_state(ck["rng"]["numpy"])
            if "cuda" in ck["rng"] and device.type == "cuda":
                torch.cuda.set_rng_state(ck["rng"]["cuda"][0], device)
        else:
            torch.manual_seed(seed + d.rank + 1000 * step)
        log(f"resumed from {state_path} at step {step} (best mean r so far {best:.3f})")
    if d.main:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    bs = t["batch_size"]
    log(f"device {device} x {d.world} ({strategy}), global batch {bs * d.world}, {len(train_ds):,} train / "
        f"{len(valid_ds):,} valid windows, {params / 1e6:.2f} M params, {unwrap(model).out_bins} output bins")

    fwd = torch.compile(model) if t.get("compile") else model
    workers = t.get("workers", 0)
    loader = DataLoader(train_ds, batch_size=bs, drop_last=True,
                        sampler=ResumableSampler(len(train_ds), seed, start=samples, rank=d.rank,
                                                 world=d.world, batch=bs),
                        generator=torch.Generator().manual_seed(seed + d.rank),  # keep global RNG for augmentation
                        num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    run = None
    if cfg.get("wandb") and d.main:
        import wandb
        run = wandb.init(project=cfg["wandb"], config=cfg, dir=str(out), resume="allow",
                         id=t.get("wandb_id") or out.name)

    usd_per_s = t.get("usd_per_hour", 0) / 3600
    metrics_fh = open(out / "metrics.jsonl", "a") if d.main else None  # noqa: SIM115 - open for the whole run

    def emit(rec):
        if metrics_fh:
            metrics_fh.write(json.dumps(rec) + "\n")
            metrics_fh.flush()
        if run:
            run.log({k: v for k, v in rec.items() if isinstance(v, int | float)}, step=rec["step"])

    def checkpoint(metrics=None, is_best=False):
        msd, osd = full_state(model, opt, d)              # collective: all ranks take part
        if d.main:
            rng = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
            if device.type == "cuda":
                rng["cuda"] = [torch.cuda.get_rng_state(device)]
            meta = _meta(cfg, train_ds)
            _atomic_save({"model": msd, "optimizer": osd, **meta, "step": step, "samples": samples, "best": best,
                          "best_valid": best_ev, "world": d.world, "valid": metrics, "rng": rng}, state_path)
            if is_best:
                _atomic_save({"model": msd, **meta, "step": step, "valid": metrics}, out / "best.pt")
            if on_checkpoint:
                on_checkpoint()
        d.barrier()

    t0 = time.time()
    t_log, wait, n_log, start_step = time.time(), 0.0, 0, step
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    while step < t["steps"]:
        tw = time.time()
        b = next(it)
        wait += time.time() - tw                          # time the GPU sat idle waiting for data
        lr = lr_at(step, t["lr"], t.get("warmup", 0), t["steps"])
        for g in opt.param_groups:
            g["lr"] = 0.0 if g.get("name") == "body" and step < t.get("freeze_steps", 0) else lr
        loss, gnorm = train_step(fwd, model, opt, b, device, precision, t)
        step += 1
        samples += bs * d.world
        n_log += bs * d.world

        if step % t.get("log_every", 50) == 0:
            loss_v = loss.item()                          # the only host-device sync in the loop
            dt = time.time() - t_log
            rec = {"step": step, "loss": loss_v, "grad_norm": float(gnorm), "lr": opt.param_groups[0]["lr"],
                   "samples_per_s": n_log / dt, "data_wait_frac": wait / dt, "elapsed_s": time.time() - t0,
                   "gpus": d.world}
            if device.type == "cuda":
                rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
            if usd_per_s:
                rec["usd"] = (time.time() - t0) * usd_per_s
            emit(rec)
            log(f"step {step:>6} loss {loss_v:.4f} lr {rec['lr']:.2e} {rec['samples_per_s']:.1f} samples/s "
                f"data-wait {rec['data_wait_frac']:.0%}")
            t_log, wait, n_log = time.time(), 0.0, 0
        is_eval = step % t["eval_every"] == 0 or step == t["steps"]
        if is_eval or step % t.get("ckpt_every", 1000) == 0:
            d.sync_buffers(model)                         # one consistent model for evaluation and checkpoint
        if is_eval:
            ev = evaluate(unwrap(model), valid_ds, device, bs, precision, d=d, loss_cfg=t)
            emit({"step": step, "valid_loss": ev["loss"], "valid_pearson_mean": ev["pearson_mean"],
                  "valid_peak_height_mean": ev["peak_height_mean"],
                  **({"valid_pearson_strict_mean": ev["pearson_strict_mean"]} if "pearson_strict_mean" in ev else {}),
                  **{f"valid_r/{k}": v for k, v in ev["pearson"].items()},
                  **{f"valid_peak/{k}": v for k, v in ev["peak_height"].items()}})
            log(f"  valid loss {ev['loss']:.4f} mean r {ev['pearson_mean']:.3f} peak height "
                f"{ev['peak_height_mean']:.2f}  " + " ".join(f"{k} {v:.2f}" for k, v in ev["pearson"].items()))
            is_best = ev["pearson_mean"] > best
            best = max(best, ev["pearson_mean"])
            if is_best:
                best_ev = {**ev, "step": step}
            checkpoint(ev, is_best)
            t_log, wait, n_log = time.time(), 0.0, 0     # don't count evaluation time as training throughput
        elif step % t.get("ckpt_every", 1000) == 0:
            checkpoint()
    if metrics_fh:
        metrics_fh.close()
    if run:
        run.finish()
    d.close()
    secs = time.time() - t0
    res = {"best_valid_pearson_mean": best, "best_valid": best_ev, "steps": step, "steps_this_session": step - start_step,
           "seconds": secs, "usd": secs * usd_per_s, "gpus": d.world, "strategy": strategy}
    if d.main:
        (out / "result.json").write_text(json.dumps(res, indent=1))    # read back by launchers (torchrun, Modal)
    return res


def evaluate_checkpoint(path, root=None, chroms=None, max_windows=None, device="auto", exclude=None,
                        mappability=None) -> dict:
    """Score a best.pt on `chroms` (default: its validation chromosomes). `exclude` is a homology mask
    directory (see homology.py) for the additional `pearson_strict` numbers. `mappability` overrides the
    checkpoint's mask setting (a directory, or False for none), to score old and new models alike."""
    dev = pick_device(device)
    model, ck = load_checkpoint(path, dev)
    cfg = copy.deepcopy(ck["config"])
    d = cfg["data"]
    if max_windows is not None:
        d["max_valid_windows"] = max_windows
    if mappability is not None:
        d["mappability"] = mappability or None
    chroms = chroms or d["valid"]
    ex = load_exclude(exclude, chroms, root or d["root"]) if exclude else None
    _, ds = make_datasets(cfg, root=root, valid=chroms, scale=np.array(ck["scale"]), exclude=ex, with_train=False)
    t = cfg["train"]
    return evaluate(model, ds, dev, t["batch_size"], t.get("precision", "auto"), loss_cfg=t)
