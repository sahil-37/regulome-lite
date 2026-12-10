"""Measure where GPU time and money go before spending more of either.

benchmark(): times real training steps for several settings (precision, batch size,
torch.compile, fused optimizer) on the same data. For each it reports samples/s, the share of
time the GPU waited on the data loader, peak memory, and dollars per 1,000 training windows.

profile(): runs torch.profiler over a few steps. It reports which CUDA kernels take the time and
writes a Chrome/Perfetto trace (open it at https://ui.perfetto.dev).
"""
from __future__ import annotations

import copy
import gc
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from regulome.train import (
    ResumableSampler,
    build_model,
    make_optimizer,
    pick_device,
    set_dotted,
    setup_cuda,
    train_step,
)
from regulome.windows import WindowDataset, track_scale


def _apply(cfg: dict, overrides: dict) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in overrides.items():
        if k != "name":
            set_dotted(c, k, str(v) if not isinstance(v, str) else v)
    return c


def _loader(ds, t, device):
    return DataLoader(ds, batch_size=t["batch_size"], drop_last=True, sampler=ResumableSampler(len(ds), 0),
                      num_workers=t.get("workers", 0), pin_memory=device.type == "cuda",
                      persistent_workers=False)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _dataset(cfg):
    d = cfg["data"]
    scale = track_scale(d["root"], d["train"])
    return WindowDataset(d["root"], d["train"], d["seq_len"], d["crop_bins"], train=True, scale=scale)


def benchmark(cfg: dict, variants: list[dict], steps: int = 40, warmup: int = 10, usd_per_hour: float = 0.0,
              log=print) -> list[dict]:
    device = pick_device(cfg["train"].get("device", "auto"))
    ds = _dataset(cfg)
    results = []
    for v in variants:
        c = _apply(cfg, v)
        t = c["train"]
        setup_cuda(t)
        rec = {"name": v.get("name", str(v)), **{k: val for k, val in v.items() if k != "name"}}
        model = opt = fwd = it = None
        try:
            torch.manual_seed(0)
            model = build_model(c, len(ds.tracks), ds.bin_size).to(device)
            opt = make_optimizer(model, t, device)
            fwd = torch.compile(model) if t.get("compile") else model
            it = iter(_loader(ds, t, device))
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(warmup):                                  # includes compilation
                train_step(fwd, model, opt, next(it), device, t.get("precision", "auto"), t)
            _sync(device)
            rec["warmup_s"] = time.time() - t0
            wait, t1 = 0.0, time.time()
            for _ in range(steps):
                tw = time.time()
                b = next(it)
                wait += time.time() - tw
                train_step(fwd, model, opt, b, device, t.get("precision", "auto"), t)
            _sync(device)
            dt = time.time() - t1
            rec |= {"samples_per_s": steps * t["batch_size"] / dt, "data_wait_frac": wait / dt,
                    "step_ms": 1000 * dt / steps}
            if device.type == "cuda":
                rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            if usd_per_hour:
                rec["usd_per_1k_samples"] = usd_per_hour / 3600 / rec["samples_per_s"] * 1000
        except torch.OutOfMemoryError:
            rec["error"] = "out of GPU memory"
        finally:
            del model, opt, fwd, it
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            torch._dynamo.reset()
        log(" ".join(f"{k}={val:.3g}" if isinstance(val, float) else f"{k}={val}" for k, val in rec.items()))
        results.append(rec)
    return results


def profile(cfg: dict, trace_path: str | Path, active: int = 5, row_limit: int = 25) -> str:
    """Profile a few training steps. Returns the top kernels table; writes a Chrome trace to `trace_path`."""
    from torch.profiler import ProfilerActivity, schedule
    from torch.profiler import profile as tprofile
    device = pick_device(cfg["train"].get("device", "auto"))
    t = cfg["train"]
    setup_cuda(t)
    ds = _dataset(cfg)
    model = build_model(cfg, len(ds.tracks), ds.bin_size).to(device)
    opt = make_optimizer(model, t, device)
    fwd = torch.compile(model) if t.get("compile") else model
    it = iter(_loader(ds, t, device))
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with tprofile(activities=acts, schedule=schedule(wait=2, warmup=3, active=active)) as prof:
        for _ in range(2 + 3 + active):
            train_step(fwd, model, opt, next(it), device, t.get("precision", "auto"), t)
            _sync(device)
            prof.step()
    Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace_path))
    ka = prof.key_averages()
    for key in ("self_device_time_total", "self_cuda_time_total", "self_cpu_time_total"):
        try:
            return ka.table(sort_by=key, row_limit=row_limit)
        except (AttributeError, KeyError, ValueError):
            continue
    return ka.table(row_limit=row_limit)
