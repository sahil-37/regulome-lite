"""Train and benchmark on Modal GPUs, reading the dataset built by modal_app/data.py.

    modal run modal_app/train.py                                         # configs/train/k562.yaml, 1 x A10G
    modal run modal_app/train.py --gpus 4 --gpu-type H100                # 4 x H100, DDP (torchrun)
    modal run modal_app/train.py --gpus 4 --overrides "train.strategy=fsdp out=runs/k562_fsdp"
    modal run modal_app/train.py::scaling                                # throughput vs GPU count and strategy
    modal run modal_app/train.py::baseline                               # 4-mer ridge on the same split (CPU)
    REGULOME_GPU=L4 modal run modal_app/train.py::bench                  # settings sweep + profile on one GPU

Each container copies the dataset (about 4.6 GB) from the Volume to local disk, then launches
`torchrun --nproc_per_node <gpus> -m regulome.cli train ...`, one process per GPU.

Checkpoints go to /vol/<out>. A background thread commits the Volume every minute. If Modal
preempts or restarts the container, the retry resumes from the last state.pt instead of step 0.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOL = Path("/vol")
GPU = os.environ.get("REGULOME_GPU", "A10G")
# The data loader kept the GPU fed with 0% wait (results/bench_a10.json), so CPU and memory are sized
# down: at 8 cores + 32 GiB they were 39% of the container's price on an A10. Per GPU:
CORES_PER_GPU = float(os.environ.get("REGULOME_CPU", 4))
MEM_GIB_PER_GPU = int(os.environ.get("REGULOME_MEM_GIB", 16))

# Modal list prices in USD per second, from https://modal.com/pricing (read 2026-12-05).
GPU_USD_S = {"T4": 0.000150, "L4": 0.000206, "A10G": 0.000275, "A10": 0.000275, "L40S": 0.000553,
             "A100": 0.000608, "A100-40GB": 0.000608, "A100-80GB": 0.000747, "H100": 0.001192,
             "H200": 0.001386, "B200": 0.002081}
CORE_USD_S, GIB_USD_S = 0.0000131, 0.00000222


def resources(gpu_type: str = GPU, n: int = 1) -> dict:
    """Container shape for n GPUs: CPU and memory scale with the GPU count."""
    return {"gpu": gpu_type if n == 1 else f"{gpu_type}:{n}", "cpu": CORES_PER_GPU * n,
            "memory": MEM_GIB_PER_GPU * n * 1024}


def usd_per_hour(gpu_type: str = GPU, n: int = 1) -> float:
    """Container price: GPUs + CPU cores + memory."""
    return 3600 * n * (GPU_USD_S[gpu_type.upper()] + CORES_PER_GPU * CORE_USD_S + MEM_GIB_PER_GPU * GIB_USD_S)


app = modal.App("regulome-train")
volume = modal.Volume.from_name("regulome-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "numpy", "pandas", "pyyaml", "requests", "wandb")
    .add_local_python_source("regulome")
    .add_local_dir(ROOT / "configs", "/root/configs")
)
GPU_FN = {"image": image, "volumes": {VOL: volume}, **resources()}


def _localize(cfg: dict, price: float) -> dict:
    import torch
    src = Path(cfg["data"]["root"])
    local = Path("/tmp/data") / src.name
    t0 = time.time()
    shutil.copytree(src, local, ignore=shutil.ignore_patterns("peaks"), dirs_exist_ok=True)
    print(f"copied {src} -> {local} in {time.time() - t0:.0f} s; {torch.cuda.device_count()} x "
          f"{torch.cuda.get_device_name()}")
    cfg["data"]["root"] = str(local)
    cfg["train"]["gpu"] = torch.cuda.get_device_name()
    cfg["train"]["usd_per_hour"] = price
    return cfg


@app.function(**GPU_FN, timeout=12 * 3600, retries=modal.Retries(max_retries=3, initial_delay=10.0))
def train_run(config: str, overrides: list[str], gpu_type: str = GPU, n_gpus: int = 1) -> dict:
    import torch

    from regulome.train import load_config
    t_start = time.time()
    n = torch.cuda.device_count()
    assert n == n_gpus, f"asked for {n_gpus} GPUs, container has {n}"
    cfg = _localize(load_config(f"/root/configs/train/{config}.yaml", overrides), usd_per_hour(gpu_type, n))
    cfg["out"] = str(VOL / cfg["out"])
    path = Path("/tmp/run_config.yaml")
    import yaml
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    stop = threading.Event()

    def commit_loop():                    # checkpoints are written by rank 0 inside torchrun
        while not stop.wait(60):
            volume.commit()

    committer = threading.Thread(target=commit_loop, daemon=True)
    committer.start()
    try:
        subprocess.run(["torchrun", "--standalone", f"--nproc_per_node={n}", "-m", "regulome.cli", "train",
                        str(path)], check=True)
    finally:
        stop.set()
        committer.join()
        volume.commit()
    res = json.loads((Path(cfg["out"]) / "result.json").read_text())
    container_s = time.time() - t_start                   # includes the data copy and compilation
    return {**res, "out": cfg["out"], "usd_per_hour": cfg["train"]["usd_per_hour"], "container_s": container_s,
            "usd_container": container_s * cfg["train"]["usd_per_hour"] / 3600}


@app.function(**GPU_FN, timeout=2 * 3600)
def bench_run(config: str, overrides: list[str], variants: list[dict], steps: int, warmup: int) -> dict:
    import json

    import torch

    from regulome.bench import benchmark, profile
    from regulome.train import load_config
    cfg = _localize(load_config(f"/root/configs/train/{config}.yaml", overrides), usd_per_hour())
    price = cfg["train"]["usd_per_hour"]
    res = benchmark(cfg, variants, steps=steps, warmup=warmup, usd_per_hour=price)
    name = GPU.split(":")[0].lower()
    out = VOL / "bench" / name
    table = profile(cfg, out / "trace.json")
    print(table)
    (out / "results.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "usd_per_hour": price,
                                                  "results": res}, indent=1))
    (out / "profile.txt").write_text(table)
    volume.commit()
    return {"gpu": torch.cuda.get_device_name(), "usd_per_hour": price, "results": res}


# precision / batch / compile / fused-optimizer sweep, all with the k562 model and 131 kb windows
VARIANTS = [
    {"name": "fp32", "train.precision": "fp32", "train.tf32": False, "train.batch_size": 8},
    {"name": "tf32", "train.precision": "fp32", "train.tf32": True, "train.batch_size": 8},
    {"name": "bf16 (current run)", "train.precision": "bf16", "train.batch_size": 8},
    {"name": "bf16+compile", "train.precision": "bf16", "train.batch_size": 8, "train.compile": True},
    {"name": "bf16+compile+fused b16", "train.precision": "bf16", "train.batch_size": 16, "train.compile": True,
     "train.fused_adam": True},
    {"name": "bf16+compile+fused b32", "train.precision": "bf16", "train.batch_size": 32, "train.compile": True,
     "train.fused_adam": True},
]


@app.local_entrypoint()
def bench(config: str = "k562", overrides: str = "", steps: int = 30, warmup: int = 8):
    r = bench_run.remote(config, overrides.split(), VARIANTS, steps, warmup)
    print(f"\n{r['gpu']} at ${r['usd_per_hour']:.2f}/h (GPU + {CORES_PER_GPU:.0f} cores + {MEM_GIB_PER_GPU} GiB)")
    print(f"{'setting':26s} {'samples/s':>9s} {'data wait':>9s} {'mem GB':>7s} {'$ / 1k samples':>14s}")
    for x in r["results"]:
        if "error" in x:
            print(f"{x['name']:26s} {x['error']}")
            continue
        print(f"{x['name']:26s} {x['samples_per_s']:9.1f} {x['data_wait_frac']:9.0%} {x.get('peak_mem_gb', 0):7.1f} "
              f"{x['usd_per_1k_samples']:14.4f}")


@app.function(image=image, volumes={VOL: volume}, cpu=4.0, memory=16384, timeout=2 * 3600)
def baseline_run(config: str, overrides: list[str]) -> dict:
    import json

    from regulome.baseline import run_baseline
    from regulome.train import load_config
    cfg = load_config(f"/root/configs/train/{config}.yaml", overrides)
    res = run_baseline(cfg)
    out = VOL / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_kmer.json").write_text(json.dumps(res, indent=1))
    volume.commit()
    return res


@app.local_entrypoint()
def baseline(config: str = "k562", overrides: str = ""):
    res = baseline_run.remote(config, overrides.split())
    print(f"4-mer ridge: {res['train_bins']:,} train bins, {res['valid_bins']:,} valid bins, "
          f"mean Pearson {res['pearson_mean']:.3f}")
    for k, v in res["pearson"].items():
        print(f"  {k:10s} {v:.3f}")


def _launch(config: str, overrides: list[str], gpu_type: str, n: int):
    return train_run.with_options(**resources(gpu_type, n)).spawn(config, overrides, gpu_type, n)


@app.local_entrypoint()
def main(config: str = "k562", overrides: str = "", gpus: int = 1, gpu_type: str = GPU):
    res = _launch(config, overrides.split(), gpu_type, gpus).get()
    print(f"done: best mean validation Pearson {res['best_valid_pearson_mean']:.3f}, {res['steps']} steps "
          f"({res['steps_this_session']} this session) on {res['gpus']} x {gpu_type} ({res['strategy']}), "
          f"{res['seconds'] / 60:.1f} min, about ${res['usd']:.2f} -> volume regulome-data:{res['out'].removeprefix('/vol')}")


def _steady(out: str) -> dict:
    """Median throughput over log records after warm-up (compilation, first data-loader fill)."""
    import statistics
    path = f"/{out}/metrics.jsonl"
    recs = [json.loads(x) for x in b"".join(volume.read_file(path)).decode().splitlines()]
    logs = [r for r in recs if "samples_per_s" in r][3:]
    return {"samples_per_s": statistics.median(r["samples_per_s"] for r in logs),
            "data_wait_frac": statistics.median(r["data_wait_frac"] for r in logs),
            "gpu_mem_gb": max(r.get("gpu_mem_gb", 0) for r in logs), "log_records": len(logs)}


@app.local_entrypoint()
def scaling(runs: str = "A10G:1:ddp,A10G:2:ddp,A10G:4:ddp,A10G:4:fsdp", steps: int = 400, config: str = "k562",
            locked: bool = True):
    """Throughput vs GPU count and strategy. Each run is a short real training run, launched in parallel.

    runs: comma-separated gpu_type:count:strategy. `locked` trains the phase-1 configuration (LOCKED).
    Writes results/scaling.json (merged with earlier runs, keyed by config, GPU, count and strategy).

    modal run modal_app/train.py::scaling --config mini --runs A10G:1:ddp,H100:1:ddp,H100:8:ddp --steps 600
    """
    import yaml
    batch = yaml.safe_load((ROOT / "configs" / "train" / f"{config}.yaml").read_text())["train"]["batch_size"]
    specs = [r.split(":") for r in runs.split(",")]
    calls = []
    for gpu_type, n, strategy in specs:
        out = f"runs/scaling/{config}/{gpu_type.lower()}x{n}_{strategy}"
        ov = [f"out={out}", f"train.steps={steps}", f"train.strategy={strategy}", "train.eval_every=1000000",
              "train.log_every=25", "train.ckpt_every=1000000", "train.resume=false", "data.max_valid_windows=16",
              "train.warmup=50", *(LOCKED if locked else [])]
        print(f"launching {config}: {gpu_type} x {n} ({strategy}), {steps} steps")
        calls.append((gpu_type, int(n), strategy, out, _launch(config, ov, gpu_type, int(n))))
    results_path = ROOT / "results" / "scaling.json"
    rows = {(r.get("config", "k562"), r["gpu"], r["gpus"], r["strategy"]): r for r in
            (json.loads(results_path.read_text()) if results_path.exists() else [])}
    for gpu_type, n, strategy, out, call in calls:
        res = call.get()
        row = {"config": config, "locked": locked, "gpu": gpu_type, "gpus": n, "strategy": strategy,
               "batch_per_gpu": batch, "usd_per_hour": res["usd_per_hour"], **_steady(out)}
        row["usd_per_1k_samples"] = row["usd_per_hour"] / 3600 / row["samples_per_s"] * 1000
        rows[(config, gpu_type, n, strategy)] = row
    for r in rows.values():
        r.setdefault("config", "k562")
    out_rows = sorted(rows.values(), key=lambda r: (r["config"], r["gpu"], r["strategy"], r["gpus"]))
    for r in out_rows:                      # efficiency against the same GPU type with 1 GPU
        one = rows.get((r["config"], r["gpu"], 1, "ddp"))
        r["scaling_efficiency"] = r["samples_per_s"] / (r["gpus"] * one["samples_per_s"]) if one else None
    results_path.parent.mkdir(exist_ok=True)
    results_path.write_text(json.dumps(out_rows, indent=1))
    print(f"\n{'config':7s} {'GPUs':12s} {'strategy':8s} {'samples/s':>9s} {'efficiency':>10s} {'data wait':>9s} {'mem GB':>7s} "
          f"{'$/h':>6s} {'$ / 1k samples':>14s}")
    for r in out_rows:
        eff = f"{r['scaling_efficiency']:.0%}" if r["scaling_efficiency"] else "-"
        print(f"{r['config']:7s} {r['gpu'] + ' x ' + str(r['gpus']):12s} {r['strategy']:8s} {r['samples_per_s']:9.1f} {eff:>10s} "
              f"{r['data_wait_frac']:9.0%} {r['gpu_mem_gb']:7.1f} {r['usd_per_hour']:6.2f} {r['usd_per_1k_samples']:14.4f}")


# Phase 1 ablations on the mini config: one change each against `base`.
ABLATIONS = {
    "base": [],                                                     # per-bin Poisson, soft clip at 32x
    "clip384": ["train.loss_clip=384"],                             # let tall peaks through
    "pm": ["train.loss=poisson_multinomial", "train.loss_clip=0"],  # count + shape, no clip
    "pool4": ["model.attn_pool=4"],                                 # attention over 128 bp tokens
}


def _row(name: str, res: dict) -> dict:
    ev = res.get("best_valid") or {}
    row = {"name": name, "out": res["out"].removeprefix("/vol/"), "steps": res["steps"],
           "pearson_mean": ev.get("pearson_mean"), "pearson_strict_mean": ev.get("pearson_strict_mean"),
           "peak_height_mean": ev.get("peak_height_mean"), "best_step": ev.get("step"),
           "pearson": ev.get("pearson"), "peak_height": ev.get("peak_height"),
           "train_min": res["seconds"] / 60, "usd_train": res["usd"],
           "usd_container": res.get("usd_container"), "usd_per_hour": res["usd_per_hour"]}
    try:
        row |= _steady(res["out"].removeprefix("/vol/"))
    except Exception as e:                                        # noqa: BLE001 - throughput is optional here
        row["steady_error"] = str(e)
    return row


def _run_set(config: str, runs: dict[str, list[str]], tag: str, gpu_type: str) -> list[dict]:
    calls = []
    for name, ov in runs.items():
        out = f"runs/{tag}/{name}"
        print(f"launching {name}: {' '.join(ov) or '(config as is)'} -> {out}")
        calls.append((name, _launch(config, [f"out={out}", *ov], gpu_type, 1)))
    rows = []
    for name, call in calls:
        rows.append(_row(name, call.get()))
        r = rows[-1]
        print(f"  {name:10s} r {r['pearson_mean']:.3f} (no dup {r['pearson_strict_mean'] or float('nan'):.3f}) "
              f"peak height {r['peak_height_mean']:.2f}  {r['train_min']:.1f} min  ${r['usd_container']:.2f}")
    path = ROOT / "results" / f"{tag}.json"
    old = {r["name"]: r for r in (json.loads(path.read_text()) if path.exists() else [])}
    old |= {r["name"]: r for r in rows}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(list(old.values()), indent=1))
    print(f"wrote {path.relative_to(ROOT)}; total about ${sum(r['usd_container'] or 0 for r in rows):.2f}")
    return rows


@app.local_entrypoint()
def ablate(config: str = "mini", names: str = "base,clip384,pm,pool4", extra: str = "", tag: str = "phase1",
           gpu_type: str = GPU):
    """Phase 1: one single-seed run per ablation, in parallel. `extra` overrides apply to all of them.

    modal run modal_app/train.py::ablate                                  # the four runs
    modal run modal_app/train.py::ablate --names base --extra "train.steps=300" --tag smoke
    """
    runs = {n: ABLATIONS[n] + extra.split() for n in names.split(",")}
    _run_set(config, runs, tag, gpu_type)


# The configuration locked in phase 1 (results/phase1.json), and the phase-5 recipe pilots on top of it.
LOCKED = ["train.loss=poisson_multinomial", "train.loss_clip=0", "model.attn_pool=4"]
RECIPE = ["train.steps=30000", "train.warmup=2000", "train.eval_every=2000"]
PILOTS = {
    "long": [],                                                        # 3x longer, 4x warmup
    "long_map": ["data.mappability=mappability"],                      # + mask unmappable bins
    "long_map_lr5e-4": ["data.mappability=mappability", "train.lr=0.0005"],
    "final_100k": ["train.steps=100000", "train.eval_every=5000"],     # the chosen recipe, run long
}


@app.local_entrypoint()
def pilot(config: str = "mini", names: str = "long,long_map,long_map_lr5e-4", tag: str = "pilot",
          gpu_type: str = GPU):
    """Recipe pilots: longer training, mappability mask, learning rate (see README, phase 5)."""
    runs = {n: LOCKED + RECIPE + PILOTS[n] for n in names.split(",")}
    _run_set(config, runs, tag, gpu_type)


@app.function(**GPU_FN, timeout=2 * 3600)
def reeval_run(runs: list[str], max_windows: int = 2000) -> dict:
    """Every checkpoint scored on chr8 twice: all bins (the old protocol) and mappable bins only."""
    from regulome.train import evaluate_checkpoint
    volume.reload()
    out = {}
    for run in runs:
        out[run] = {}
        for proto, mp in [("all_bins", False), ("mappable", "mappability")]:
            r = evaluate_checkpoint(VOL / run / "best.pt", root=str(VOL / "k562_32bp"), max_windows=max_windows,
                                    device="cuda", exclude="homology", mappability=mp)
            out[run][proto] = {k: r[k] for k in ("pearson", "pearson_mean", "pearson_strict_mean",
                                                 "peak_height_mean")}
            print(f"{run:32s} {proto:9s} r {r['pearson_mean']:.3f}  no-dup {r['pearson_strict_mean']:.3f}  "
                  f"peak height {r['peak_height_mean']:.2f}")
    return out


@app.local_entrypoint()
def reeval(runs: str = "runs/ensemble/seed0,runs/pilot/long,runs/pilot/long_map,runs/pilot/long_map_lr5e-4",
           tag: str = "pilot_eval"):
    """modal run modal_app/train.py::reeval -> results/pilot_eval.json"""
    res = reeval_run.remote(runs.split(","))
    path = ROOT / "results" / f"{tag}.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


@app.function(**GPU_FN, timeout=2 * 3600)
def deep_eval_run(runs: list[str], chrom: str = "chr8", protocols: tuple = ("all_bins", "mappable")) -> dict:
    """Replicate ceiling, 128 bp / 1 kb r, peak AUPRC and within-peak r (src/regulome/ceiling.py)."""
    from regulome.ceiling import deep_eval
    volume.reload()
    out = {}
    for run in runs:
        out[run] = {}
        for proto, mp in [("all_bins", False), ("mappable", "mappability")]:
            if proto not in protocols:
                continue
            r = deep_eval(VOL / run / "best.pt", VOL / "k562_32bp", chrom, "cuda", mappability=mp)
            out[run][proto] = r
            s = r["summary"]
            print(f"{run:28s} {proto:9s} r32 {s['r_32bp']:.3f} ({s['ceiling_fraction_32bp']:.0%} of ceiling)  "
                  f"r128 {s['r_128bp']:.3f}  r1kb {s['r_1kb']:.3f}  AUPRC {s['auprc']:.3f} "
                  f"(base {s['auprc_base_rate']:.3f})  in-peak r {s['r_within_peaks']:.3f}")
    return out


@app.local_entrypoint()
def deep_eval(runs: str = "runs/ensemble/seed0,runs/final/final_100k", chrom: str = "chr8", tag: str = "deep_eval"):
    """modal run modal_app/train.py::deep_eval [--chrom chr9 --tag deep_eval_chr9] -> results/<tag>.json"""
    from regulome.ceiling import bootstrap
    names = runs.split(",")
    res = deep_eval_run.remote(names, chrom)
    path = ROOT / "results" / f"{tag}.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")
    # 1 Mb block bootstrap, both models resampled with the same blocks (first run = a, last = b)
    ci = {proto: bootstrap(res[names[0]][proto]["block_stats"], res[names[-1]][proto]["block_stats"], n=1000)
          for proto in res[names[0]]}
    ci = {"a": names[0], "b": names[-1], **ci}
    path = ROOT / "results" / f"{tag}_ci.json"
    path.write_text(json.dumps(ci, indent=1))
    for proto in ("all_bins", "mappable"):
        for k, v in ci[proto]["b_minus_a"].items():
            print(f"{proto:9s} {k:22s} b {ci[proto]['b'][k]['value']:.3f} {ci[proto]['b'][k]['ci']}  "
                  f"b - a {v['value']:+.3f} {v['ci']}")
    print(f"wrote {path.relative_to(ROOT)}")


@app.local_entrypoint()
def ensemble(config: str = "mini", seeds: str = "0,1,2", overrides: str = "", tag: str = "ensemble",
             gpu_type: str = GPU):
    """Phase 2: the same config trained with different seeds (init and data order), in parallel."""
    runs = {f"seed{s}": [f"train.seed={s}", *overrides.split()] for s in seeds.split(",")}
    _run_set(config, runs, tag, gpu_type)


@app.function(**GPU_FN, timeout=2 * 3600)
def score_variants_run(table: str, runs: list[str], dataset: str = "k562_32bp", radius: int = 128,
                       out: str = "variants/deltas.npz") -> dict:
    """Score every unique variant in /vol/<table> with each run's best.pt; deltas [runs, n, tracks] -> /vol/<out>."""
    import numpy as np
    import pandas as pd

    from regulome.train import load_checkpoint
    from regulome.variants import CODE, assert_held_out, motif_insertion, score
    volume.reload()
    d = pd.read_csv(VOL / table, sep="\t")
    u = d.drop_duplicates(["chrom", "pos", "ref", "alt"])[["chrom", "pos", "ref", "alt"]].reset_index(drop=True)
    seqs = {c: np.load(VOL / dataset / "seq" / f"{c}.npy") for c in u.chrom.unique()}
    deltas, tracks, t0, sanity = [], None, time.time(), []
    for r in runs:
        model, ck = load_checkpoint(VOL / r / "best.pt", "cuda")
        assert_held_out(u.chrom.unique(), ck["config"]["data"]["train"])
        tracks = ck["tracks"]
        per = np.zeros((len(u), len(tracks)), dtype=np.float32)
        for chrom, idx in u.groupby("chrom").indices.items():
            g = u.iloc[idx]
            per[idx] = score(model, seqs[chrom], g.pos.to_numpy(), g.ref.map(CODE).to_numpy(),
                             g.alt.map(CODE).to_numpy(), radius=radius, batch=128, device="cuda")
        deltas.append(per)
        print(f"{r}: {len(u):,} variants scored ({time.time() - t0:.0f} s so far)")
        if "ctcf" in tracks and "chr8" in seqs:              # scorer sanity check: a CTCF motif should raise CTCF
            starts = np.random.default_rng(0).integers(1_000_000, len(seqs["chr8"]) - 1_000_000, 200)
            mi = motif_insertion(model, seqs["chr8"], starts, device="cuda")
            j = tracks.index("ctcf")
            sanity.append({"run": r, "ctcf_motif": float(mi["motif"][j]), "ctcf_shuffled": float(mi["shuffled"][j])})
            print(f"  CTCF motif inserted: CTCF {sanity[-1]['ctcf_motif']:+.3f}, shuffled {sanity[-1]['ctcf_shuffled']:+.3f}")
    path = VOL / out
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, deltas=np.stack(deltas), runs=np.array(runs), tracks=np.array(tracks),
             chrom=u.chrom.to_numpy(), pos=u.pos.to_numpy(), ref=u.ref.to_numpy(), alt=u.alt.to_numpy())
    volume.commit()
    return {"variants": len(u), "runs": len(runs), "seconds": time.time() - t0, "out": str(path), "sanity": sanity}


@app.local_entrypoint()
def score_variants(runs: str, table: str = "variants/siraj_chr8_chr9.annotated.tsv.gz",
                   out: str = "variants/deltas.npz", gpu_type: str = GPU):
    """modal run modal_app/train.py::score_variants --runs runs/ensemble/seed0,runs/ensemble/seed1,..."""
    res = score_variants_run.with_options(**resources(gpu_type, 1)).remote(table, runs.split(","), out=out)
    print(res, f"about ${res['seconds'] * usd_per_hour(gpu_type, 1) / 3600:.2f}")


XCELL_RUNS = {"dna+atac": "runs/xcell_dna_atac/seed0", "atac_only": "runs/xcell_atac_only/seed0",
              "sequence_only": "runs/ensemble/seed0"}
XCELL_TRACKS = ["ctcf", "polr2a", "h3k27ac", "h3k4me3"]


@app.function(**GPU_FN, timeout=2 * 3600)
def xcell_eval_run(cells: list[str], chroms: list[str], max_windows: int = 2000) -> dict:
    """Each model scored on each cell's own measurements, plus copying K562's measured tracks."""
    from regulome.xcell import evaluate_transfer
    volume.reload()
    out = {}
    for cell in cells:
        root = str(VOL / f"{cell}_32bp")
        out[cell] = {}
        for name, run in XCELL_RUNS.items():
            r = evaluate_transfer(VOL / run / "best.pt", root, chroms, XCELL_TRACKS, max_windows, "cuda",
                                  k562_root=str(VOL / "k562_32bp") if cell != "k562" and name == "dna+atac" else None)
            out[cell][name] = r["model"]
            if "copy_k562" in r:
                out[cell]["copy_k562"] = r["copy_k562"]
            print(f"{cell:8s} {name:14s} mean r {r['model']['pearson_mean']:.3f}  "
                  + " ".join(f"{k} {v:.2f}" for k, v in r["model"]["pearson"].items()))
        if "copy_k562" in out[cell]:
            c = out[cell]["copy_k562"]
            print(f"{cell:8s} {'copy_k562':14s} mean r {c['pearson_mean']:.3f}  "
                  + " ".join(f"{k} {v:.2f}" for k, v in c["pearson"].items()))
    return out


@app.local_entrypoint()
def xcell(cells: str = "k562,gm12878,hepg2", chroms: str = "chr8,chr9", gpu_type: str = GPU):
    """modal run modal_app/train.py::xcell -> results/xcell.json"""
    res = xcell_eval_run.with_options(**resources(gpu_type, 1)).remote(cells.split(","), chroms.split(","))
    path = ROOT / "results" / "xcell.json"
    path.write_text(json.dumps({"chroms": chroms.split(","), "results": res}, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


# ------------------------------------------------------------------------------- retraining loop
@app.function(image=image, volumes={VOL: volume}, cpu=2.0, memory=8192, timeout=1800)
def preflight_run(config: str, overrides: list[str], manifest_text: str | None = None) -> dict:
    """regulome.retrain.preflight against the dataset on the Volume (CPU only)."""
    from regulome.retrain import preflight
    from regulome.train import load_config
    volume.reload()
    cfg = load_config(f"/root/configs/train/{config}.yaml", overrides)
    manifest = None
    if manifest_text:
        manifest = Path("/tmp/manifest.tsv")
        manifest.write_text(manifest_text)
    return preflight(cfg, manifest=manifest)


@app.function(image=image, volumes={VOL: volume}, cpu=2.0, memory=8192, timeout=1800)
def write_bundle_run(name: str, runs: list[str], kind: str, description: str, evaluation: dict) -> str:
    """Copy each run's best.pt into /vol/bundles/<name>/seed<i>.pt and write bundle.json."""
    from regulome.bundle import write_bundle
    volume.reload()
    root = VOL / "bundles" / name
    root.mkdir(parents=True, exist_ok=True)
    names = []
    for i, r in enumerate(runs):
        names.append(f"seed{i}.pt")
        shutil.copy(VOL / r / "best.pt", root / names[-1])
    write_bundle(root, name, names, kind, description, evaluation)
    volume.commit()
    return str(root)


def _slim(res: dict) -> dict:
    """deep_eval output without the per-block statistics (kept only for the bootstrap)."""
    return {k: v for k, v in res.items() if k != "block_stats"}


@app.local_entrypoint()
def retrain(config: str = "mini", init_from: str = "runs/final/final_100k", incumbent: str = "runs/final/final_100k",
            seeds: str = "0,1,2", freeze_steps: int = 1000, steps: int = 5000, lr: float = 3e-4,
            aux_dropout: float = 0.0, manifest: str = "manifests/k562.tsv", kind: str = "sequence",
            tag: str = "retrain", go: bool = False, gpu_type: str = GPU):
    """Pre-flight -> warm-start fine-tuning per seed -> deep eval on the validation chromosome -> promote.

    modal run modal_app/train.py::retrain                     # dry run: checks and cost estimate, no GPU
    modal run modal_app/train.py::retrain --go                # train, evaluate, promote to /vol/bundles/<tag>
    modal run modal_app/train.py::retrain --config xcell --init-from runs/xcell_dna_atac/seed0 \\
        --incumbent runs/xcell_dna_atac/seed0 --aux-dropout 0.2 --kind dna+atac --manifest "" --tag xcell_ft
    """
    from regulome.ceiling import bootstrap
    from regulome.retrain import finetune_overrides, promotion
    from regulome.train import load_config
    runs = {name: LOCKED + ov for name, ov in finetune_overrides(
        f"/vol/{init_from}/best.pt", [int(x) for x in seeds.split(",")], freeze_steps, steps, lr,
        aux_dropout=aux_dropout).items()}
    text = (ROOT / manifest).read_text() if manifest else None
    pre = preflight_run.remote(config, next(iter(runs.values())), text)
    for c in pre["checks"]:
        mark = "ok  " if c["ok"] else ("FAIL" if c["required"] else "warn")
        print(f"  [{mark}] {c['check']:22s} {c['detail']}")
    if pre.get("fresh_heads"):
        print(f"  heads trained from scratch (not in {init_from}): {pre['fresh_heads']}")
    if not pre["ok"]:
        raise SystemExit("pre-flight failed: nothing was trained")
    ref = json.loads((ROOT / "results" / "final.json").read_text())[0]          # measured on 1 x A10
    usd = ref["usd_container"] / ref["steps"] * steps * len(runs)
    print(f"estimate: {len(runs)} x {steps:,} steps ~ ${usd:.2f} of training (from final_100k's measured "
          f"${ref['usd_container']:.2f} per {ref['steps']:,} steps), plus about $0.10-0.30 for evaluation")
    if not go:
        print("dry run: add --go to train")
        return
    _run_set(config, runs, tag, gpu_type)
    chrom = load_config(ROOT / "configs" / "train" / f"{config}.yaml")["data"]["valid"][0]
    outs = {s: f"runs/{tag}/{s}" for s in runs}
    ev = deep_eval_run.remote([incumbent, *outs.values()], chrom, ("all_bins",))
    inc = ev[incumbent]["all_bins"]
    cands = {s: ev[o]["all_bins"] for s, o in outs.items()}
    paired = {s: bootstrap(inc["block_stats"], c["block_stats"], n=1000) for s, c in cands.items()}
    decision = promotion(cands, inc, paired)
    record = {"config": config, "init_from": init_from, "incumbent": incumbent, "chrom": chrom, "runs": runs,
              "preflight": pre, "decision": decision, "paired": paired,
              "deep_eval": {k: _slim(v["all_bins"]) for k, v in ev.items()}}
    path = ROOT / "results" / f"{tag}.json"
    path.write_text(json.dumps(record, indent=1))
    for s, r in decision["per_seed"].items():
        g = r.get("gain", {})
        print(f"  {s}: {r['ceiling_fraction_32bp']:.1%} of ceiling, vs incumbent {g.get('value', 0):+.3f} "
              f"{g.get('ci')} -> {r.get('verdict')}; calibration failures {len(r['calibration_failures'])}")
    print(f"{'PROMOTE' if decision['promote'] else 'KEEP INCUMBENT'}: {'; '.join(decision['reasons'])}")
    if decision["promote"]:
        evaluation = {"chrom": chrom, "ceiling_fraction_32bp_mean": decision["ceiling_fraction_32bp_mean"],
                      "incumbent": incumbent, "results": f"results/{tag}.json"}
        root = write_bundle_run.remote(tag, list(outs.values()), kind, f"fine-tuned from {init_from}", evaluation)
        print(f"bundle -> volume regulome-data:{root.removeprefix('/vol')}")
    print(f"wrote {path.relative_to(ROOT)}")
