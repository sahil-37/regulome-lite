"""The retraining loop: pre-flight checks -> warm-start fine-tuning on several seeds -> held-out deep
evaluation -> promote to a bundle, or not.

    checks = preflight(cfg, manifest="manifests/k562.tsv")          # before any GPU time is spent
    runs = finetune_overrides("runs/final/final_100k/best.pt", seeds=(0, 1, 2))
    ... train each run, deep_eval each on the validation chromosome ...
    decision = promotion(candidates, incumbent=..., paired=...)     # promote or not, with reasons

Modal wiring: `modal run modal_app/train.py::retrain` (a dry run by default: checks and cost only).

What each step checks, and why:

- **Data identity.** The signal files the dataset was built from (meta.json) must be the ones in the
  manifest, and SHA-256 of both is recorded, so a result can be traced to its exact inputs.
- **Held-out chromosomes.** Validation (chr8) and test (chr9) must not be in the training set, and the
  checkpoint a warm start copies weights from must not have trained on them either: a warm start from
  a model that saw chr8 leaks chr8 into every model fine-tuned from it.
- **Paralog leakage.** The eval-only homology mask (homology.py) must exist for the validation
  chromosome, so bins copied from training chromosomes don't inflate the score.
- **Replicate ceiling.** Per-replicate tracks must exist for the validation chromosome, so the result
  can be stated as a share of what a second experiment would reach (ceiling.py).

Promotion reads `ceiling.deep_eval` and `ceiling.bootstrap` output on the validation chromosome:

- **Gain:** the share of the replicate ceiling at 32 bp over all bins (not in peaks only: inside peaks
  the ceiling is lower, which flatters the share). Each seed is compared with the incumbent on the same
  1 Mb blocks; a seed counts as better when the lower end of its paired 95% CI is above 0.
- **Calibration:** bins grouped by *predicted* value, measured / predicted ratio per group. Grouping by
  measured value is biased by regression to the mean (README, stage 5), so it is not used here.
- Tracks whose ceiling is invalid (pooled track is not the mean of its replicates) are left out of the
  share and listed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CAL_BAND = (0.8, 1.25)            # measured / predicted allowed in each prediction group
CAL_TOP_EXEMPT = 0.999            # the top 0.1% of predictions is reported, not enforced (few bins)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check(name: str, ok: bool, detail: str, required: bool = True) -> dict:
    return {"check": name, "ok": bool(ok), "required": required, "detail": detail}


# ------------------------------------------------------------------------------------------ pre-flight
def preflight(cfg: dict, manifest=None, test=None, require_replicates: bool = True) -> dict:
    """Checks a training config against its dataset before training. Returns {"ok", "checks", ...}."""
    import torch
    dc = cfg["data"]
    root = Path(dc["root"])
    meta = json.loads((root / "meta.json").read_text())
    train, valid = list(dc["train"]), list(dc["valid"])
    test = list(test if test is not None else meta.get("split", {}).get("test", []))
    checks, out = [], {"meta_sha256": sha256(root / "meta.json")}

    if manifest is not None:
        m = pd.read_csv(manifest, sep="\t")
        sig = m[m.role == "signal"]
        want = dict(zip(sig.track, sig.accession, strict=True))
        have = meta.get("signal_files", {})
        diff = sorted(t for t in set(want) | set(have) if want.get(t) != have.get(t))
        out["manifest_sha256"] = sha256(manifest)
        checks.append(_check("data identity", not diff, "signal files match the manifest" if not diff else
                             f"dataset and manifest disagree on {diff}"))
    else:
        checks.append(_check("data identity", True, "no manifest given: only meta.json hashed", required=False))

    leak = sorted(set(train) & set(valid + test))
    checks.append(_check("held-out chromosomes", not leak,
                         f"train excludes valid {valid} and test {test}" if not leak else f"train includes {leak}"))

    init = cfg.get("train", {}).get("init_from")
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        seen = sorted(set(ck["config"]["data"]["train"]) & set(valid + test))
        checks.append(_check("warm start held out", not seen,
                             f"{Path(init).name} never trained on {valid + test}" if not seen else
                             f"{Path(init).name} trained on held-out {seen}"))
        new = sorted(set(dc.get("tracks") or meta["tracks"]) - set(ck["tracks"]))
        out["fresh_heads"] = new

    ex = dc.get("exclude")
    files = [root / ex / f"{c}.npy" for c in valid] if ex else []
    missing = [f.name for f in files if not f.exists()]
    frac = {f.stem: float(np.load(f).mean()) for f in files if f.exists()}
    checks.append(_check("paralog mask", bool(ex) and not missing,
                         f"homology mask covers {frac}" if ex and not missing else
                         f"no eval homology mask for {missing or valid} (data.exclude)"))

    idx = root / "replicates" / "index.json"
    tracks = dc.get("tracks") or meta["tracks"]
    if idx.exists():
        index = json.loads(idx.read_text())
        with_reps = [t for t in tracks if len(index.get(t, [])) >= 2
                     and all((root / "replicates" / f"{t}.{a}.{valid[0]}.npy").exists() for a in index[t])]
        ok = bool(with_reps)
        detail = f"replicate ceiling for {with_reps} on {valid[0]}; none for {sorted(set(tracks) - set(with_reps))}"
    else:
        ok, detail = False, "no replicates/index.json: build with modal_app/data.py::replicates"
    checks.append(_check("replicate ceiling", ok, detail, required=require_replicates))

    out["ok"] = all(c["ok"] for c in checks if c["required"])
    out["checks"] = checks
    return out


# ------------------------------------------------------------------------------------------ fine-tuning
def finetune_overrides(init_from: str, seeds=(0, 1, 2), freeze_steps: int = 1000, steps: int = 5000,
                       lr: float = 3e-4, warmup: int = 200, aux_dropout: float = 0.0) -> dict[str, list[str]]:
    """Config overrides per seed. Stage A (head alignment) and stage B (full model) are one run:
    for `freeze_steps` only the output heads (and the aux projection) learn, then everything does,
    under one warmup + cosine schedule. The defaults are a starting point, not measured values:
    pilot them on one seed before a full ensemble."""
    if freeze_steps >= steps:
        raise ValueError("freeze_steps must be below steps, or the body never trains")
    base = [f"train.init_from={init_from}", f"train.freeze_steps={freeze_steps}", f"train.steps={steps}",
            f"train.lr={lr}", f"train.warmup={warmup}", f"train.eval_every={max(steps // 5, 1)}"]
    if aux_dropout:
        base.append(f"model.aux_dropout={aux_dropout}")
    return {f"seed{s}": [*base, f"train.seed={s}"] for s in seeds}


# ------------------------------------------------------------------------------------------ promotion
def calibration_failures(result: dict, band=CAL_BAND, top_exempt: float = CAL_TOP_EXEMPT) -> list[dict]:
    """Prediction groups whose measured / predicted ratio is outside `band` (deep_eval output)."""
    bad = []
    for name, t in result["tracks"].items():
        for g in t.get("calibration_by_prediction", []):
            ratio = g["measured"] / max(g["predicted"], 1e-12)
            if g["quantiles"][1] <= top_exempt and not band[0] <= ratio <= band[1]:
                bad.append({"track": name, "quantiles": g["quantiles"], "measured_over_predicted": ratio})
    return bad


def promotion(candidates: dict[str, dict], incumbent: dict | None = None,
              paired: dict[str, dict] | None = None, band=CAL_BAND) -> dict:
    """candidates {seed: deep_eval result}; incumbent: deep_eval of the model in service (same chromosome
    and windows); paired {seed: bootstrap(incumbent block_stats, seed block_stats)}.

    Promote when every seed is calibrated within `band` and, if there is an incumbent, every seed's
    paired 95% CI for the 32 bp ceiling share lies above 0."""
    reasons, per_seed = [], {}
    for s, r in candidates.items():
        row = {"ceiling_fraction_32bp": r["summary"]["ceiling_fraction_32bp"], "r_32bp": r["summary"]["r_32bp"],
               "calibration_failures": calibration_failures(r, band),
               "ceiling_invalid": sorted(n for n, t in r["tracks"].items() if t["32bp"].get("ceiling_invalid"))}
        if paired and s in paired:
            d = paired[s]["b_minus_a"]["ceiling_fraction_32bp"]
            row["gain"] = d
            row["verdict"] = "better" if d["ci"][0] > 0 else "worse" if d["ci"][1] < 0 else "no clear difference"
        per_seed[s] = row
    cal_bad = {s: r["calibration_failures"] for s, r in per_seed.items() if r["calibration_failures"]}
    if cal_bad:
        reasons.append(f"calibration outside {band} in {sorted(cal_bad)}")
    if incumbent is not None:
        if not paired or set(paired) != set(candidates):
            reasons.append("no paired comparison with the incumbent for every seed")
        else:
            not_better = sorted(s for s, r in per_seed.items() if r["verdict"] != "better")
            if not_better:
                reasons.append(f"not better than the incumbent: {not_better}")
    shares = [r["ceiling_fraction_32bp"] for r in per_seed.values()]
    return {"promote": not reasons, "reasons": reasons or ["all checks passed"], "per_seed": per_seed,
            "ceiling_fraction_32bp_mean": float(np.mean(shares)), "ceiling_fraction_32bp_range":
            [float(min(shares)), float(max(shares))],
            "incumbent_ceiling_fraction_32bp": incumbent["summary"]["ceiling_fraction_32bp"] if incumbent else None,
            "calibration_band": list(band)}
