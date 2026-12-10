"""What a Pearson r is worth: replicate ceilings, coarser bins, peak ranking and within-peak accuracy.

The headline metric (Pearson of log1p signal per 32 bp bin) can't say on its own how good a model is.
This module scores a checkpoint on the validation windows, using the same bins as `evaluate`, in four
more ways:

1. **Replicate ceiling.** ENCODE publishes each biological replicate's own signal track. Two replicates
   of one experiment disagree because of measurement noise; a model can't beat that. With k replicates
   whose average pairwise r is r1, the pooled track the model is trained on has reliability
   rho_k = k r1 / (1 + (k - 1) r1) (Spearman-Brown). The best correlation any prediction can reach
   with it is sqrt(rho_k), the ceiling. Reported: model r / ceiling.
   Assumes independent noise per replicate. Fold-change tracks share one control, which correlates
   their noise, so the ceiling is if anything too high and the fraction too low. It also assumes the
   pooled track behaves like the mean of its replicates; a track whose pooled signal correlates below
   `VALID_POOLED_R` with that mean (replicates of very unequal depth) gets no ceiling.
2. **r at 128 bp and 1 kb.** Mean signal over 4 and 32 bins (a coarse bin counts only if every part
   is unmasked), so the number can be set beside published setups (Enformer: 128 bp).
3. **Peak AUPRC.** Bins overlapping the experiment's own peak calls are positives; the score is the
   predicted signal. The base rate is the fraction of bins in peaks.
4. **Within-peak r.** Pearson over peak bins only: does the model get the heights right where there is
   signal, rather than separating peaks from background?

    regulome deep-eval runs/final/best.pt --replicates replicates      (see modal_app/train.py::deep_eval)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from regulome.uq_eval import average_precision

POOLS = {"32bp": 1, "128bp": 4, "1kb": 32}
VALID_POOLED_R = 0.95


def pool(x: np.ndarray, w: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean over p consecutive bins within each window. x [n_win, bins, ...], w [n_win, bins]."""
    if p == 1:
        return x, w
    n, b = w.shape
    b2 = b // p
    xs = x[:, :b2 * p].reshape(n, b2, p, *x.shape[2:]).mean(2)
    ws = w[:, :b2 * p].reshape(n, b2, p).all(2)
    return xs, ws


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman_brown(r1: float, k: int) -> float:
    """Reliability of the mean of k replicates whose pairwise correlation is r1."""
    return k * r1 / (1 + (k - 1) * r1)


def ceiling(reps: list[np.ndarray]) -> dict:
    """reps: aligned 1-D log1p signals of single replicates. Returns pairwise r, rho_k and the ceiling."""
    k = len(reps)
    if k < 2:
        return {"replicates": k, "r_pairwise": None, "ceiling": None}
    rs = [pearson(reps[i], reps[j]) for i in range(k) for j in range(i + 1, k)]
    r1 = float(np.mean(rs))
    rho = spearman_brown(max(r1, 0.0), k)
    return {"replicates": k, "r_pairwise": r1, "ceiling": float(np.sqrt(rho))}


def read_peaks(path: str | Path) -> pd.DataFrame:
    with gzip.open(path, "rt") as fh:
        return pd.read_csv(fh, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])


def peak_bins(peaks: pd.DataFrame, chrom: str, n_bins: int, bin_size: int) -> np.ndarray:
    sub = peaks[peaks.chrom == chrom]
    m = np.zeros(n_bins + 1, np.int32)
    s = np.clip(sub.start.to_numpy() // bin_size, 0, n_bins)
    e = np.clip((sub.end.to_numpy() - 1) // bin_size + 1, 0, n_bins)
    np.add.at(m, s, 1)
    np.add.at(m, e, -1)
    return np.cumsum(m[:-1]) > 0


def score(pred: np.ndarray, y: np.ndarray, w: np.ndarray, tracks: list[str], in_peak: dict | None = None,
          reps: dict | None = None) -> dict:
    """pred, y [n_win, bins, tracks] (model units, not log); w [n_win, bins]; in_peak {track: bool
    [n_win, bins]}; reps {track: [array [n_win, bins] per replicate]} in the same units as y."""
    out = {}
    for t, name in enumerate(tracks):
        res = {}
        raw_reps = (reps or {}).get(name, [])
        for label, p in POOLS.items():
            pp, wp = pool(pred[..., t], w, p)
            yp, _ = pool(y[..., t], w, p)
            r = pearson(np.log1p(pp[wp]), np.log1p(yp[wp]))
            c = ceiling([np.log1p(pool(rr, w, p)[0][wp]) for rr in raw_reps])
            res[label] = {"r": r, **c, "fraction_of_ceiling": r / c["ceiling"] if c["ceiling"] else None}
        if in_peak is not None and name in in_peak:
            pk = in_peak[name] & w
            res["peaks"] = {"auprc": average_precision(pk[w], pred[..., t][w]), "base_rate": float(pk[w].mean()),
                            "bins_in_peaks": int(pk.sum())}
            c = ceiling([np.log1p(rr[pk]) for rr in raw_reps])
            r = pearson(np.log1p(pred[..., t][pk]), np.log1p(y[..., t][pk]))
            res["within_peaks"] = {"r": r, **c, "fraction_of_ceiling": r / c["ceiling"] if c["ceiling"] else None,
                                   "r_linear": pearson(pred[..., t][pk], y[..., t][pk])}
            res["calibration"] = calibration(pred[..., t][pk], y[..., t][pk])
            if len(raw_reps) >= 2:
                # noise alone flattens a ranking by measured height (regression to the mean): the same
                # table for replicate 2 sorted by replicate 1 shows how much flattening to expect anyway
                res["calibration_replicate"] = calibration(raw_reps[1][pk], raw_reps[0][pk])
        # calibration the standard way round: bins grouped by *predicted* value. Measurement noise doesn't
        # bias E[measured | predicted], so a calibrated model has ratio ~1 in every group, tall peaks included.
        res["calibration_by_prediction"] = [
            {**g, "quantiles": g["quantiles"], "ratio": g["predicted"] / max(g["measured"], 1e-12)}
            for g in _swap(calibration(y[..., t][w], pred[..., t][w], PRED_EDGES))]
        if len(raw_reps) >= 2:
            # Spearman-Brown treats the pooled track as the mean of its replicates; check that it is
            pv = pearson(np.log1p(y[..., t][w]), np.log1p(np.mean([rr[w] for rr in raw_reps], 0)))
            res["pooled_vs_mean_of_replicates_r"] = pv
            if not pv >= VALID_POOLED_R:
                for key in [*POOLS, "within_peaks"]:
                    if key in res:
                        res[key] |= {"ceiling_invalid": True, "fraction_of_ceiling": None}
        out[name] = res
    return out


CAL_EDGES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
PRED_EDGES = (0.0, 0.5, 0.9, 0.99, 0.999, 1.0)


def _swap(groups: list[dict]) -> list[dict]:
    """calibration(y, pred) groups by pred but names it 'measured'; put the names right."""
    return [{**g, "measured": g["predicted"], "predicted": g["measured"]} for g in groups]


def calibration(pred: np.ndarray, y: np.ndarray, edges=CAL_EDGES) -> list[dict]:
    """Peak bins grouped by measured height (quantiles of y): mean measured and mean predicted per group.
    A ratio that falls toward the top means the model flattens the tallest peaks."""
    q = np.quantile(y, edges)
    out = []
    for i, (lo, hi) in enumerate(zip(q[:-1], q[1:], strict=True)):
        m = (y >= lo) & ((y < hi) if i < len(q) - 2 else (y <= hi))
        if m.any():
            out.append({"quantiles": [edges[i], edges[i + 1]], "n": int(m.sum()), "measured": float(y[m].mean()),
                        "predicted": float(pred[m].mean()), "ratio": float(pred[m].mean() / max(y[m].mean(), 1e-12))})
    return out


def summarize(per_track: dict) -> dict:
    """Means over tracks (ceiling fractions over the tracks that have one)."""
    def mean(vals):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else None
    s = {}
    for label in POOLS:
        s[f"r_{label}"] = mean([v[label]["r"] for v in per_track.values()])
        s[f"ceiling_fraction_{label}"] = mean([v[label]["fraction_of_ceiling"] for v in per_track.values()])
    s["auprc"] = mean([v["peaks"]["auprc"] for v in per_track.values() if "peaks" in v])
    s["auprc_base_rate"] = mean([v["peaks"]["base_rate"] for v in per_track.values() if "peaks" in v])
    s["r_within_peaks"] = mean([v["within_peaks"]["r"] for v in per_track.values() if "within_peaks" in v])
    # the same share computed the other way: mean r over the tracks with a ceiling / their mean ceiling
    with_c = [v["32bp"] for v in per_track.values() if v["32bp"]["fraction_of_ceiling"] is not None]
    s["tracks_with_ceiling"] = len(with_c)
    s["r_32bp_tracks_with_ceiling"] = mean([v["r"] for v in with_c])
    s["ceiling_32bp_mean"] = mean([v["ceiling"] for v in with_c])
    s["ratio_of_means_32bp"] = (s["r_32bp_tracks_with_ceiling"] / s["ceiling_32bp_mean"]) if with_c else None
    return s


def load_replicates(root: str | Path, chrom: str, sub: str = "replicates") -> dict[str, list[np.ndarray]]:
    """{track: [per-bin signal of each single replicate on chrom]}, from <root>/<sub>/index.json."""
    d = Path(root) / sub
    index = json.loads((d / "index.json").read_text())
    return {t: [np.load(d / f"{t}.{acc}.{chrom}.npy", mmap_mode="r") for acc in accs] for t, accs in index.items()}


def collect(model, ds, device, batch_size: int = 32, precision: str = "auto"):
    """Predictions, targets and masks over every window of `ds`, as numpy [n_win, bins, ...]."""
    import torch
    from torch.utils.data import DataLoader

    from regulome.train import autocast
    model.eval()
    P, Y, W = [], [], []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=batch_size, shuffle=False):
            with autocast(device, precision):
                p = model(b["seq"].to(device), b["aux"].to(device) if "aux" in b else None)
            P.append(p.float().cpu().numpy())
            Y.append(b["y"].numpy())
            W.append(b["w"].numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(W)


def _windows(ds, arr: np.ndarray) -> np.ndarray:
    """A per-bin array of one chromosome cut to each window's predicted bins: [n_win, bins, ...]."""
    return np.stack([np.asarray(arr[b0 + ds.crop:b0 + ds.win_bins - ds.crop]) for _, b0 in ds.windows])


def deep_eval(ckpt, root, chrom: str = "chr8", device: str = "auto", mappability=None,
              max_windows: int | None = None, block_bp: int = 1_000_000) -> dict:
    """Every metric above for one checkpoint on one held-out chromosome (32 bp models only)."""
    import copy

    from regulome.train import load_checkpoint, make_datasets, pick_device
    dev = pick_device(device)
    model, ck = load_checkpoint(ckpt, dev)
    cfg = copy.deepcopy(ck["config"])
    if mappability is not None:
        cfg["data"]["mappability"] = mappability or None
    if max_windows is not None:
        cfg["data"]["max_valid_windows"] = max_windows
    scale = np.array(ck["scale"])
    _, ds = make_datasets(cfg, root=root, valid=[chrom], scale=scale, with_train=False)
    if ds.pool != 1:
        raise ValueError("deep_eval needs 32 bp outputs")
    pred, y, w = collect(model, ds, dev, cfg["train"]["batch_size"], cfg["train"].get("precision", "auto"))

    root = Path(root)
    _, targets, mask = ds._get(chrom)
    keep = ~np.asarray(mask)
    in_peak, reps = {}, {}
    rep_index = root / "replicates" / "index.json"
    rep_files = load_replicates(root, chrom) if rep_index.exists() else {}
    for t, name in enumerate(ds.tracks):
        pk = root / "peaks" / f"{name}.bed.gz"
        if pk.exists():
            in_peak[name] = _windows(ds, peak_bins(read_peaks(pk), chrom, len(mask), ds.bin_size))
        col = ds.all_tracks.index(name)
        pooled_mean = float(np.asarray(targets[:, col])[keep].mean())
        reps[name] = []
        for r in rep_files.get(name, []):
            factor = pooled_mean / max(float(np.asarray(r)[keep].mean()), 1e-12) / ds.scale[t]
            reps[name].append(_windows(ds, r).astype(np.float32) * factor)
    per_track = score(pred, y, w, ds.tracks, in_peak, reps)
    blocks = [b0 * ds.bin_size // block_bp for _, b0 in ds.windows]
    return {"chrom": chrom, "windows": len(ds), "bins": int(w.sum()), "tracks": per_track,
            "summary": summarize(per_track),
            "block_stats": mark_invalid(block_stats(pred, y, w, ds.tracks, in_peak, reps, blocks), per_track),
            "block_bp": block_bp}


# --------------------------------------------------------------------------- confidence intervals
def _suff(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])


def _r(st: np.ndarray) -> np.ndarray:
    """Pearson r from summed sufficient statistics [..., 6]."""
    n, sx, sy, sxx, syy, sxy = np.moveaxis(st, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


def block_stats(pred, y, w, tracks, in_peak, reps, block_of_window) -> dict:
    """Per-block sufficient statistics of log1p signal (32 bp bins): model vs target on all bins and on
    peak bins, and every replicate pair. Blocks are contiguous stretches (e.g. 1 Mb), so a bootstrap over
    blocks keeps neighbouring bins together instead of treating them as independent."""
    ids = sorted(set(block_of_window))
    win = np.asarray(block_of_window)
    lp, ly = np.log1p(pred), np.log1p(y)
    model = np.zeros((len(ids), len(tracks), 6))
    peak = np.zeros_like(model)
    pairs, k = {}, {}
    for t, name in enumerate(tracks):
        rr = [np.log1p(r) for r in (reps or {}).get(name, [])]
        k[name] = len(rr)
        pp = [(i, j) for i in range(len(rr)) for j in range(i + 1, len(rr))]
        pairs[name] = np.zeros((len(ids), len(pp), 6))
        pk = (in_peak or {}).get(name)
        for b, bid in enumerate(ids):
            sel = win == bid
            wb = w[sel]
            model[b, t] = _suff(lp[sel][..., t][wb], ly[sel][..., t][wb])
            if pk is not None:
                m = pk[sel] & wb
                peak[b, t] = _suff(lp[sel][..., t][m], ly[sel][..., t][m])
            for q, (i, j) in enumerate(pp):
                pairs[name][b, q] = _suff(rr[i][sel][wb], rr[j][sel][wb])
    return {"blocks": ids, "tracks": list(tracks), "model": model.tolist(), "peak": peak.tolist(),
            "pairs": {n: v.tolist() for n, v in pairs.items()}, "replicates": k}


def mark_invalid(bs: dict, per_track: dict) -> dict:
    """Record which tracks' ceilings failed the pooled-vs-replicates check, so the bootstrap skips them."""
    bs["ceiling_invalid"] = [t for t, v in per_track.items() if v["32bp"].get("ceiling_invalid")]
    return bs


def _summary_from(bs: dict, idx: np.ndarray) -> dict:
    model = np.asarray(bs["model"])[idx].sum(0)
    peak = np.asarray(bs["peak"])[idx].sum(0)
    r = _r(model)
    shares = []
    for t, name in enumerate(bs["tracks"]):
        k = bs["replicates"][name]
        if k >= 2 and name not in bs.get("ceiling_invalid", []):
            r1 = float(np.nanmean(_r(np.asarray(bs["pairs"][name])[idx].sum(0))))
            shares.append(r[t] / np.sqrt(spearman_brown(max(r1, 0.0), k)))
    return {"r_32bp": float(np.nanmean(r)), "ceiling_fraction_32bp": float(np.nanmean(shares)),
            "r_within_peaks": float(np.nanmean(_r(peak)))}


def bootstrap(a: dict, b: dict | None = None, n: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Block-bootstrap CIs for the headline means of one result (`block_stats` output). With `b` (same
    blocks, e.g. another model on the same windows), also the paired difference b - a."""
    if b is not None and b["blocks"] != a["blocks"]:
        raise ValueError("the two results were scored on different blocks")
    rng = np.random.default_rng(seed)
    nb = len(a["blocks"])
    full = np.arange(nb)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    keys = ("r_32bp", "ceiling_fraction_32bp", "r_within_peaks")
    sa, sb, sd = {k: [] for k in keys}, {k: [] for k in keys}, {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, nb, nb)
        x = _summary_from(a, idx)
        for k in keys:
            sa[k].append(x[k])
        if b is not None:
            y = _summary_from(b, idx)
            for k in keys:
                sb[k].append(y[k])
                sd[k].append(y[k] - x[k])

    def ci(point, draws):
        return {"value": point, "ci": [float(np.quantile(draws, lo)), float(np.quantile(draws, hi))]}

    pa = _summary_from(a, full)
    out = {"blocks": nb, "a": {k: ci(pa[k], sa[k]) for k in keys}}
    if b is not None:
        pb = _summary_from(b, full)
        out["b"] = {k: ci(pb[k], sb[k]) for k in keys}
        out["b_minus_a"] = {k: ci(pb[k] - pa[k], sd[k]) for k in keys}
    return out
