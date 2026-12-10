"""A k-mer baseline the network has to beat.

For every 32 bp bin, count the k-mers (k=4, so 256 features) in a window of `flank` bp on each side.
Fit ridge regression from those counts to log1p(signal / scale), separately for each track.
This captures local sequence composition (GC, CpG, short motifs) and nothing longer-range.

It is scored on the same validation windows, bins, mask and metric as the network:
Pearson r in log1p space.
"""
from __future__ import annotations

import numpy as np

from regulome.windows import WindowDataset


def kmer_counts(seq: np.ndarray, centers: np.ndarray, k: int = 4, flank: int = 512) -> np.ndarray:
    """Counts of each k-mer in [c - flank, c + flank) for each center; k-mers containing N are skipped."""
    out = np.zeros((len(centers), 4 ** k), dtype=np.float32)
    width = 2 * flank - k + 1
    offs = np.arange(width)
    for s in range(0, len(centers), 4096):
        c = centers[s:s + 4096]
        starts = np.clip(c - flank, 0, len(seq) - 2 * flank)
        pos = starts[:, None] + offs[None, :]
        code = np.zeros(pos.shape, dtype=np.int64)
        bad = np.zeros(pos.shape, dtype=bool)
        for j in range(k):
            b = seq[pos + j].astype(np.int64)
            bad |= b > 3
            code = code * 4 + np.minimum(b, 3)
        rows = np.broadcast_to(np.arange(len(c))[:, None], pos.shape)
        flat = (rows * 4 ** k + code)[~bad]
        out[s:s + len(c)] = np.bincount(flat, minlength=len(c) * 4 ** k).reshape(len(c), 4 ** k)
    return out


def _bins(ds: WindowDataset, max_bins: int | None, seed: int = 0):
    """Bin centers (bp), log1p targets and chromosome for every unmasked predicted bin of the dataset."""
    rows = []
    for chrom, b0 in ds.windows:
        bins = np.arange(b0 + ds.crop, b0 + ds.win_bins - ds.crop)
        rows.append((chrom, bins))
    chroms = sorted({c for c, _ in rows})
    out = {}
    for chrom in chroms:
        bins = np.unique(np.concatenate([b for c, b in rows if c == chrom]))
        seq, y, mask = ds._get(chrom)
        bins = bins[~np.asarray(mask[bins])]
        out[chrom] = (bins, np.log1p(np.asarray(y[bins], dtype=np.float32) / ds.scale), seq)
    if max_bins:
        total = sum(len(v[0]) for v in out.values())
        if total > max_bins:
            rng = np.random.default_rng(seed)
            for c, (bins, y, seq) in out.items():
                keep = np.sort(rng.choice(len(bins), int(len(bins) * max_bins / total), replace=False))
                out[c] = (bins[keep], y[keep], seq)
    return out


def featurize(ds: WindowDataset, k: int, flank: int, max_bins: int | None = None):
    xs, ys = [], []
    for bins, y, seq in _bins(ds, max_bins).values():
        xs.append(kmer_counts(np.asarray(seq), bins * ds.bin_size + ds.bin_size // 2, k, flank))
        ys.append(y)
    x = np.log1p(np.concatenate(xs))
    return x, np.concatenate(ys)


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float = 1.0):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = np.hstack([(x - mu) / sd, np.ones((len(x), 1), dtype=x.dtype)]).astype(np.float64)
    reg = lam * len(z) * np.eye(z.shape[1])
    reg[-1, -1] = 0
    w = np.linalg.solve(z.T @ z + reg, z.T @ y.astype(np.float64))
    return mu, sd, w


def predict_ridge(model, x):
    mu, sd, w = model
    z = np.hstack([(x - mu) / sd, np.ones((len(x), 1), dtype=x.dtype)])
    return z @ w


def kmer_baseline(train_ds: WindowDataset, valid_ds: WindowDataset, k: int = 4, flank: int = 512,
                  max_train_bins: int = 300_000, lam: float = 1e-3) -> dict:
    xt, yt = featurize(train_ds, k, flank, max_train_bins)
    xv, yv = featurize(valid_ds, k, flank)
    pred = predict_ridge(fit_ridge(xt, yt, lam), xv)
    r = [float(np.corrcoef(pred[:, j], yv[:, j])[0, 1]) for j in range(yv.shape[1])]
    return {"pearson": dict(zip(valid_ds.tracks, r, strict=True)), "pearson_mean": float(np.mean(r)),
            "train_bins": len(xt), "valid_bins": len(xv), "features": xt.shape[1]}


def run_baseline(cfg: dict, k: int = 4, flank: int = 512, max_train_windows: int | None = 2000) -> dict:
    """The k-mer baseline on a training config's split and windows (training windows evenly thinned)."""
    from regulome.windows import track_scale
    d = cfg["data"]
    scale = track_scale(d["root"], d["train"])
    tr = WindowDataset(d["root"], d["train"], d["seq_len"], d["crop_bins"], train=False, scale=scale,
                       max_windows=max_train_windows)
    va = WindowDataset(d["root"], d["valid"], d["seq_len"], d["crop_bins"], train=False, scale=scale,
                       max_windows=d.get("max_valid_windows"))
    return kmer_baseline(tr, va, k=k, flank=flank)
