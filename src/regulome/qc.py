"""Sanity checks on a built dataset, before any model sees it.

Per track: coverage, dynamic range, and peak enrichment (mean signal in the experiment's own peak
bins / mean outside them). Across tracks: Pearson correlation of log1p signal at 128 bp. Expected:
ATAC ~ DNase strongly correlated; H3K27ac with both; every track strongly enriched in its peaks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regulome.dataset import interval_mask, load_meta, read_bed


def pool(x: np.ndarray, k: int) -> np.ndarray:
    n = (x.shape[0] // k) * k
    return x[:n].reshape(n // k, k, *x.shape[1:]).mean(axis=1)


def summarize(root: Path, pool_to: int = 128) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    meta = load_meta(root)
    tracks, bs = meta["tracks"], meta["bin_size"]
    k = max(1, pool_to // bs)
    rows, pooled = [], []
    peak_sets = {t: read_bed(root / "peaks" / f"{t}.bed.gz") for t in tracks
                 if (root / "peaks" / f"{t}.bed.gz").exists()}
    for chrom in meta["chroms"]:
        y = np.load(root / "targets" / f"{chrom}.npy").astype(np.float32)
        keep = ~np.load(root / "mask" / f"{chrom}.npy")
        seq = np.load(root / "seq" / f"{chrom}.npy", mmap_mode="r")
        n_bins = y.shape[0]
        called = (seq[: n_bins * bs].reshape(n_bins, bs) < 4).mean(axis=1) > 0.5    # mostly ACGT, not N
        keep &= called
        for j, t in enumerate(tracks):
            v = y[keep, j]
            r = {"chrom": chrom, "track": t, "bins": int(keep.sum()), "mean": float(v.mean()),
                 "frac_zero": float((v == 0).mean()), "p99": float(np.percentile(v, 99)),
                 "max": float(v.max())}
            if t in peak_sets:
                pk = interval_mask(peak_sets[t], chrom, n_bins, bs)[keep]
                r["peak_bins"] = int(pk.sum())
                r["in_peak_mean"] = float(v[pk].mean()) if pk.any() else np.nan
                r["out_peak_mean"] = float(v[~pk].mean())
                r["frac_signal_in_peaks"] = float(v[pk].sum() / max(v.sum(), 1e-9))
            rows.append(r)
        ok = pool(keep.astype(np.float32), k) == 1.0          # pooled bins with no masked part
        pooled.append(np.log1p(pool(y, k)[ok]))
    per = pd.DataFrame(rows)
    agg = per.groupby("track", sort=False).agg(
        bins=("bins", "sum"), mean=("mean", "mean"), frac_zero=("frac_zero", "mean"), p99=("p99", "max"),
        max=("max", "max"),
        **({"peak_bins": ("peak_bins", "sum"), "in_peak_mean": ("in_peak_mean", "mean"),
            "out_peak_mean": ("out_peak_mean", "mean"), "frac_signal_in_peaks": ("frac_signal_in_peaks", "mean")}
           if "peak_bins" in per else {}))
    if "in_peak_mean" in agg:
        agg["peak_enrichment"] = agg.in_peak_mean / agg.out_peak_mean
    corr = pd.DataFrame(np.corrcoef(np.concatenate(pooled).T), index=tracks, columns=tracks)
    return agg.reset_index(), corr
