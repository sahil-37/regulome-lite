"""Homology mask for held-out chromosomes: bins in segmental duplications copied from a training chromosome.

A held-out chromosome is only held out if the model hasn't seen its sequence. Segmental duplications
(>= 1 kb, >= 90% identity; UCSC `genomicSuperDups`) put near-copies of some held-out regions on
training chromosomes, so the model may have memorized their signal. This module marks those bins
so evaluation can report Pearson with and without them. That measures the leakage on this model
instead of assuming a number for it.

    regulome homology --root data/k562_32bp --eval chr8,chr9 --train chr1,chr2,...
    -> <root>/homology/chr8.npy, chr9.npy   bool per bin, True = excluded

The mask is for evaluation only: training never reads it.
"""
from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SEGDUP_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/genomicSuperDups.txt.gz"
COLS = {1: "chrom", 2: "start", 3: "end", 7: "other_chrom", 26: "frac_match"}


def read_segdups(path: str | Path) -> pd.DataFrame:
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(fh, sep="\t", header=None, usecols=list(COLS), low_memory=False)
    return df.rename(columns=COLS)


def download_segdups(dest: str | Path) -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(SEGDUP_URL, tmp)
        tmp.rename(dest)
    return dest


def exclude_mask(segdups: pd.DataFrame, chrom: str, n_bins: int, bin_size: int, train_chroms: list[str],
                 min_identity: float = 0.0) -> np.ndarray:
    """True for bins of `chrom` that overlap a duplication whose other copy is on a training chromosome."""
    sd = segdups[(segdups.chrom == chrom) & segdups.other_chrom.isin(train_chroms)
                 & (segdups.frac_match >= min_identity)]
    mask = np.zeros(n_bins, dtype=bool)
    for s, e in zip(sd.start.to_numpy(), sd.end.to_numpy(), strict=True):
        mask[s // bin_size:min(-(-e // bin_size), n_bins)] = True
    return mask


def build(root: str | Path, eval_chroms: list[str], train_chroms: list[str], segdups_path: str | Path,
          out: str = "homology", log=print) -> dict[str, float]:
    """Write <root>/<out>/<chrom>.npy for each evaluation chromosome; returns the excluded fraction per chrom."""
    root = Path(root)
    bin_size = json.loads((root / "meta.json").read_text())["bin_size"]    # no torch: runs in the data image
    sd = read_segdups(segdups_path)
    (root / out).mkdir(parents=True, exist_ok=True)
    frac = {}
    for c in eval_chroms:
        n = len(np.load(root / "mask" / f"{c}.npy", mmap_mode="r"))
        m = exclude_mask(sd, c, n, bin_size, train_chroms)
        np.save(root / out / f"{c}.npy", m)
        frac[c] = float(m.mean())
        log(f"{c}: {m.sum():,} of {n:,} bins ({m.mean():.2%}) duplicated from training chromosomes")
    return frac


def load_exclude(path: str | Path, chroms: list[str], root: str | Path | None = None) -> dict[str, np.ndarray]:
    """{chrom: bool[n_bins]} for `chroms`. A relative `path` is resolved against the dataset `root`,
    so the config still works after Modal copies the dataset to local disk."""
    p = Path(path)
    if not p.is_absolute() and root is not None:
        p = Path(root) / p
    return {c: np.load(p / f"{c}.npy") for c in chroms}
