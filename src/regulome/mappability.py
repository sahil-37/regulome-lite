"""Mappability mask: bins where short reads can't be placed uniquely, so the measured signal is missing.

ENCODE's pipelines keep only uniquely mapped reads (high MAPQ). In a repeat that is identical across
the genome no read survives, and the bigWig reads 0 there. That 0 is missing data, not "no binding".
If those bins stay in the loss, the model is taught to predict nothing for sequence it can't see. Many
of the experiments here were sequenced with 36 bp reads (ENCODE audit "low read length"), so the mask
uses Umap k36 (Karimzadeh et al. 2018): the fraction of each base's 36-mers that are unique in hg38.

    regulome mappability --root data/k562_32bp --bigwig k36.Umap.MultiTrackMappability.bw
    -> <root>/mappability/<chrom>.npy   float16 mean Umap per bin (1 = every base uniquely mappable)

Training reads it through `data.mappability` (directory) and `data.min_mappability` (default 0.5):
bins below the threshold are dropped from the loss and from the metrics, like blacklisted bins.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

UMAP_K36_URL = "https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/k36.Umap.MultiTrackMappability.bw"


def download(dest: str | Path, url: str = UMAP_K36_URL) -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def build_chrom(root: str | Path, bigwig: str | Path, chrom: str, out: str = "mappability") -> float:
    """Write <root>/<out>/<chrom>.npy; returns the fraction of bins below 0.5."""
    from regulome.dataset import bin_bigwig  # pyBigWig: data image only
    root = Path(root)
    bin_size = json.loads((root / "meta.json").read_text())["bin_size"]
    n = len(np.load(root / "mask" / f"{chrom}.npy", mmap_mode="r"))
    m = bin_bigwig(str(bigwig), chrom, n, bin_size).astype(np.float16)
    (root / out).mkdir(parents=True, exist_ok=True)
    np.save(root / out / f"{chrom}.npy", m)
    return float((m < 0.5).mean())


def load_lowmap(path: str | Path, chroms: list[str], root: str | Path | None = None,
                min_mappability: float = 0.5) -> dict[str, np.ndarray]:
    """{chrom: bool[n_bins]}, True where mean mappability is below `min_mappability` (to be masked)."""
    p = Path(path)
    if not p.is_absolute() and root is not None:
        p = Path(root) / p
    return {c: np.load(p / f"{c}.npy") < min_mappability for c in chroms}
