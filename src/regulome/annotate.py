"""Annotations the platform can compute for any variant: the same code builds the training table and
serves the workbench, so the combiner never sees a feature at fit time that it can't get at run time.

    ann = Annotator(genome="data/genome", resources="data/annotations")
    feats = ann.annotate(variants)      # variants: chrom, pos (1-based); adds the columns below

    repeat_frac   fraction of soft-masked bases (RepeatMasker / TRF) within +-50 bp
    umap_k100     mean k100 Umap mappability within +-50 bp (1 = reads map uniquely); NaN if unavailable
    tss_dist      bp to the nearest RefSeq curated transcription start site
    segdup        inside a segmental duplication (UCSC genomicSuperDups) whose other copy is on another
                  chromosome: a sequence model may have seen a near-copy of the window in training

Mappability comes from an 865 MB bigWig; `umap` may be a local path or the UCSC URL (read remotely,
block by block). Without it the column is NaN and trust labels treat mappability as unknown.

The formulas match `modal_app/data.py::annotate_variants`, which annotated the MPRA table on Modal;
`tests/test_annotate.py` checks them on a synthetic genome.
"""
from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

UMAP_URL = "https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/k100.Umap.MultiTrackMappability.bw"
REFSEQ_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/ncbiRefSeqCurated.txt.gz"
SEGDUP_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/genomicSuperDups.txt.gz"
FLANK = 50
COLUMNS = ["repeat_frac", "umap_k100", "tss_dist", "segdup"]


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest.with_suffix(".part"))
        dest.with_suffix(".part").rename(dest)
    return dest


def read_tss(path: str | Path) -> dict[str, np.ndarray]:
    with gzip.open(path, "rt") as fh:
        tx = pd.read_csv(fh, sep="\t", header=None, usecols=[2, 3, 4, 5], names=["chrom", "strand", "s", "e"])
    return {c: np.sort(np.where(g.strand == "+", g.s, g.e).astype(np.int64)) for c, g in tx.groupby("chrom")}


def read_segdups(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """chrom -> (starts, running max of ends), for duplications whose other copy is on another chromosome."""
    with gzip.open(path, "rt") as fh:
        sd = pd.read_csv(fh, sep="\t", header=None, usecols=[1, 2, 3, 7], names=["chrom", "s", "e", "other"])
    sd = sd[sd.chrom != sd.other].sort_values(["chrom", "s"])
    return {c: (g.s.to_numpy(), np.maximum.accumulate(g.e.to_numpy())) for c, g in sd.groupby("chrom")}


def nearest(sorted_pos: np.ndarray, q: np.ndarray) -> np.ndarray:
    if len(sorted_pos) == 0:
        return np.full(len(q), np.iinfo(np.int64).max)
    i = np.searchsorted(sorted_pos, q)
    lo = sorted_pos[np.clip(i - 1, 0, len(sorted_pos) - 1)]
    hi = sorted_pos[np.clip(i, 0, len(sorted_pos) - 1)]
    return np.minimum(np.abs(q - lo), np.abs(q - hi))


def inside(intervals: tuple[np.ndarray, np.ndarray] | None, q0: np.ndarray) -> np.ndarray:
    """0-based positions q0 inside any [start, end) of sorted intervals."""
    if intervals is None:
        return np.zeros(len(q0), bool)
    s, e = intervals
    i = np.searchsorted(s, q0, side="right") - 1
    return (i >= 0) & (e[np.clip(i, 0, None)] > q0)


class Annotator:
    def __init__(self, genome, resources: str | Path = "data/annotations", umap: str | None = UMAP_URL,
                 download: bool = True):
        from regulome.genome import Genome
        self.genome = genome if hasattr(genome, "lengths") else Genome(genome if isinstance(genome, list | tuple)
                                                                         else [genome], upper=False)
        r = Path(resources)
        get = _download if download else (lambda u, p: p)
        self.tss = read_tss(get(REFSEQ_URL, r / "ncbiRefSeqCurated.txt.gz"))
        self.segdups = read_segdups(get(SEGDUP_URL, r / "genomicSuperDups.txt.gz"))
        self.umap_src = umap
        self._bw = None

    def _umap(self):
        if self._bw is None and self.umap_src:
            import pyBigWig
            try:
                self._bw = pyBigWig.open(str(self.umap_src))
            except (RuntimeError, OSError):
                self.umap_src = None
        return self._bw

    def annotate(self, variants: pd.DataFrame, flank: int = FLANK) -> pd.DataFrame:
        d = variants.copy()
        rep = np.full(len(d), np.nan)
        for i, (c, p) in enumerate(zip(d.chrom, d.pos, strict=True)):
            if c in self.genome:
                s = str(self.genome[c][max(p - 1 - flank, 0):p + flank])
                rep[i] = sum(ch.islower() for ch in s) / (2 * flank + 1)
        d["repeat_frac"] = rep
        bw = self._umap()
        if bw is not None:
            d["umap_k100"] = [float(np.nan_to_num(bw.stats(c, int(p) - 1 - flank, int(p) + flank, type="mean")[0]
                                                  or 0.0)) for c, p in zip(d.chrom, d.pos, strict=True)]
        else:
            d["umap_k100"] = np.nan
        tss = np.zeros(len(d), np.int64)
        seg = np.zeros(len(d), bool)
        for c, idx in d.groupby("chrom").indices.items():
            q = d.pos.to_numpy()[idx].astype(np.int64)
            tss[idx] = nearest(self.tss.get(c, np.zeros(0, np.int64)), q)
            seg[idx] = inside(self.segdups.get(c), q - 1)
        d["tss_dist"], d["segdup"] = tss, seg
        return d
