"""Build the on-disk training dataset: per-chromosome numpy arrays, memory-mappable.

    <out>/meta.json               tracks, bin size, chromosome lengths, split, provenance
    <out>/seq/<chrom>.npy         uint8 base codes (A0 C1 G2 T3 N4), one per bp
    <out>/targets/<chrom>.npy     float16 [n_bins, n_tracks], mean signal per bin (missing -> 0)
    <out>/mask/<chrom>.npy        bool [n_bins], True where the bin overlaps the ENCODE blacklist
    <out>/peaks/<track>.bed.gz    the experiment's peak calls (for evaluation)

Signals come from local bigWigs (`raw_dir/<accession>.bigWig`) or straight from ENCODE over HTTP
range requests, so a small slice can be built without downloading multi-GB files.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
from pyfaidx import Fasta

from regulome import fetch

CODES = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate(b"ACGT"):
    CODES[b] = i
    CODES[ord(chr(b).lower())] = i            # soft-masked (lower-case) bases are still bases


def encode_sequence(seq: str | bytes) -> np.ndarray:
    raw = seq.encode() if isinstance(seq, str) else seq
    return CODES[np.frombuffer(raw, dtype=np.uint8)]


def one_hot(codes: np.ndarray) -> np.ndarray:
    """uint8 codes [L] -> float32 [L, 4]; N is all-zero."""
    out = np.zeros((codes.shape[0], 4), dtype=np.float32)
    ok = codes < 4
    out[np.nonzero(ok)[0], codes[ok]] = 1.0
    return out


def bin_bigwig(src: str, chrom: str, n_bins: int, bin_size: int, chunk_bins: int = 1 << 17) -> np.ndarray:
    """Mean signal per bin over [0, n_bins * bin_size); bases without data count as 0."""
    out = np.zeros(n_bins, dtype=np.float32)
    bw = pyBigWig.open(src)
    try:
        if chrom not in bw.chroms():
            return out
        end_max = min(n_bins * bin_size, bw.chroms(chrom))
        for b0 in range(0, n_bins, chunk_bins):
            s = b0 * bin_size
            e = min((b0 + chunk_bins) * bin_size, end_max)
            if e <= s:
                break
            v = np.nan_to_num(bw.values(chrom, s, e, numpy=True), nan=0.0)
            nb = (e - s) // bin_size
            out[b0:b0 + nb] = v[:nb * bin_size].reshape(nb, bin_size).mean(axis=1)
    finally:
        bw.close()
    return out


def read_bed(path: str | Path) -> pd.DataFrame:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        df = pd.read_csv(fh, sep="\t", header=None, usecols=[0, 1, 2], comment="#")
    df.columns = ["chrom", "start", "end"]
    return df


def interval_mask(bed: pd.DataFrame, chrom: str, n_bins: int, bin_size: int) -> np.ndarray:
    """True for every bin overlapping an interval on `chrom`."""
    m = np.zeros(n_bins + 1, dtype=np.int32)
    sub = bed[bed.chrom == chrom]
    s = np.clip(sub.start.to_numpy() // bin_size, 0, n_bins)
    e = np.clip((sub.end.to_numpy() - 1) // bin_size + 1, 0, n_bins)
    np.add.at(m, s, 1)
    np.add.at(m, e, -1)
    return np.cumsum(m)[:n_bins] > 0


def _signal_sources(manifest: pd.DataFrame, raw_dir: Path | None) -> list[tuple[str, str]]:
    sig = manifest[manifest.role == "signal"]
    out = []
    for r in sig.itertuples():
        if raw_dir is not None:
            p = Path(raw_dir) / f"{r.accession}.bigWig"
            if not p.exists():
                raise FileNotFoundError(f"{p} (run the download step first)")
            out.append((r.track, str(p)))
        else:
            out.append((r.track, fetch.resolve(r.url)))
    return out


def prepare(manifest: pd.DataFrame, out: Path, raw_dir: Path | None = None) -> pd.DataFrame:
    """Create the layout and fetch the small bed files; returns the blacklist intervals."""
    out = Path(out)
    for d in ("seq", "targets", "mask", "peaks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    ref = manifest[(manifest.role == "reference") & (manifest.track == "blacklist")]
    bl_path = _get(next(ref.itertuples()), out / "peaks" / "blacklist.bed.gz", raw_dir) if len(ref) else None
    for r in manifest[manifest.role == "peaks"].itertuples():
        _get(r, out / "peaks" / f"{r.track}.bed.gz", raw_dir)
    return read_bed(bl_path) if bl_path else pd.DataFrame(columns=["chrom", "start", "end"])


def build_chrom(chrom: str, fasta: str, sources: list[tuple[str, str]], bin_size: int,
                blacklist: pd.DataFrame, out: Path) -> str:
    """Write seq/targets/mask arrays for one chromosome (independent of every other chromosome)."""
    out = Path(out)
    fa = Fasta(str(fasta), as_raw=True, sequence_always_upper=False)
    seq = encode_sequence(str(fa[chrom][:]))
    n_bins = len(seq) // bin_size
    tgt = np.stack([bin_bigwig(src, chrom, n_bins, bin_size) for _, src in sources], axis=1)
    np.save(out / "seq" / f"{chrom}.npy", seq)
    np.save(out / "targets" / f"{chrom}.npy", tgt.astype(np.float16))
    np.save(out / "mask" / f"{chrom}.npy", interval_mask(blacklist, chrom, n_bins, bin_size))
    return chrom


def write_meta(manifest: pd.DataFrame, fasta: Path, chroms: list[str], out: Path, bin_size: int,
               split: dict | None, source: str) -> dict:
    fa = Fasta(str(fasta))
    sig = manifest[manifest.role == "signal"]
    meta = {
        "tracks": list(sig.track),
        "bin_size": bin_size,
        "chroms": {c: len(fa[c]) for c in chroms},
        "split": split or {},
        "manifest_sha1": hashlib.sha1(manifest.to_csv(sep="\t", index=False).encode()).hexdigest(),
        "signal_files": dict(zip(sig.track, sig.accession, strict=True)),
        "source": source,
    }
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def build(manifest: pd.DataFrame, fasta: Path, chroms: list[str], out: Path, bin_size: int = 32,
          split: dict | None = None, raw_dir: Path | None = None, workers: int = 4,
          log=print) -> Path:
    """prepare -> build_chrom for each chromosome (in parallel processes) -> write_meta."""
    blacklist = prepare(manifest, out, raw_dir)
    sources = _signal_sources(manifest, raw_dir)
    Fasta(str(fasta))                                         # build the .fai once, before forking
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(build_chrom, c, str(fasta), sources, bin_size, blacklist, out) for c in chroms]
        for f in futs:
            log(f"  built {f.result()}")
    write_meta(manifest, fasta, chroms, out, bin_size, split, "local" if raw_dir else "remote")
    return Path(out)


def _get(row, dest: Path, raw_dir: Path | None) -> Path:
    """A small bed file (peaks, blacklist) at `dest`: copied from raw_dir if there, else downloaded."""
    if dest.exists():
        return dest
    if raw_dir is not None and (p := Path(raw_dir) / f"{row.accession}.bed.gz").exists():
        dest.write_bytes(p.read_bytes())
        return dest
    return fetch.download(row.url, dest, row.md5sum, row.file_size, log=lambda *_: None)


def load_meta(root: Path) -> dict:
    return json.loads((Path(root) / "meta.json").read_text())
