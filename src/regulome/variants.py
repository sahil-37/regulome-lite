"""Variant effects from an ensemble of sequence models, scored against a measured MPRA.

Ground truth: Siraj et al. (bioRxiv 2024.05.05.592437; data: Zenodo 15297965, `core_mpra.txt.gz`), an
MPRA of fine-mapped GWAS/eQTL variants in five cell types including K562 and HepG2. Per variant and
cell type: `log2Skew` (allele2 vs allele1 reporter activity), `emVar` (significant allelic effect) and
`active` (the element drives expression at all).

Scoring, per model i (one seed of an ensemble):
    window of seq_len bp centered on the variant, ref and alt allele, forward and reverse complement
    delta_i[track] = sum over output bins within +-`radius` bp of the variant of
                     log1p(pred_alt) - log1p(pred_ref), averaged over the two strands
Then mu = mean_i delta_i and var = var_i delta_i (ddof=1). The variance is taken over per-seed deltas:
ref and alt share all flanking sequence, so each seed's baseline error cancels inside its own delta,
and var measures disagreement about the mutation's effect, not about the region's signal.

Only variants on held-out chromosomes are scored (`assert_held_out`).
"""
from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CHAIN_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"
ANNOT = ["promoter", "DHS", "CRE", "conserved", "coding", "UTR5", "UTR3", "intron", "footprints"]
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


# ---------------------------------------------------------------- the MPRA table

def load_siraj(core_path: str | Path, chroms: list[str], cell_types=("K562", "HEPG2")) -> pd.DataFrame:
    """One row per (variant, cell type), SNVs only, hg19 coordinates as published (`pos19`, 1-based).

    The table repeats a variant once per trait / credible-set type; those rows share the measurement.
    When a variant was measured in more than one library, the one with the smallest skew SE is kept.
    """
    cols = ["chromosome", "variant", "cohort", "cell_type", "library", "position", "variant_hg38", "allele1",
            "allele2", "region", "log2Skew", "Skew_SE", "Skew_logPadj", "A_log2FC", "B_log2FC", "active",
            "emVar", *ANNOT]
    d = pd.read_csv(core_path, sep="\t", usecols=cols, low_memory=False)
    d = d[d.chromosome.isin(chroms) & d.cell_type.isin(cell_types)]
    d = d[(d.allele1.str.len() == 1) & (d.allele2.str.len() == 1) & d.allele1.isin(list(CODE))
          & d.allele2.isin(list(CODE)) & d.log2Skew.notna()]
    d = d.sort_values("Skew_SE").drop_duplicates(["variant", "cell_type"])
    d = d.rename(columns={"chromosome": "chrom", "position": "pos19", "allele1": "ref", "allele2": "alt",
                          "region": "locus"})
    d["active"] = d.active.astype(str).str.upper().eq("TRUE")
    d["emVar"] = d.emVar.astype(str).str.upper().eq("TRUE")
    d["locus"] = d.locus.fillna(d.variant)
    return d.reset_index(drop=True)


def lift_to_hg38(d: pd.DataFrame, chain: str | Path) -> pd.DataFrame:
    """Adds `pos` (hg38, 1-based). GTEx rows carry hg38 already (`variant_hg38`); the rest are lifted.
    Rows that don't lift, or lift to another chromosome, are dropped."""
    from pyliftover import LiftOver
    lo = LiftOver(str(chain))
    pos = []
    for chrom, p19, v38 in zip(d.chrom, d.pos19, d.variant_hg38, strict=True):
        if isinstance(v38, str) and v38.count(":") >= 1:
            c, p = v38.split(":")[:2]
            pos.append(int(p) if c.replace("chr", "") == chrom.replace("chr", "") else -1)
            continue
        hit = lo.convert_coordinate(chrom, int(p19) - 1)
        pos.append(hit[0][1] + 1 if hit and hit[0][0] == chrom else -1)
    out = d.assign(pos=pos)
    return out[out.pos > 0].reset_index(drop=True)


def download(url: str, dest: str | Path) -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest.with_suffix(".part"))
        dest.with_suffix(".part").rename(dest)
    return dest


def assert_held_out(chroms, train_chroms) -> None:
    leaked = sorted(set(chroms) & set(train_chroms))
    if leaked:
        raise ValueError(f"variants on training chromosomes {leaked}: their windows were seen in training")


# ---------------------------------------------------------------- scoring

def _windows(seq: np.ndarray, pos0: np.ndarray, seq_len: int) -> np.ndarray:
    """[n, seq_len] base codes centered on 0-based positions; off-chromosome positions are N (4)."""
    half = seq_len // 2
    idx = pos0[:, None] - half + np.arange(seq_len)[None, :]
    ok = (idx >= 0) & (idx < len(seq))
    out = np.full(idx.shape, 4, dtype=np.uint8)
    out[ok] = seq[idx[ok]]
    return out


def _rc(codes):
    import torch
    return torch.where(codes < 4, 3 - codes, codes).flip(-1)


def check_alleles(seq: np.ndarray, d: pd.DataFrame) -> pd.DataFrame:
    """Keep variants whose `ref` matches the genome; when `alt` matches instead, swap the alleles and
    negate the measured skew (so the label still means alt vs ref). Adds `ref_ok` bookkeeping."""
    base = seq[d.pos.to_numpy() - 1]
    r = d.ref.map(CODE).to_numpy()
    a = d.alt.map(CODE).to_numpy()
    swap = (base == a) & (base != r)
    d = d.assign(swapped=swap)
    d.loc[swap, ["ref", "alt"]] = d.loc[swap, ["alt", "ref"]].to_numpy()
    d.loc[swap, "log2Skew"] = -d.loc[swap, "log2Skew"]
    keep = (base == r) | swap
    return d[keep].reset_index(drop=True)


def score(model, seq: np.ndarray, pos: np.ndarray, ref: np.ndarray, alt: np.ndarray, radius: int = 128,
          batch: int = 64, device="cpu", precision="auto") -> np.ndarray:
    """delta [n, tracks]: strand-averaged sum of log1p(alt) - log1p(ref) over bins within +-radius bp."""
    import torch

    from regulome.train import autocast
    with torch.no_grad():
        return _score(model, seq, pos, ref, alt, radius, batch, device, precision, torch, autocast)


def _score(model, seq, pos, ref, alt, radius, batch, device, precision, torch, autocast):
    L, bs, crop = model.seq_len, model.bin_size, model.crop
    c = L // 2                                                   # variant index inside the window
    lo, hi = (c - radius) // bs - crop, (c + radius) // bs - crop
    if lo < 0 or hi >= model.out_bins:
        raise ValueError("radius reaches outside the predicted bins")
    out = []
    model.eval()
    for s in range(0, len(pos), batch):
        w = torch.from_numpy(_windows(seq, pos[s:s + batch] - 1, L))
        wr, wa = w.clone(), w.clone()
        wr[:, c] = torch.from_numpy(ref[s:s + batch].astype(np.uint8))
        wa[:, c] = torch.from_numpy(alt[s:s + batch].astype(np.uint8))
        x = torch.cat([wr, wa, _rc(wr), _rc(wa)]).to(device)
        with autocast(torch.device(device) if isinstance(device, str) else device, precision):
            p = model(x).float()
        p = torch.log1p(p)
        n = len(wr)
        fwd = p[:n], p[n:2 * n]
        rev = p[2 * n:3 * n].flip(1), p[3 * n:].flip(1)          # back to forward bin order
        d_f = (fwd[1] - fwd[0])[:, lo:hi + 1].sum(1)
        d_r = (rev[1] - rev[0])[:, lo:hi + 1].sum(1)
        out.append(((d_f + d_r) / 2).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def ensemble_stats(deltas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """deltas [seeds, n, tracks] -> (mu, var) over seeds, per variant and track."""
    return deltas.mean(0), deltas.var(0, ddof=1)


def write_gz_tsv(d: pd.DataFrame, path: str | Path) -> None:
    with gzip.open(path, "wt") as fh:
        d.to_csv(fh, sep="\t", index=False)


CTCF_MOTIF = "TGGCCACCAGGGGGCGCTA"      # JASPAR MA0139.1 consensus


def motif_insertion(model, seq: np.ndarray, starts: np.ndarray, motif: str = CTCF_MOTIF, radius: int = 128,
                    seed: int = 0, device="cpu") -> dict:
    """Sanity check for the scorer: insert `motif` (and, as a control, a shuffle of it) at the center of
    windows starting at `starts`; return the mean change per track in the same +-radius bins `score` uses."""
    import torch

    from regulome.train import autocast
    L, bs, crop = model.seq_len, model.bin_size, model.crop
    c = L // 2
    lo, hi = (c - radius) // bs - crop, (c + radius) // bs - crop
    rng = np.random.default_rng(seed)
    m = np.array([CODE[b] for b in motif], dtype=np.uint8)
    shuf = rng.permutation(m)
    w = _windows(seq, starts + L // 2, L)
    variants = []
    for ins in (m, shuf):
        x = w.copy()
        x[:, c - len(ins) // 2:c - len(ins) // 2 + len(ins)] = ins
        variants.append(x)
    out = []
    model.eval()
    with torch.no_grad():
        for x in (w, *variants):
            t = torch.from_numpy(x).to(device)
            with autocast(torch.device(device) if isinstance(device, str) else device, "auto"):
                p = torch.log1p(model(t).float())[:, lo:hi + 1].sum(1)
            out.append(p.cpu().numpy())
    base, motif_p, shuf_p = out
    return {"motif": (motif_p - base).mean(0), "shuffled": (shuf_p - base).mean(0)}
