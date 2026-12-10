"""Model bundles: the unit the inference side serves and the retraining loop promotes.

A bundle is a directory:

    bundles/k562-base/
        bundle.json         what it is, how it was evaluated, and what it may be used for
        seed0.pt seed1.pt   checkpoints (best.pt of each training seed)

    b = Bundle.load("bundles/k562-base")
    loc = b.predict_locus(genome="hg38.fa", chrom="chr8", start=127_735_434)     # mean and spread per track
    b.export(loc, "myc.bw")                                                      # bigWig per track
    tab = b.score_variants(read_vcf("my.vcf"), genome="hg38.fa")

Rules the code enforces, from what this repo measured:

- **Variant scoring needs a sequence-only bundle.** A DNA + ATAC model reads ATAC measured on the
  reference genome, so it can't know what the alternate allele does to accessibility.
- **Seed spread is reported but not used to rank or tier variants.** On the chr9 MPRA test, keeping the
  variants the seeds agreed on lowered emVar precision below a random filter (README, stage 4). Tiers
  come from the size of the predicted effect, with thresholds and emVar rates measured on chr8.
- **Units:** the model predicts each track divided by its training mean; outputs are multiplied back,
  so they are in the units of the ENCODE bigWig it was trained on (fold change over control for ChIP,
  read-depth normalized signal for DNase and ATAC) and can be laid next to those tracks.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from regulome.dataset import encode_sequence

SEED_SPREAD_NOTE = ("Spread across seeds is shown for information only. On the chr9 MPRA test it did not "
                    "help rank variants and filtering on it lowered precision (README, stage 4).")


@dataclass
class Bundle:
    root: Path
    meta: dict
    models: list = field(default_factory=list)
    scales: list = field(default_factory=list)            # per checkpoint: training track means
    device: str = "cpu"

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, root, device: str = "auto") -> Bundle:
        from regulome.train import load_checkpoint, pick_device
        root = Path(root)
        meta = json.loads((root / "bundle.json").read_text())
        dev = pick_device(device)
        b = cls(root, meta, device=dev)
        for c in meta["checkpoints"]:
            m, ck = load_checkpoint(root / c, dev)
            b.models.append(m)
            names = ck.get("all_tracks") or ck["tracks"]
            scale = np.asarray(ck["scale"], dtype=np.float32)
            b.scales.append(scale[[names.index(t) for t in ck["tracks"]]] if len(scale) == len(names) else scale)
        return b

    @property
    def kind(self) -> str:
        return self.meta.get("kind", "sequence")

    @property
    def tracks(self) -> list[str]:
        return self.meta["tracks"]

    @property
    def seq_len(self) -> int:
        return self.models[0].seq_len

    @property
    def bin_size(self) -> int:
        return self.models[0].bin_size

    @property
    def crop(self) -> int:
        return self.models[0].crop

    # ------------------------------------------------------------------ sequence and aux input
    def window(self, genome, chrom: str, start: int) -> np.ndarray:
        """Base codes for [start, start + seq_len); positions off the chromosome are N."""
        fa = _fasta(genome)
        n = len(fa[chrom])
        lo, hi = max(start, 0), min(start + self.seq_len, n)
        codes = np.full(self.seq_len, 4, dtype=np.uint8)
        if hi > lo:
            codes[lo - start:hi - start] = encode_sequence(str(fa[chrom][lo:hi]))
        return codes

    def aux_input(self, atac, chrom: str, start: int) -> np.ndarray:
        """[win_bins, 1] ATAC over the window divided by the sample's own mean, as in training.

        Preset (a dataset directory with targets/<chrom>.npy and meta.json): the mean over the bundle's
        training chromosomes, unmasked bins, exactly what training and the cross-cell evaluation used.
        bigWig: the genome-wide mean from the file header, a close stand-in (it includes blacklisted bins)."""
        from regulome.windows import track_scale
        nb = self.seq_len // self.bin_size
        remote = str(atac).startswith(("http://", "https://"))
        if not remote and Path(atac).is_dir():
            atac = Path(atac)
            names = json.loads((atac / "meta.json").read_text())["tracks"]
            col = names.index((self.meta.get("aux") or ["atac"])[0])
            have = [c for c in self.meta.get("split", {}).get("train", []) if (atac / "targets" / f"{c}.npy").exists()]
            mean = float(track_scale(atac, have or [chrom])[col])
            arr = np.load(atac / "targets" / f"{chrom}.npy", mmap_mode="r")
            b0 = start // self.bin_size
            out = np.zeros(nb, np.float32)
            lo, hi = max(b0, 0), min(b0 + nb, len(arr))
            if hi > lo:
                out[lo - b0:hi - b0] = np.asarray(arr[lo:hi, col], dtype=np.float32)
            return (np.nan_to_num(out) / mean)[:, None]
        import pyBigWig
        bw = pyBigWig.open(str(atac))
        try:
            h = bw.header()
            mean = h["sumData"] / sum(bw.chroms().values())            # mean over the whole genome
            end = min(start + self.seq_len, bw.chroms(chrom))
            v = np.zeros(self.seq_len, np.float32)
            if end > max(start, 0):
                v[max(start, 0) - start:end - start] = np.nan_to_num(bw.values(chrom, max(start, 0), end,
                                                                               numpy=True))
            return (v.reshape(nb, self.bin_size).mean(1) / mean)[:, None]
        finally:
            bw.close()

    # ------------------------------------------------------------------ prediction
    def predict_codes(self, codes: np.ndarray, aux: np.ndarray | None = None) -> np.ndarray:
        """[seeds, out_bins, tracks] in training-bigWig units, each seed averaged over both strands."""
        import torch
        if self.kind == "dna+atac" and aux is None:
            raise ValueError("this bundle needs an ATAC input (preset or bigWig)")
        x = torch.from_numpy(codes[None].astype(np.uint8))
        xr = torch.where(x < 4, 3 - x, x).flip(-1)
        a = ar = None
        if aux is not None:
            a = torch.from_numpy(np.ascontiguousarray(aux[None], dtype=np.float32))
            ar = a.flip(1)
        out = []
        with torch.no_grad():
            for m, scale in zip(self.models, self.scales, strict=True):
                f = m(x.to(self.device), a.to(self.device) if a is not None else None)
                r = m(xr.to(self.device), ar.to(self.device) if ar is not None else None).flip(1)
                out.append(((f + r) / 2)[0].float().cpu().numpy() * scale)
        return np.stack(out)

    def predict_locus(self, genome=None, chrom: str | None = None, start: int | None = None,
                      sequence: str | None = None, atac=None) -> dict:
        """Predictions for one window: from the genome at chrom:start, or from a raw sequence."""
        if sequence is not None:
            codes = encode_sequence(sequence.strip().upper())
            if len(codes) != self.seq_len:
                raise ValueError(f"sequence must be {self.seq_len:,} bp, got {len(codes):,}")
            chrom, start = chrom or "input", start or 0
        else:
            codes = self.window(genome, chrom, int(start))
        aux = self.aux_input(atac, chrom, int(start)) if atac is not None else None
        per_seed = self.predict_codes(codes, aux)
        out_start = int(start) + self.crop * self.bin_size
        res = {"bundle": self.meta["name"], "chrom": chrom, "start": out_start,
               "end": out_start + per_seed.shape[1] * self.bin_size, "bin_size": self.bin_size,
               "tracks": self.tracks, "seeds": len(self.models), "mean": per_seed.mean(0),
               "units": "training bigWig units"}
        if len(self.models) >= 2:
            res["std"] = per_seed.std(0, ddof=1)
            res["note"] = "std is the spread across training seeds, not a calibrated error bar"
        return res

    @staticmethod
    def export(res: dict, path, which: str = "mean") -> list[Path]:
        """bigWig (one file per track, `<stem>.<track>.bw`) or .npy (all tracks) of a locus prediction."""
        path = Path(path)
        arr = res[which]
        if path.suffix == ".npy":
            np.save(path, arr)
            return [path]
        import pyBigWig
        outs = []
        for t, name in enumerate(res["tracks"]):
            p = path.with_name(f"{path.stem}.{name}{'.' + which if which != 'mean' else ''}.bw")
            bw = pyBigWig.open(str(p), "w")
            bw.addHeader([(res["chrom"], res["end"] + 1)])
            starts = np.arange(res["start"], res["end"], res["bin_size"], dtype=np.int64)
            bw.addEntries([res["chrom"]] * len(starts), starts.tolist(), ends=(starts + res["bin_size"]).tolist(),
                          values=arr[:, t].astype(float).tolist())
            bw.close()
            outs.append(p)
        return outs

    # ------------------------------------------------------------------ variants
    def score_variants(self, variants: pd.DataFrame, genome, radius: int = 128, batch: int = 32) -> pd.DataFrame:
        """Per variant: effect per track (sum of log1p alt - log1p ref within +-radius bp, both strands,
        per seed), seed mean `mu_<track>` and spread `sd_<track>`, the track with the largest |mu|, and an
        effect tier from the bundle's chr8 thresholds."""
        from regulome.variants import CODE, score
        if self.kind != "sequence":
            raise ValueError("variant scoring needs a sequence-only bundle: a DNA + ATAC model reads ATAC "
                             "measured on the reference allele, so it can't score the alternate one")
        fa = _fasta(genome)
        v = variants.reset_index(drop=True).copy()
        deltas = np.full((len(self.models), len(v), len(self.tracks)), np.nan, np.float32)
        v["ref_matches_genome"] = False
        for chrom, idx in v.groupby("chrom").groups.items():
            idx = np.asarray(idx)
            if chrom not in fa.keys():
                continue
            seq = encode_sequence(str(fa[chrom][:]))
            sub = v.loc[idx]
            p0 = sub.pos.to_numpy() - 1
            inside = (p0 >= 0) & (p0 < len(seq))
            ok = inside & (seq[np.clip(p0, 0, len(seq) - 1)] == sub.ref.map(CODE).to_numpy())
            v.loc[idx, "ref_matches_genome"] = ok
            good = idx[ok]
            if not len(good):
                continue
            g = v.loc[good]
            for s, m in enumerate(self.models):
                deltas[s, good] = score(m, seq, g.pos.to_numpy(), g.ref.map(CODE).to_numpy(),
                                        g.alt.map(CODE).to_numpy(), radius=radius, batch=batch,
                                        device=self.device, precision="fp32")
        with warnings.catch_warnings():                              # variants not scored stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(deltas, 0)
            sd = np.nanstd(deltas, 0, ddof=1) if len(self.models) >= 2 else None
        for t, name in enumerate(self.tracks):
            v[f"mu_{name}"] = mu[:, t]
            if len(self.models) >= 2:
                v[f"sd_{name}"] = sd[:, t]
        j = np.nan_to_num(np.abs(mu), nan=-1).argmax(1)
        v["top_track"] = [self.tracks[k] for k in j]
        v["top_effect"] = mu[np.arange(len(v)), j]
        tiers = self.meta.get("variant_tiers")
        if tiers:
            a = np.abs(v[f"mu_{tiers['track']}"].to_numpy())
            v["tier"] = np.where(np.isnan(a), "not scored", np.where(a >= tiers["high"], "high",
                                 np.where(a >= tiers["review"], "review", "low")))
        v.loc[~v.ref_matches_genome.astype(bool), "tier"] = "ref allele not in genome"
        return v


# ---------------------------------------------------------------------- inputs
def _fasta(genome):
    """A path is opened with pyfaidx; anything else is taken to be an open Fasta-like mapping."""
    if not isinstance(genome, str | Path):
        return genome
    from pyfaidx import Fasta
    return Fasta(str(genome), as_raw=True, sequence_always_upper=True)


def read_vcf(path_or_text) -> pd.DataFrame:
    """SNVs from a VCF (path or text); multi-allelic records are split, indels skipped."""
    p = Path(path_or_text) if isinstance(path_or_text, str | Path) and "\n" not in str(path_or_text) else None
    text = p.read_text() if p is not None and p.exists() else str(path_or_text)
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t") if "\t" in line else line.split()
        chrom, pos, vid, ref = f[0], int(f[1]), (f[2] if len(f) > 2 else "."), f[3].upper()
        for alt in f[4].upper().split(","):
            if len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT" and ref != alt:
                rows.append({"chrom": chrom if chrom.startswith("chr") else f"chr{chrom}", "pos": pos,
                             "id": vid if vid != "." else f"{chrom}:{pos}{ref}>{alt}", "ref": ref, "alt": alt})
    return pd.DataFrame(rows, columns=["chrom", "pos", "id", "ref", "alt"])


def parse_variant(s: str) -> dict:
    """'chr8:127736200 G>A' -> one row."""
    loc, change = s.replace(",", "").split()
    chrom, pos = loc.split(":")
    ref, alt = change.upper().split(">")
    return {"chrom": chrom, "pos": int(pos), "id": f"{chrom}:{pos}{ref}>{alt}", "ref": ref, "alt": alt}


# ---------------------------------------------------------------------- building bundles
def variant_tiers(table, npz, track: str = "dnase", chroms=("chr8",), cell_type: str = "K562") -> dict:
    """|mu| thresholds for the high (top 5%) and review (top 20%) tiers on the chr8 (development) MPRA
    variants, with the emVar rate measured in each tier, so a tier means something concrete."""
    from regulome.uq_eval import load_scored
    d = load_scored(table, npz, cell_type, list(chroms), track)
    a = np.abs(d.mu.to_numpy())
    high, review = float(np.quantile(a, 0.95)), float(np.quantile(a, 0.80))
    tier = np.where(a >= high, "high", np.where(a >= review, "review", "low"))
    rate = {t: float(d.emVar.to_numpy()[tier == t].mean()) for t in ("high", "review", "low")}
    return {"track": track, "high": high, "review": review, "measured_on": f"{cell_type} MPRA, {','.join(chroms)}",
            "n": int(len(d)), "emvar_rate": rate, "emvar_base_rate": float(d.emVar.mean())}



def validate_tiers(table, npz, tiers: dict, sets=(("K562", "chr8"), ("K562", "chr9"), ("HEPG2", "chr8"),
                                                    ("HEPG2", "chr9")), n_boot: int = 1000, seed: int = 0) -> dict:
    """emVar rate per tier with the thresholds held fixed, per (cell type, chromosome): chr9 is the
    held-out test, HepG2 a cell-type shift. 95% CIs resample GWAS loci (nearby variants together)."""
    from regulome.uq_eval import load_scored
    out = {}
    for cell, chrom in sets:
        d = load_scored(table, npz, cell, [chrom], tiers["track"])
        a, y = np.abs(d.mu.to_numpy()), d.emVar.to_numpy()
        tier = np.where(a >= tiers["high"], "high", np.where(a >= tiers["review"], "review", "low"))
        loc = d.locus_id.to_numpy()
        groups = [np.flatnonzero(loc == g) for g in np.unique(loc)]
        rng = np.random.default_rng(seed)
        boot = {k: [] for k in ("high", "review", "low")}
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            for k in boot:
                m = tier[idx] == k
                boot[k].append(y[idx][m].mean() if m.any() else np.nan)
        out[f"{cell} {chrom}"] = {"n": int(len(d)), "base": float(y.mean()), **{
            k: {"n": int((tier == k).sum()), "emvar_rate": float(y[tier == k].mean()),
                "ci": [float(np.nanquantile(boot[k], .025)), float(np.nanquantile(boot[k], .975))]} for k in boot}}
    return out


def write_bundle(root, name: str, checkpoints: list, kind: str, description: str, evaluation: dict | None = None,
                 tiers: dict | None = None, extra: dict | None = None) -> Path:
    """Write bundle.json next to checkpoints already copied into `root` (seed0.pt, seed1.pt, ...)."""
    import torch
    root = Path(root)
    ck = torch.load(root / checkpoints[0], map_location="cpu", weights_only=False)
    dc = ck["config"]["data"]
    meta = {"name": name, "kind": kind, "description": description, "checkpoints": list(checkpoints),
            "tracks": ck["tracks"], "aux": ck.get("aux") or [], "seq_len": dc["seq_len"],
            "bin_size": ck["bin_size"], "split": {"train": dc["train"], "valid": dc["valid"]},
            "evaluation": evaluation or {}, "notes": [SEED_SPREAD_NOTE] if len(checkpoints) > 1 else []}
    if tiers:
        meta["variant_tiers"] = tiers
    meta |= extra or {}
    (root / "bundle.json").write_text(json.dumps(meta, indent=1))
    return root / "bundle.json"
