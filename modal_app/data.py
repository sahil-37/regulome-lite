"""Full-genome dataset on Modal: download ENCODE files into a Volume, then build per chromosome.

    modal run modal_app/data.py                       # all chromosomes in configs/k562.yaml
    modal run modal_app/data.py --chroms chr21,chr22  # a cheap end-to-end check first
    modal volume ls regulome-data /k562_32bp

Nothing large touches the laptop: files go ENCODE (S3) -> Modal container -> Volume. Each step is
idempotent (downloads are MD5-checked and skipped when present), so a failed run can be re-run.

Volume layout:
    /raw/<accession>.{bigWig,bed.gz}     ENCODE files from manifests/<config>.tsv
    /genome/hg38.analysisSet.fa(.fai)    reference genome
    /<config>_<bin>bp/                   dataset (same layout as `regulome slice`, see dataset.py)
"""
from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOL = Path("/vol")

app = modal.App("regulome-data")
volume = modal.Volume.from_name("regulome-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "libcurl4-openssl-dev", "zlib1g-dev")   # pyBigWig builds against these
    .pip_install("numpy", "pandas", "pyyaml", "requests", "pyBigWig", "pyfaidx")
    .add_local_python_source("regulome")
    .add_local_dir(ROOT / "configs", "/root/configs")
    .add_local_dir(ROOT / "manifests", "/root/manifests")
)
CPU = dict(image=image, volumes={VOL: volume}, cpu=2.0, memory=8192, timeout=3 * 3600, retries=2)


def _ext(fmt: str) -> str:
    return ".bed.gz" if fmt == "bed" else f".{fmt}"


@app.function(**CPU)
def download_file(row: dict) -> str:
    from regulome.fetch import download
    dest = VOL / "raw" / f"{row['accession']}{_ext(row['file_format'])}"
    download(row["url"], dest, row["md5sum"], int(row["file_size"]))
    volume.commit()
    return f"{row['track']}:{row['role']} {dest.name} {dest.stat().st_size / 1e9:.2f} GB"


@app.function(**CPU)
def download_genome(url: str) -> str:
    import gzip
    import shutil

    import requests
    from pyfaidx import Fasta
    dest = VOL / "genome" / Path(url).name.removesuffix(".gz")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            r.raw.decode_content = False
            with gzip.GzipFile(fileobj=r.raw) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)
        tmp.rename(dest)
    Fasta(str(dest))                              # writes the .fai index next to it
    volume.commit()
    return str(dest)


@app.function(**CPU)
def prepare(config: str, out: str) -> int:
    import pandas as pd

    from regulome.dataset import prepare as prep
    manifest = pd.read_csv(f"/root/manifests/{config}.tsv", sep="\t")
    bl = prep(manifest, VOL / out, raw_dir=VOL / "raw")
    volume.commit()
    return len(bl)


@app.function(**CPU)
def build_one(config: str, out: str, chrom: str, fasta: str, bin_size: int) -> str:
    import pandas as pd

    from regulome.dataset import _signal_sources, build_chrom, read_bed
    volume.reload()
    manifest = pd.read_csv(f"/root/manifests/{config}.tsv", sep="\t")
    sources = _signal_sources(manifest, VOL / "raw")
    blacklist = read_bed(VOL / out / "peaks" / "blacklist.bed.gz")
    build_chrom(chrom, fasta, sources, bin_size, blacklist, VOL / out)
    volume.commit()
    return chrom


@app.function(**CPU)
def finalize(config: str, out: str, chroms: list[str], fasta: str, bin_size: int, split: dict) -> dict:
    import pandas as pd

    from regulome.dataset import write_meta
    volume.reload()
    manifest = pd.read_csv(f"/root/manifests/{config}.tsv", sep="\t")
    missing = [c for c in chroms if not (VOL / out / "targets" / f"{c}.npy").exists()]
    if missing:
        raise RuntimeError(f"chromosomes not built: {missing}")
    meta = write_meta(manifest, Path(fasta), chroms, VOL / out, bin_size, split, "local")
    volume.commit()
    return meta


@app.local_entrypoint()
def main(config: str = "k562", chroms: str = ""):
    import pandas as pd
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / f"{config}.yaml").read_text())
    manifest = pd.read_csv(ROOT / "manifests" / f"{config}.tsv", sep="\t")
    ds = cfg["dataset"]
    chrom_list = chroms.split(",") if chroms else ds["chroms_all"]
    out = f"{config}_{ds['bin_size']}bp" + ("" if not chroms else "_" + "_".join(chrom_list))

    print(f"downloading {len(manifest)} ENCODE files "
          f"({manifest.file_size.sum() / 1e9:.1f} GB) and the genome into volume 'regulome-data'")
    genome = download_genome.spawn(cfg["genome"]["url"])
    for line in download_file.map(manifest.to_dict("records")):
        print("  ", line)
    fasta = genome.get()
    print("   genome", fasta)

    prepare.remote(config, out)
    for c in build_one.map([config] * len(chrom_list), [out] * len(chrom_list), chrom_list,
                           [fasta] * len(chrom_list), [ds["bin_size"]] * len(chrom_list)):
        print("   built", c)
    meta = finalize.remote(config, out, chrom_list, fasta, ds["bin_size"], ds.get("split") or {})
    print(f"done: /{out} with {len(meta['chroms'])} chromosomes, tracks {meta['tracks']}")


@app.function(**CPU)
def build_homology(dataset: str, eval_chroms: list[str], train_chroms: list[str]) -> dict:
    from regulome.homology import build, download_segdups
    volume.reload()
    sd = download_segdups(VOL / "genome" / "genomicSuperDups.txt.gz")
    frac = build(VOL / dataset, eval_chroms, train_chroms, sd)
    volume.commit()
    return frac


@app.local_entrypoint()
def homology(dataset: str = "k562_32bp", train_config: str = "mini"):
    """Eval-only homology mask for the held-out chromosomes (see src/regulome/homology.py).

    modal run modal_app/data.py::homology --dataset k562_32bp
    """
    import yaml
    d = yaml.safe_load((ROOT / "configs" / "train" / f"{train_config}.yaml").read_text())["data"]
    held_out = ["chr8", "chr9"]
    frac = build_homology.remote(dataset, held_out, d["train"])
    for c, f in frac.items():
        print(f"{c}: {f:.2%} of bins excluded")


@app.function(**CPU)
def build_mappability(dataset: str, chrom: str) -> tuple[str, float]:
    from regulome.mappability import build_chrom, download
    volume.reload()
    bw = download(VOL / "annotations" / "k36.Umap.MultiTrackMappability.bw")
    frac = build_chrom(VOL / dataset, bw, chrom)
    volume.commit()
    return chrom, frac


@app.local_entrypoint()
def mappability(datasets: str = "k562_32bp,gm12878_32bp,hepg2_32bp"):
    """Per-bin Umap k36 mappability for every chromosome of each dataset (see src/regulome/mappability.py).

    modal run modal_app/data.py::mappability
    """
    import json
    bw = VOL / "annotations" / "k36.Umap.MultiTrackMappability.bw"
    for ds in datasets.split(","):
        chroms = [f"chr{c}" for c in [*range(1, 23), "X"]]
        if ds == datasets.split(",")[0]:
            build_mappability.remote(ds, chroms[0])               # download the bigWig once, first
        res = dict(build_mappability.starmap([(ds, c) for c in chroms]))
        low = {c: round(f, 4) for c, f in res.items()}
        print(ds, json.dumps(low))
    print("bigWig at", bw)


@app.function(**CPU)
def replicate_one(dataset: str, track: str, accession: str, url: str, md5sum: str, size: int,
                  chroms: list[str]) -> str:
    """Download one single-replicate bigWig, keep only its 32 bp bins on `chroms`, delete the file."""
    import json

    import numpy as np

    from regulome.dataset import bin_bigwig
    from regulome.fetch import download
    volume.reload()
    root = VOL / dataset
    bin_size = json.loads((root / "meta.json").read_text())["bin_size"]
    tmp = Path("/tmp") / f"{accession}.bigWig"
    download(url, tmp, md5sum, size)
    out = root / "replicates"
    out.mkdir(exist_ok=True)
    for c in chroms:
        n = len(np.load(root / "mask" / f"{c}.npy", mmap_mode="r"))
        np.save(out / f"{track}.{accession}.{c}.npy", bin_bigwig(str(tmp), c, n, bin_size))
    tmp.unlink()
    volume.commit()
    return f"{track} {accession}"


@app.local_entrypoint()
def replicates(config: str = "k562", chroms: str = "chr8"):
    """Single-replicate signal for each track's experiment, for the replicate ceiling (src/regulome/ceiling.py).

    modal run modal_app/data.py::replicates     -> /<config>_32bp/replicates/<track>.<accession>.chr8.npy
    """
    import io
    import json

    import pandas as pd

    from regulome.encode import Encode, replicate_signals
    m = pd.read_csv(ROOT / "manifests" / f"{config}.tsv", sep="\t")
    client, jobs, index = Encode(), [], {}
    for r in m[m.role == "signal"].itertuples():
        reps = replicate_signals(client.experiment(r.experiment), r.output_type)
        index[r.track] = [f["accession"] for f in reps]
        print(f"{r.track:8s} {r.experiment}: {len(reps)} single-replicate {r.output_type!r} tracks")
        jobs += [(f"{config}_32bp", r.track, f["accession"], "https://www.encodeproject.org" + f["href"],
                  f["md5sum"], int(f["file_size"]), chroms.split(",")) for f in reps]
    for line in replicate_one.starmap(jobs):
        print("  ", line)
    path = f"/{config}_32bp/replicates/index.json"
    with volume.batch_upload(force=True) as b:
        b.put_file(io.BytesIO(json.dumps(index).encode()), path)
    print("wrote", path)


UMAP_URL = "https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/k100.Umap.MultiTrackMappability.bw"
REFSEQ_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/ncbiRefSeqCurated.txt.gz"


@app.function(**{**CPU, "memory": 16384})
def annotate_variants(table: str, dataset: str = "k562_32bp", flank: int = 50) -> dict:
    """Check alleles against hg38 and add the non-model annotations the uncertainty study compares against.

    Reads /vol/<table> (from regulome.variants.lift_to_hg38), writes /vol/<table stem>.annotated.tsv.gz:
      umap_k100     mean k100 Umap mappability over +-flank bp (1 = uniquely mappable)
      repeat_frac   fraction of soft-masked (RepeatMasker / TRF) bases over +-flank bp
      tss_dist      bp to the nearest RefSeq (curated) transcription start site
      k562_dnase    K562 DNase signal in the variant's 32 bp bin (dataset units), and k562_atac
      in_dnase_peak, in_atac_peak, in_ctcf_peak   inside the ENCODE K562 peak calls
      segdup        inside a bin duplicated from a training chromosome (homology mask)
    """
    import gzip

    import numpy as np
    import pandas as pd
    import pyBigWig
    from pyfaidx import Fasta

    from regulome.variants import check_alleles, download
    volume.reload()
    root = VOL / dataset
    import json
    meta = json.loads((root / "meta.json").read_text())
    tracks, bs = meta["tracks"], meta["bin_size"]
    d = pd.read_csv(VOL / table, sep="\t")
    n0 = len(d)
    parts = []
    for chrom, g in d.groupby("chrom"):
        seq = np.load(root / "seq" / f"{chrom}.npy", mmap_mode="r")
        parts.append(check_alleles(seq, g.reset_index(drop=True)))
    d = pd.concat(parts, ignore_index=True)
    print(f"alleles: kept {len(d)} of {n0} rows ({d.swapped.sum()} swapped)")

    fa = Fasta(str(VOL / "genome" / "hg38.analysisSet.fa"), sequence_always_upper=False)
    d["repeat_frac"] = [sum(ch.islower() for ch in str(fa[c][p - 1 - flank:p + flank])) / (2 * flank + 1)
                        for c, p in zip(d.chrom, d.pos, strict=True)]
    umap = download(UMAP_URL, VOL / "annotations" / "k100.Umap.MultiTrackMappability.bw")
    bw = pyBigWig.open(str(umap))
    d["umap_k100"] = [np.nan_to_num(bw.stats(c, p - 1 - flank, p + flank, type="mean")[0] or 0.0)
                      for c, p in zip(d.chrom, d.pos, strict=True)]
    rs = download(REFSEQ_URL, VOL / "annotations" / "ncbiRefSeqCurated.txt.gz")
    with gzip.open(rs, "rt") as fh:
        tx = pd.read_csv(fh, sep="\t", header=None, usecols=[2, 3, 4, 5], names=["chrom", "strand", "s", "e"])
    tss = {c: np.sort(np.where(g.strand == "+", g.s, g.e).astype(np.int64)) for c, g in tx.groupby("chrom")}
    dist = []
    for c, p in zip(d.chrom, d.pos, strict=True):
        t = tss[c]
        i = np.searchsorted(t, p)
        dist.append(int(min(abs(p - t[max(i - 1, 0)]), abs(p - t[min(i, len(t) - 1)]))))
    d["tss_dist"] = dist
    for chrom in d.chrom.unique():
        sel = d.chrom == chrom
        b = (d.loc[sel, "pos"].to_numpy() - 1) // bs
        y = np.load(root / "targets" / f"{chrom}.npy", mmap_mode="r")
        for t in ("dnase", "atac"):
            d.loc[sel, f"k562_{t}"] = np.asarray(y[b, tracks.index(t)], dtype=np.float32)
        hm = root / "homology" / f"{chrom}.npy"
        d.loc[sel, "segdup"] = np.load(hm)[b] if hm.exists() else False
    for t in ("dnase", "atac", "ctcf"):
        pk = root / "peaks" / f"{t}.bed.gz"
        p = pd.read_csv(pk, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "s", "e"])
        flag = np.zeros(len(d), dtype=bool)
        for chrom, g in p.groupby("chrom"):
            sel = np.flatnonzero(d.chrom.to_numpy() == chrom)
            if not len(sel):
                continue
            g = g.sort_values("s")
            s, e = g.s.to_numpy(), np.maximum.accumulate(g.e.to_numpy())
            q = d.pos.to_numpy()[sel] - 1
            i = np.searchsorted(s, q, side="right") - 1
            flag[sel] = (i >= 0) & (e[np.clip(i, 0, None)] > q)
        d[f"in_{t}_peak"] = flag
    out = VOL / table.replace(".tsv.gz", ".annotated.tsv.gz")
    d.to_csv(out, sep="\t", index=False)
    volume.commit()
    return {"rows": len(d), "dropped": n0 - len(d), "swapped": int(d.swapped.sum()), "out": str(out)}


@app.local_entrypoint()
def variants(table: str = "variants/siraj_chr8_chr9.tsv.gz"):
    """modal volume put regulome-data data/external/siraj/variants_chr8_chr9.tsv.gz /variants/siraj_chr8_chr9.tsv.gz
    modal run modal_app/data.py::variants"""
    print(annotate_variants.remote(table))
