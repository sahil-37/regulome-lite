"""regulome command line.

    regulome manifest configs/k562.yaml                    resolve tracks -> manifests/k562.tsv
    regulome slice configs/k562.yaml                       dev dataset (chr21, chr22) over HTTP
    regulome qc data/k562_dev                              signal / peak / correlation checks
    regulome train configs/train/dev.yaml [--set k=v]      train a model
    torchrun --nproc_per_node 4 -m regulome.cli train ...  the same, one process per GPU (DDP / FSDP)
    regulome evaluate runs/dev/best.pt [--chroms chr22]    per-track Pearson on held-out windows
    regulome baseline configs/train/dev.yaml               k-mer ridge baseline on the same windows
    regulome homology --root R --eval chr8,chr9 --train …  mask held-out bins duplicated from training chroms
    regulome mappability --root R [--bigwig umap.bw]       per-bin Umap k36 mappability (missing-signal mask)
    regulome encode-qc manifests/*.tsv --out results/data_qc.json   ENCODE audits + QC metrics per track
    regulome bundle-create bundles/k562 --kind sequence --checkpoints s0.pt s1.pt s2.pt   package for inference
    regulome predict-locus bundles/k562 --genome hg38.fa --center chr8:127736200 -o myc.bw
    regulome score-vcf bundles/k562 my.vcf --genome hg38.fa -o scores.tsv
    regulome ui --bundles bundles --genome data/genome [--measured data/k562_dev]   local web workbench
    regulome chrombpnet catalog [--search liver]           ENCODE ChromBPNet models (1,529 human)
    regulome chrombpnet fetch K562 | ENCSR...              download one, convert its folds to PyTorch
    regulome prioritize my.vcf --cell-type K562 --budget 50 --genome data/genome   research mode v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def _cfg(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def cmd_manifest(a):
    from regulome.encode import build_manifest
    cfg = _cfg(a.config)
    out = Path(a.out or f"manifests/{Path(a.config).stem}.tsv")
    m = build_manifest(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out, sep="\t", index=False)
    sig = m[m.role == "signal"].file_size.sum() / 1e9
    print(f"wrote {out}: {len(m)} files, {sig:.1f} GB of signal tracks")


def cmd_slice(a):
    from regulome import fetch
    from regulome.dataset import build
    cfg = _cfg(a.config)
    name = Path(a.config).stem
    manifest = pd.read_csv(a.manifest or f"manifests/{name}.tsv", sep="\t")
    chroms = a.chroms.split(",") if a.chroms else cfg["dataset"]["chroms_dev"]
    out = Path(a.out or f"data/{name}_dev")
    fasta = fetch.extract_fasta(cfg["genome"]["url"], chroms, Path("data/genome") / f"{'_'.join(chroms)}.fa")
    build(manifest, fasta, chroms, out, cfg["dataset"]["bin_size"], cfg["dataset"].get("split"),
          raw_dir=Path(a.raw_dir) if a.raw_dir else None, workers=a.workers)
    print(f"dataset in {out}")


def cmd_qc(a):
    from regulome.qc import summarize
    per, corr = summarize(Path(a.root))
    pd.set_option("display.width", 200)
    print(per.round(3).to_string(index=False))
    print("\nPearson r, log1p signal at 128 bp:")
    print(corr.round(2).to_string())


def cmd_train(a):
    import os

    from regulome.train import load_config, train
    res = train(load_config(a.config, a.set))
    if int(os.environ.get("RANK", 0)) == 0:            # under torchrun, report once
        print(f"done: best mean validation Pearson {res['best_valid_pearson_mean']:.3f} "
              f"after {res['steps']} steps, {res['seconds'] / 60:.1f} min")


def cmd_evaluate(a):
    from regulome.train import evaluate_checkpoint
    ev = evaluate_checkpoint(a.checkpoint, a.root, a.chroms.split(",") if a.chroms else None, a.max_windows,
                             exclude=a.exclude)
    print(f"{ev['windows']} windows, loss {ev['loss']:.4f}, mean Pearson {ev['pearson_mean']:.3f}, "
          f"peak height {ev['peak_height_mean']:.2f}"
          + (f", without duplicated bins {ev['pearson_strict_mean']:.3f}" if "pearson_strict_mean" in ev else ""))
    for k, v in ev["pearson"].items():
        print(f"  {k:10s} r {v:.3f}  peak height {ev['peak_height'][k]:.2f}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(ev, indent=1))


def cmd_homology(a):
    from regulome.homology import build, download_segdups
    sd = download_segdups(a.segdups or Path(a.root) / "homology" / "genomicSuperDups.txt.gz")
    build(a.root, a.eval.split(","), a.train.split(","), sd)


def cmd_mappability(a):
    from regulome.mappability import build_chrom, download
    bw = download(a.bigwig or Path(a.root) / "mappability" / "k36.Umap.MultiTrackMappability.bw")
    chroms = a.chroms.split(",") if a.chroms else list(json.loads((Path(a.root) / "meta.json").read_text())["chroms"])
    for c in chroms:
        print(f"{c}: {build_chrom(a.root, bw, c):.2%} of bins below 0.5")


def cmd_encode_qc(a):
    from regulome.encode_qc import manifest_qc
    rows = manifest_qc({Path(m).stem: pd.read_csv(m, sep="\t") for m in a.manifests})
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"wrote {a.out}")


def cmd_baseline(a):
    from regulome.baseline import run_baseline
    from regulome.train import load_config
    res = run_baseline(load_config(a.config, a.set), k=a.k, flank=a.flank)
    print(f"{a.k}-mer ridge, +/-{a.flank} bp: {res['train_bins']:,} train bins, {res['valid_bins']:,} valid bins, "
          f"mean Pearson {res['pearson_mean']:.3f}")
    for k, v in res["pearson"].items():
        print(f"  {k:10s} {v:.3f}")


def cmd_bundle_create(a):
    import shutil

    from regulome.bundle import variant_tiers, write_bundle
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    names = []
    for i, c in enumerate(a.checkpoints):
        names.append(f"seed{i}.pt")
        shutil.copy(c, root / names[-1])
    tiers = None
    if a.tiers_table:
        tiers = variant_tiers(a.tiers_table, a.tiers_npz, track=a.tiers_track)
    evaluation = json.loads(Path(a.evaluation).read_text()) if a.evaluation else None
    path = write_bundle(root, a.name or root.name, names, a.kind, a.description, evaluation, tiers)
    print(f"wrote {path}: {len(names)} checkpoint(s), kind {a.kind}" + (f", tiers on {tiers['track']}" if tiers else ""))


def cmd_predict_locus(a):
    from regulome.bundle import Bundle
    b = Bundle.load(a.bundle, a.device)
    if a.fasta:
        lines = [x.strip() for x in Path(a.fasta).read_text().splitlines() if x.strip() and not x.startswith(">")]
        res = b.predict_locus(sequence="".join(lines))
    else:
        chrom, pos = a.center.replace(",", "").split(":")
        res = b.predict_locus(genome=a.genome, chrom=chrom, start=int(pos) - b.seq_len // 2, atac=a.atac)
    print(f"{res['bundle']}: {res['chrom']}:{res['start']:,}-{res['end']:,}, {res['seeds']} seed(s), "
          f"{res['units']}")
    for t, name in enumerate(res["tracks"]):
        m = res["mean"][:, t]
        sd = f"  mean seed sd {res['std'][:, t].mean():.3f}" if "std" in res else ""
        print(f"  {name:8s} mean {m.mean():8.3f}  max {m.max():8.3f}{sd}")
    if a.out:
        outs = b.export(res, a.out) + (b.export(res, a.out, "std") if "std" in res and a.with_std else [])
        print("wrote " + ", ".join(map(str, outs)))


def cmd_score_vcf(a):
    from regulome.bundle import Bundle, parse_variant, read_vcf
    b = Bundle.load(a.bundle, a.device)
    v = read_vcf(a.vcf) if a.vcf else pd.DataFrame([parse_variant(x) for x in a.variant])
    if v.empty:
        raise SystemExit("no SNVs to score: give a VCF or --variant")
    out = b.score_variants(v, a.genome, radius=a.radius)
    key = f"mu_{b.meta['variant_tiers']['track']}" if "variant_tiers" in b.meta else "top_effect"
    out = out.reindex(out[key].abs().sort_values(ascending=False, na_position="last").index)
    if a.out:
        out.to_csv(a.out, sep="\t", index=False, float_format="%.4g")
        print(f"wrote {a.out}: {len(out)} variants, ranked by |{key}|")
    cols = [c for c in ("id", "top_track", "top_effect", key, "tier") if c in out]
    print(out[list(dict.fromkeys(cols))].head(a.top).to_string(index=False))
    for note in b.meta.get("notes", []):
        print(f"note: {note}")


def cmd_chrombpnet(a):
    from regulome import chrombpnet as cb
    if a.action == "catalog":
        if a.refresh:
            print(f"refreshed: {cb.refresh_catalog()} models")
        c = cb.catalog()
        if a.search:
            c = c[c.biosample.str.contains(a.search, case=False) | c.annotation.str.upper().eq(a.search.upper())]
        print(c[["annotation", "biosample", "classification", "assay"]].to_string(index=False, max_rows=a.top))
        print(f"{len(c)} models; validated by MPRA: {', '.join(cb.KNOWN)}")
    else:
        for key in a.keys:
            man = cb.fetch(key, a.dest)
            print(f"{key}: folds {sorted(man['folds'])} -> {Path(a.dest) / cb.resolve(key)[0]}")


def cmd_prioritize(a):
    from regulome.annotate import UMAP_URL, Annotator
    from regulome.bundle import Bundle, parse_variant, read_vcf
    from regulome.genome import Genome
    from regulome.prioritize import Prioritizer
    from regulome.train import pick_device
    dev = pick_device(a.device)
    genome = Genome(a.genome)
    seq = Bundle.load(Path(a.bundles) / "k562-ensemble", a.device)
    ann = Annotator(Genome(a.genome, upper=False), a.annotations, umap=None if a.no_umap else (a.umap or UMAP_URL))
    pr = Prioritizer.load(Path(a.bundles) / "platform-v1", seq, a.models, genome, ann, dev)
    v = read_vcf(a.vcf) if a.vcf else pd.DataFrame([parse_variant(x) for x in a.variant])
    if v.empty:
        raise SystemExit("no SNVs: give a VCF or --variant")
    out = pr.score(v, a.cell_type).sort_values("p_effect", ascending=False, na_position="last")
    b = pr.budget(out.reset_index(drop=True), a.budget)
    if a.out:
        out.to_csv(a.out, sep="\t", index=False, float_format="%.4g")
        print(f"wrote {a.out}: {len(out)} variants")
    cols = [c for c in ("id", "chrom", "pos", "ref", "alt", "p_effect", "trust", "direction", "trust_reasons")
            if c in out]
    print(out[cols].head(a.budget).to_string(index=False))
    lo, hi = b["interval"]
    print(f"top {b['n']}: expected real effects {b['expected']:.1f} (90% interval {lo}-{hi}); "
          "p_effect = probability of a significant allelic effect in an MPRA in this cell type")


def cmd_ui(a):
    try:
        from regulome.web.server import serve
    except ImportError as e:
        raise SystemExit(f"the workbench needs the web extras: pip install 'regulome[web]' ({e})") from e
    presets = dict(x.split("=", 1) for x in a.atac_preset)
    measured = a.measured if a.measured is not None else ("data/k562_dev" if Path("data/k562_dev").exists() else None)
    serve(a.host, a.port, bundles_dir=a.bundles, genome=a.genome, measured=measured, atac_presets=presets,
          device=a.device, allow_spend=a.allow_spend, repo=a.repo, chrombpnet_dir=a.chrombpnet,
          annotations=a.annotations, umap=a.umap)


def main(argv=None):
    p = argparse.ArgumentParser(prog="regulome")
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("manifest", help="resolve a track config to ENCODE file accessions")
    s.add_argument("config")
    s.add_argument("-o", "--out")
    s.set_defaults(fn=cmd_manifest)
    s = sub.add_parser("slice", help="build a small dataset, reading bigWigs over HTTP")
    s.add_argument("config")
    s.add_argument("--manifest")
    s.add_argument("--chroms")
    s.add_argument("-o", "--out")
    s.add_argument("--raw-dir")
    s.add_argument("--workers", type=int, default=2)
    s.set_defaults(fn=cmd_slice)
    s = sub.add_parser("qc", help="summarize a built dataset")
    s.add_argument("root")
    s.set_defaults(fn=cmd_qc)
    s = sub.add_parser("train", help="train a sequence model")
    s.add_argument("config")
    s.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config, e.g. train.steps=100")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("evaluate", help="per-track Pearson of a checkpoint on held-out chromosomes")
    s.add_argument("checkpoint")
    s.add_argument("--root")
    s.add_argument("--chroms")
    s.add_argument("--max-windows", type=int)
    s.add_argument("--exclude", help="homology mask directory (relative to the data root), e.g. homology")
    s.add_argument("--json", help="also write the full result here")
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("homology", help="mask held-out bins duplicated from training chromosomes (eval only)")
    s.add_argument("--root", required=True)
    s.add_argument("--eval", required=True, help="comma-separated held-out chromosomes")
    s.add_argument("--train", required=True, help="comma-separated training chromosomes")
    s.add_argument("--segdups", help="local genomicSuperDups.txt.gz (default: download from UCSC)")
    s.set_defaults(fn=cmd_homology)
    s = sub.add_parser("mappability", help="per-bin Umap k36 mappability, for the missing-signal mask")
    s.add_argument("--root", required=True)
    s.add_argument("--bigwig", help="local k36.Umap.MultiTrackMappability.bw (default: download from UCSC)")
    s.add_argument("--chroms", help="comma-separated (default: every chromosome in meta.json)")
    s.set_defaults(fn=cmd_mappability)
    s = sub.add_parser("encode-qc", help="ENCODE audits and QC metrics for every track in the manifests")
    s.add_argument("manifests", nargs="+")
    s.add_argument("--out", default="results/data_qc.json")
    s.set_defaults(fn=cmd_encode_qc)
    s = sub.add_parser("baseline", help="k-mer ridge regression baseline on a training config's windows")
    s.add_argument("config")
    s.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    s.add_argument("-k", type=int, default=4)
    s.add_argument("--flank", type=int, default=512)
    s.set_defaults(fn=cmd_baseline)
    s = sub.add_parser("bundle-create", help="package checkpoints (one per seed) for inference")
    s.add_argument("out")
    s.add_argument("--checkpoints", nargs="+", required=True)
    s.add_argument("--kind", choices=["sequence", "dna+atac"], default="sequence")
    s.add_argument("--name")
    s.add_argument("--description", default="")
    s.add_argument("--evaluation", help="JSON of held-out results to store with the bundle")
    s.add_argument("--tiers-table", help="annotated MPRA table (variant effect tiers, chr8)")
    s.add_argument("--tiers-npz", help="ensemble deltas for that table")
    s.add_argument("--tiers-track", default="dnase")
    s.set_defaults(fn=cmd_bundle_create)
    s = sub.add_parser("predict-locus", help="predicted tracks (mean and seed spread) for one window")
    s.add_argument("bundle")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--center", help="chrom:pos, the window is centered here")
    g.add_argument("--fasta", help="one sequence of exactly the model's input length")
    s.add_argument("--genome", help="reference FASTA (with --center)")
    s.add_argument("--atac", help="ATAC bigWig or dataset directory (DNA + ATAC bundles)")
    s.add_argument("-o", "--out", help="<stem>.bw (one bigWig per track) or .npy")
    s.add_argument("--with-std", action="store_true", help="also export the seed spread")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_predict_locus)
    s = sub.add_parser("score-vcf", help="score SNVs with a sequence-only bundle")
    s.add_argument("bundle")
    s.add_argument("vcf", nargs="?")
    s.add_argument("--variant", nargs="*", default=[], help='e.g. "chr8:127736200 G>A"')
    s.add_argument("--genome", required=True)
    s.add_argument("--radius", type=int, default=128)
    s.add_argument("-o", "--out")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_score_vcf)
    s = sub.add_parser("chrombpnet", help="ENCODE ChromBPNet models: list the catalog or fetch one")
    s.add_argument("action", choices=["catalog", "fetch"])
    s.add_argument("keys", nargs="*", help="fetch: K562, HEPG2, or annotation accessions (ENCSR...)")
    s.add_argument("--search", help="catalog: filter by biosample name")
    s.add_argument("--refresh", action="store_true", help="catalog: re-download the list from ENCODE")
    s.add_argument("--dest", default="data/external/chrombpnet")
    s.add_argument("--top", type=int, default=40)
    s.set_defaults(fn=cmd_chrombpnet)
    s = sub.add_parser("prioritize", help="research mode: probability, trust label and budget for SNVs")
    s.add_argument("vcf", nargs="?")
    s.add_argument("--variant", nargs="*", default=[], help='e.g. "chr8:127736200 G>A"')
    s.add_argument("--cell-type", required=True, help="a fetched ChromBPNet model: K562, HEPG2 or ENCSR...")
    s.add_argument("--budget", type=int, default=50)
    s.add_argument("--genome", nargs="+", default=["data/genome"])
    s.add_argument("--bundles", default="bundles")
    s.add_argument("--models", default="data/external/chrombpnet")
    s.add_argument("--annotations", default="data/annotations")
    s.add_argument("--umap", help="k100 Umap bigWig path (default: read the UCSC file remotely)")
    s.add_argument("--no-umap", action="store_true", help="skip mappability (trust labels then say unknown)")
    s.add_argument("-o", "--out")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_prioritize)
    s = sub.add_parser("ui", help="local web workbench: locus tracks, variant scoring, retraining")
    s.add_argument("--bundles", default="bundles", help="directory of bundles (one sub-directory each)")
    s.add_argument("--genome", nargs="+", default=["data/genome"], help="FASTA files or directories of them")
    s.add_argument("--measured", help="dataset directory to overlay measured tracks (default data/k562_dev)")
    s.add_argument("--atac-preset", nargs="*", default=[], metavar="NAME=PATH",
                   help="named ATAC inputs for DNA + ATAC bundles (bigWig or dataset directory)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device", default="auto")
    s.add_argument("--repo", help="regulome-lite checkout for retraining (default: found from here)")
    s.add_argument("--allow-spend", action="store_true", help="let the Retrain page launch paid Modal runs")
    s.add_argument("--chrombpnet", default="data/external/chrombpnet", help="fetched ChromBPNet models (research mode)")
    s.add_argument("--annotations", default="data/annotations", help="RefSeq TSS and segmental duplication tables")
    s.add_argument("--umap", default="remote", help="k100 Umap bigWig: a path, 'remote' (UCSC over HTTP) or 'none'")
    s.set_defaults(fn=cmd_ui)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
