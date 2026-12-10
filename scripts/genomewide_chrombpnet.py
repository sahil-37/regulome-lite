"""Genome-wide, out-of-fold check of the shipped research-mode combiner (platform phase 1.5).

    python scripts/genomewide_chrombpnet.py prepare    # MPRA SNVs off chr8/chr9 -> hg38, alleles checked, annotated
    python scripts/genomewide_chrombpnet.py score      # ChromBPNet per chromosome and cell type (resumable)
    python scripts/genomewide_chrombpnet.py evaluate   # -> results/platform_v1_genomewide.json
    python scripts/genomewide_chrombpnet.py recalibrate  # isotonic map + tau into bundles/platform-v1

Why this is a fair test:
- The shipped combiner (ChromBPNet + annotations, bundles/platform-v1) was fit on chr8 only.
- Each variant is scored only by the ChromBPNet fold whose *test* set holds its chromosome, so no model
  saw that chromosome's sequence. The five folds' test sets cover every chromosome.
- Our sequence model is not used: it trained on every chromosome but chr8/chr9.

chr9 was already scored once (results/platform_v1.json). It is not rescored here; its rows are reused
from the phase-1 table so the pooled numbers can be given with and without it.

Defined before any genome-wide score was computed:
1. Ranking: average precision (AP) per cell type for the combiner, raw |ChromBPNet log2FC| and the
   annotations-only combiner (both fit on chr8), pooled and per chromosome.
2. Trust labels: the phase-1 trust test (top-decile enrichment, validated vs plausible, locus bootstrap)
   on the pooled set, now with tens of thousands of variants outside the validated scope.
3. Budget calibration in lists the size a user brings: each chromosome x cell type is one "experiment";
   for N in 50/100/200/500, is the observed count of real effects in the top N inside the 90% interval?
   Over many experiments, about 90% should be.
4. Recalibration (the top-50 shortfall on HepG2 chr9): Platt scaling of logit(p), fit on odd-numbered
   chromosomes and tested on even ones, and the reverse. Coverage and reliability before and after.
5. Direction: share of emVars where sign(ChromBPNet log2FC) matches sign(measured log2Skew).

Added after seeing item 4 fail (Platt did not help; the shortfall is at the top of the lists, which one
slope and intercept cannot bend): isotonic regression of the label on p, cross-fit odd/even the same way,
with the ranking held fixed; and a list-level spread tau (lists from different chromosomes vary more than
the binomial allows), also cross-fit. Global and per-cell-type isotonic were both tried; global + tau ships
because it is simpler and covered 89-95% at every budget. That choice was made looking at these numbers.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from regulome import chrombpnet as cb
from regulome import prioritize as pz
from regulome.uq_eval import Logistic, average_precision, loci

S = Path("data/external/siraj")
M = Path("data/external/chrombpnet")
OUT = S / "genomewide"
TABLE = OUT / "variants.tsv.gz"
GENOME = Path("data/genome/hg38.fa")
UMAP = Path("data/annotations/k100.Umap.MultiTrackMappability.bw")
RESULT = Path("results/platform_v1_genomewide.json")
BUNDLE_JSON = Path("bundles/platform-v1/prioritizer.json")
CELLS = ("K562", "HEPG2")
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
SKIP = {"chr8", "chr9"}                      # chr8 = fit set, chr9 = phase-1 test (already scored)
BUDGETS = pz.BUDGETS


# ---------------------------------------------------------------- prepare

def prepare():
    from pyfaidx import Fasta

    from regulome.annotate import Annotator
    from regulome.dataset import encode_sequence
    from regulome.genome import Genome
    from regulome.variants import check_alleles, lift_to_hg38, load_siraj
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    d = load_siraj(S / "core_mpra.txt.gz", [c for c in CHROMS if c not in SKIP], CELLS)
    print(f"{len(d):,} (variant, cell type) rows from the MPRA table", flush=True)
    d = lift_to_hg38(d, S / "hg19ToHg38.over.chain.gz")
    print(f"{len(d):,} lifted to hg38 ({time.time() - t:.0f} s)", flush=True)
    fa = Fasta(str(GENOME), as_raw=True, sequence_always_upper=True)
    parts = []
    for c, g in d.groupby("chrom"):
        parts.append(check_alleles(encode_sequence(fa[c][:]), g.reset_index(drop=True)))
    d = pd.concat(parts, ignore_index=True)
    print(f"{len(d):,} with a reference allele that matches hg38", flush=True)
    ann = Annotator(Genome([GENOME], upper=False), "data/annotations", umap=str(UMAP)).annotate(d[["chrom", "pos"]])
    for col in ("repeat_frac", "umap_k100", "tss_dist", "segdup"):
        d[col] = ann[col].to_numpy()
    d["locus_id"] = loci(d.chrom.to_numpy(), d.pos.to_numpy())
    d.to_csv(TABLE, sep="\t", index=False, compression="gzip")
    print(f"wrote {TABLE}: {len(d):,} rows, {d.emVar.sum():,} emVars ({time.time() - t:.0f} s)")


# ---------------------------------------------------------------- score

def score():
    from pyfaidx import Fasta

    from regulome.dataset import encode_sequence
    from regulome.train import pick_device
    from regulome.variants import CODE
    d = pd.read_csv(TABLE, sep="\t", usecols=["chrom", "pos", "ref", "alt", "cell_type"])
    dev = pick_device("auto")
    fa = Fasta(str(GENOME), as_raw=True, sequence_always_upper=True)
    todo = [(c, ct) for c in CHROMS if c not in SKIP for ct in CELLS
            if not (OUT / f"{c}_{ct}.npz").exists() and ((d.chrom == c) & (d.cell_type == ct)).any()]
    n_left = int(sum(((d.chrom == c) & (d.cell_type == ct)).sum() for c, ct in todo))
    print(f"{len(todo)} chromosome x cell-type sets left, {n_left:,} variants, device {dev}", flush=True)
    t0, done = time.time(), 0
    for c, ct in todo:
        man = json.loads((M / ct / "models.json").read_text())
        folds = cb.held_out_folds(man, c)
        assert len(folds) == 1, (c, folds)
        model = cb.load_pt(M / ct / f"fold_{folds[0]}.pt", dev)
        seq = encode_sequence(fa[c][:])
        i = np.flatnonzero((d.chrom == c).to_numpy() & (d.cell_type == ct).to_numpy())
        pos = d.pos.to_numpy()[i]
        ref = d.ref.map(CODE).to_numpy()[i].astype(np.uint8)
        alt = d.alt.map(CODE).to_numpy()[i].astype(np.uint8)
        assert (seq[pos - 1] == ref).all(), "reference allele mismatch"
        t = time.time()
        r = cb.score_variants([model], seq, pos, ref, alt, device=dev, batch=128)
        np.savez(OUT / f"{c}_{ct}.npz", row=i, fold=folds[0], **{k: np.asarray(v, np.float32) for k, v in r.items()})
        done += len(i)
        rate = done / (time.time() - t0)
        print(f"{ct} {c}: {len(i):,} variants, fold {folds[0]}, {time.time() - t:.0f} s; "
              f"{done:,}/{n_left:,}, about {(n_left - done) / rate / 3600:.1f} h left", flush=True)
    print("scoring complete")


# ---------------------------------------------------------------- evaluate

def _features(d: pd.DataFrame) -> pd.DataFrame:
    X = pz.annotation_features(d)
    X["cbp_abs_logfc"] = np.log1p(np.abs(d.cbp_logfc.to_numpy(float)))
    X["cbp_jsd"] = d.cbp_jsd.to_numpy(float)
    X["cbp_ref_logcounts"] = d.cbp_ref_logcounts.to_numpy(float)
    return X


def load_scored() -> pd.DataFrame:
    d = pd.read_csv(TABLE, sep="\t", low_memory=False)
    for k in ("logfc", "jsd", "ref_logcounts"):
        d[f"cbp_{k}"] = np.nan
    d["cbp_fold"] = -1
    missing = []
    for c in sorted(set(d.chrom)):
        for ct in CELLS:
            f = OUT / f"{c}_{ct}.npz"
            if not f.exists():
                missing.append(f.name)
                continue
            z = np.load(f)
            for k in ("logfc", "jsd", "ref_logcounts"):
                d.loc[z["row"], f"cbp_{k}"] = z[k]
            d.loc[z["row"], "cbp_fold"] = int(z["fold"])
    if missing:
        sys.exit(f"not scored yet: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    d = d.join(_features(d)[["log_tss_dist", "cbp_abs_logfc"]])
    return d


def chr9_rows() -> pd.DataFrame:
    t = pz.load_training_table(S / "siraj_chr8_chr9.annotated.tsv.gz", S / "deltas.npz",
                               S / "chrombpnet_scores.npz", "data/genome/chr8_chr9.fa")
    t = t[t.chrom == "chr9"].copy()
    t["locus_id"] = t.locus_id + 10_000_000          # keep loci distinct from the genome-wide ids
    return t


def _num(chrom: pd.Series) -> np.ndarray:
    return chrom.str.replace("chr", "").replace({"X": "23"}).astype(int).to_numpy()


def coverage(d: pd.DataFrame, p: np.ndarray, rank: np.ndarray | None = None, tau=None) -> dict:
    """Each chromosome x cell type is one list a user might bring; the 90% interval should hold the
    observed count in about 90% of them. `rank` fixes which variants are picked (the shipped score), so a
    recalibration changes only the promise, not the list. `dispersion` is the variance of
    (observed - expected) / sd across lists: about 1 if the binomial model of the count is right.
    `tau(chrom)` gives the list-level spread used to widen that chromosome's intervals (see pz.expected_hits)."""
    rank = p if rank is None else rank
    rows = []
    for (c, ct), idx in d.groupby(["chrom", "cell_type"]).indices.items():
        y, q, r_ = d.emVar.to_numpy()[idx], p[idx], rank[idx]
        for n in BUDGETS:
            if n > len(idx) // 4:
                continue
            pick = np.argsort(-r_, kind="mergesort")[:n]
            b = pz.expected_hits(q[pick], tau=tau(c) if tau else 0.0)
            obs = int(y[pick].sum())
            sd = float(np.sqrt(np.sum(q[pick] * (1 - q[pick]))))
            rows.append({"chrom": c, "cell_type": ct, "n": n, "expected": round(b["expected"], 1), "sd": round(sd, 3),
                         "interval90": b["interval"], "observed": obs,
                         "z": round((obs - b["expected"]) / sd, 2) if sd > 0 else 0.0,
                         "inside": b["interval"][0] <= obs <= b["interval"][1],
                         "below": obs < b["interval"][0]})
    r = pd.DataFrame(rows)
    by_n = {int(n): {"lists": int(len(g)), "inside": float(g.inside.mean()), "below": float(g.below.mean()),
                     "expected_total": float(g.expected.sum()), "observed_total": int(g.observed.sum()),
                     "dispersion": float(g.z.var())}
            for n, g in r.groupby("n")}
    return {"overall_inside": float(r.inside.mean()), "overall_below": float(r.below.mean()),
            "dispersion": float(r.z.var()), "by_n": by_n, "lists": rows}


def reliability(y: np.ndarray, p: np.ndarray, bins=(0, .02, .05, .1, .2, .3, .5, 1.0001)) -> list:
    out = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append({"p_range": [lo, min(hi, 1.0)], "n": int(m.sum()), "mean_p": float(p[m].mean()),
                        "observed": float(y[m].mean())})
    return out


def platt_crossfit(d: pd.DataFrame, p: np.ndarray) -> tuple[np.ndarray, dict]:
    """logit(p') = a + b * logit(p), fit on one half of the chromosomes and applied to the other."""
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    num = d.chrom.str.replace("chr", "").replace({"X": "23"}).astype(int).to_numpy()
    out, fits = np.zeros(len(p)), {}
    for name, fit_on in (("fit_odd_apply_even", num % 2 == 1), ("fit_even_apply_odd", num % 2 == 0)):
        m = Logistic(1e-3).fit(lg[fit_on, None], d.emVar.to_numpy(float)[fit_on])
        z = (lg[~fit_on, None] - m.mu) / m.sd
        out[~fit_on] = 1 / (1 + np.exp(-(m.w[0] + z @ m.w[1:])))
        fits[name] = {"intercept": float(m.w[0] - m.w[1] * m.mu[0] / m.sd[0]), "slope": float(m.w[1] / m.sd[0])}
    return out, fits


def _pav(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic (non-decreasing) fit of y on x by pool-adjacent-violators; returns block mean x and fitted y."""
    o = np.argsort(x, kind="mergesort")
    xs, ys = x[o], y[o].astype(float)
    mx, my, w = [], [], []
    for a, b in zip(xs, ys, strict=True):
        mx.append(a), my.append(b), w.append(1.0)
        while len(my) > 1 and my[-2] >= my[-1]:
            wt = w[-2] + w[-1]
            my[-2] = (my[-2] * w[-2] + my[-1] * w[-1]) / wt
            mx[-2] = (mx[-2] * w[-2] + mx[-1] * w[-1]) / wt
            w[-2] = wt
            del mx[-1], my[-1], w[-1]
    return np.array(mx), np.array(my)


def isotonic_crossfit(d: pd.DataFrame, p: np.ndarray, by_cell: bool = False) -> np.ndarray:
    """Isotonic map p -> P(emVar), fit on odd chromosomes and applied to even, and the reverse; with `by_cell`
    a separate map per cell type. Interpolates between block centres, so the shipped ranking is kept."""
    num = _num(d.chrom)
    cells = d.cell_type.to_numpy() if by_cell else np.zeros(len(d), dtype=object)
    y, out = d.emVar.to_numpy(), np.zeros(len(p))
    for ct in np.unique(cells):
        for fit_on in (num % 2 == 1, num % 2 == 0):
            tr, ap = fit_on & (cells == ct), ~fit_on & (cells == ct)
            bx, by = _pav(p[tr], y[tr])
            out[ap] = np.interp(p[ap], bx, by)
    return out


def fit_tau(lists: pd.DataFrame) -> float:
    """Method of moments for the list-level spread: E[(obs - exp)^2] = sd^2 + tau^2 exp^2."""
    num = ((lists.observed - lists.expected) ** 2 - lists.sd ** 2).sum()
    return float(np.sqrt(max(0.0, num / (lists.expected ** 2).sum())))


def tau_crossfit(d: pd.DataFrame, p_iso: np.ndarray, rank: np.ndarray) -> tuple[dict, dict]:
    """Intervals widened by a tau fit on the other half of the chromosomes (odd/even), as the isotonic map is."""
    lists = pd.DataFrame(coverage(d, p_iso, rank)["lists"])
    odd = _num(lists.chrom) % 2 == 1
    taus = {"fit_on_even": fit_tau(lists[~odd]), "fit_on_odd": fit_tau(lists[odd])}
    rule = lambda c: taus["fit_on_even"] if int(_num(pd.Series([c]))[0]) % 2 else taus["fit_on_odd"]  # noqa: E731
    return coverage(d, p_iso, rank, tau=rule), taus


def recalibrate():
    """Ship the fix: an isotonic map fit on every genome-wide chromosome except chr9 (chr8 trained the combiner
    and is not in the table), and tau from the cross-fit lists on those chromosomes."""
    d = load_all()
    comb = pz.Combiner.from_json(json.loads(BUNDLE_JSON.read_text()))
    p = comb.predict(_features(d), raw=True)
    keep = (d.chrom != "chr9").to_numpy()
    bx, by = _pav(p[keep], d.emVar.to_numpy()[keep])
    bx, idx = np.unique(np.round(bx, 6), return_index=True)
    p_iso = isotonic_crossfit(d[keep].reset_index(drop=True), p[keep])
    lists = pd.DataFrame(coverage(d[keep].reset_index(drop=True), p_iso, p[keep])["lists"])
    comb.recalibration = {"x": bx.tolist(), "y": np.round(by[idx], 6).tolist(), "tau": round(fit_tau(lists), 4),
                          "fit_on": "Siraj 2024 MPRA, all chromosomes except chr8 (combiner) and chr9 (test); "
                                    "ChromBPNet scores out of fold; see results/platform_v1_genomewide.json"}
    BUNDLE_JSON.write_text(json.dumps(comb.to_json(), indent=1, default=float))
    print(f"wrote {BUNDLE_JSON}: {len(bx)} isotonic knots, tau {comb.recalibration['tau']}")


def summarize(d: pd.DataFrame, comb, annot, n_boot: int) -> dict:
    out = {}
    for ct, g in d.groupby("cell_type"):
        g = g.reset_index(drop=True)
        y, X = g.emVar.to_numpy(), _features(g)
        p, pa = comb.predict(X, raw=True), annot.predict(X)
        per_chrom = {c: {"n": int(len(idx)), "emvars": int(y[idx].sum()), "ap": average_precision(y[idx], p[idx]),
                         "ap_annotations": average_precision(y[idx], pa[idx])}
                     for c, idx in g.groupby("chrom").indices.items()}
        e = g[g.emVar]
        out[ct] = {"n": int(len(g)), "emvars": int(y.sum()), "base_rate": float(y.mean()),
                   "ap": {"chrombpnet+annotations": average_precision(y, p),
                          "raw:cbp_abs_logfc": average_precision(y, g.cbp_abs_logfc.to_numpy()),
                          "annotations": average_precision(y, pa)},
                   "vs_annotations": pz.bootstrap_diff(g, p, pa, n_boot),
                   "trust": pz.trust_test(g, p, n_boot),
                   "direction_accuracy": float((np.sign(e.cbp_logfc) == np.sign(e.log2Skew)).mean()),
                   "per_chromosome": per_chrom}
    return out


def load_all() -> pd.DataFrame:
    gw = load_scored()
    c9 = chr9_rows()
    cols = ["chrom", "pos", "ref", "alt", "cell_type", "emVar", "log2Skew", "locus_id", "repeat_frac", "umap_k100",
            "tss_dist", "segdup", "cbp_logfc", "cbp_jsd", "cbp_ref_logcounts"]
    allc = pd.concat([gw[cols], c9[cols]], ignore_index=True)
    allc["cbp_abs_logfc"] = np.log1p(np.abs(allc.cbp_logfc.to_numpy(float)))
    allc.attrs["folds_used"] = {int(k): int(v) for k, v in gw.cbp_fold.value_counts().items()}
    return allc


def evaluate(n_boot: int = 500):
    allc = load_all()
    comb = pz.Combiner.from_json(json.loads(BUNDLE_JSON.read_text()))
    annot = pz.Combiner.from_json(json.loads(Path("results/platform_v1_chr8.json").read_text())["models"]["annotations"])
    assert set(comb.features) <= set(_features(allc.head())), comb.features
    p_all = comb.predict(_features(allc), raw=True)       # the chr8 fit, before any recalibration
    p_re, fits = platt_crossfit(allc, p_all)
    p_iso, p_iso_cell = isotonic_crossfit(allc, p_all), isotonic_crossfit(allc, p_all, by_cell=True)
    cov_tau, taus = tau_crossfit(allc, p_iso, p_all)
    y = allc.emVar.to_numpy()
    res = {"computed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "combiner": {"spec": comb.meta.get("spec"), "features": comb.features, "fit_on": "chr8"},
           "scope": {"chromosomes": sorted(set(allc.chrom)), "rows": int(len(allc)), "emvars": int(y.sum()),
                     "folds_used": allc.attrs["folds_used"]},
           "genome_wide_without_chr9": summarize(allc[allc.chrom != "chr9"], comb, annot, n_boot),
           "genome_wide_with_chr9": {ct: {k: v[k] for k in ("n", "emvars", "base_rate", "ap")}
                                     for ct, v in summarize(allc, comb, annot, 50).items()},
           "calibration": {"shipped": coverage(allc, p_all), "platt_crossfit": coverage(allc, p_re, p_all),
                           "isotonic_crossfit": coverage(allc, p_iso, p_all),
                           "isotonic_crossfit_by_cell": coverage(allc, p_iso_cell, p_all),
                           "isotonic_tau_crossfit": cov_tau, "tau_fits": taus,
                           "platt_fits": fits,
                           "reliability_shipped": reliability(y, p_all), "reliability_platt": reliability(y, p_re),
                           "reliability_isotonic": reliability(y, p_iso),
                           "reliability_isotonic_by_cell": reliability(y, p_iso_cell),
                           "brier": {"shipped": float(np.mean((p_all - y) ** 2)),
                                     "platt": float(np.mean((p_re - y) ** 2)),
                                     "isotonic": float(np.mean((p_iso - y) ** 2)),
                                     "isotonic_by_cell": float(np.mean((p_iso_cell - y) ** 2)),
                                     "base_rate": float(np.mean((y.mean() - y) ** 2))}}}
    RESULT.write_text(json.dumps(res, indent=1, default=float))
    s = res["genome_wide_without_chr9"]
    for ct, v in s.items():
        tr = v["trust"]
        print(f"{ct}: n {v['n']:,}, emVars {v['emvars']:,}, AP {v['ap']['chrombpnet+annotations']:.3f} "
              f"(raw {v['ap']['raw:cbp_abs_logfc']:.3f}, annotations {v['ap']['annotations']:.3f}); "
              f"trust validated {tr['validated']['top_decile_enrichment']:.2f} (n {tr['validated']['n']:,}) vs "
              f"plausible {tr['plausible']['top_decile_enrichment']:.2f} (n {tr['plausible']['n']:,}), "
              f"diff CI [{tr['enrichment_diff']['ci'][0]:+.2f}, {tr['enrichment_diff']['ci'][1]:+.2f}]; "
              f"direction {v['direction_accuracy']:.3f}")
    for k in ("shipped", "platt_crossfit", "isotonic_crossfit", "isotonic_crossfit_by_cell", "isotonic_tau_crossfit"):
        c = res["calibration"][k]
        print(k, "inside 90% interval:", f"{c['overall_inside']:.2f}", f"dispersion {c['dispersion']:.2f}",
              {n: (f"{b['inside']:.2f}", f"{b['observed_total']}/{b['expected_total']:.0f}") for n, b in c["by_n"].items()})
    print("wrote", RESULT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prepare": prepare, "score": score, "evaluate": evaluate, "recalibrate": recalibrate}.get(cmd, lambda: sys.exit(__doc__))()
