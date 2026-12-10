"""Does ensemble disagreement help prioritize non-coding variants beyond standard annotations?

Inputs, one row per (variant, cell type): the measured MPRA labels (`emVar`, `log2Skew`, `active`), the
ensemble's predicted effect `mu` and disagreement `sd` (sqrt of the variance over seeds), a single
seed's effect `d0`, and annotations (mappability, repeats, TSS distance, K562 accessibility, peaks,
segmental duplications, plus the MPRA table's promoter / DHS / CRE / conservation flags).

Experiment A, risk-coverage (selective prediction): keep the fraction `c` of variants the gate is most
confident about, and score the kept set (emVar average precision of |mu|; Spearman of mu with the
measured skew among active elements). Gates: low `sd` first (pre-registered), high |mu|/sd first
(`snr`, added after the chr8 analysis showed sd tracks |mu|), its control high |mu| first
(`abs_mu`: if it does as well, the sd adds nothing), annotation confidence (high K562
accessibility; high mappability), and random. Uncertainty is useful as a gate only if it beats the
annotation gates, not just random.

Experiment B, ranking: average precision for emVar of |d0|, |mu|, a logistic model on |mu| +
annotations, and the same + sd. The question is the last difference, with a 95% CI.

Variants cluster in LD, so resampling is by locus (variants within 50 kb chain into one locus): the
bootstrap draws loci, and cross-validation folds never split a locus.

numpy only: average precision, Spearman, an L2 logistic regression (Newton), the bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COVERAGE = (1.0, 0.8, 0.6, 0.4)
NUMERIC = ["umap_k100", "repeat_frac", "log_tss_dist", "log_k562_dnase", "log_k562_atac"]
FLAGS = ["in_dnase_peak", "in_atac_peak", "in_ctcf_peak", "segdup", "promoter", "DHS", "CRE", "conserved",
         "coding", "UTR5", "UTR3", "intron", "footprints"]


# ---------------------------------------------------------------- metrics

def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the precision-recall curve as the mean precision at each positive (sklearn's AP)."""
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-np.asarray(s, float), kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float(prec[y].mean())


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def loci(chrom: np.ndarray, pos: np.ndarray, gap: int = 50_000) -> np.ndarray:
    """Integer locus id: per chromosome, sorted positions start a new locus after a gap > `gap` bp."""
    df = pd.DataFrame({"c": chrom, "p": pos, "i": np.arange(len(pos))}).sort_values(["c", "p"])
    new = (df.c != df.c.shift()) | (df.p.diff() > gap)
    out = np.empty(len(pos), dtype=np.int64)
    out[df.i.to_numpy()] = np.cumsum(new.to_numpy()) - 1
    return out


# ---------------------------------------------------------------- logistic regression

class Logistic:
    """L2-penalized logistic regression by Newton's method, on standardized features."""

    def __init__(self, lam: float = 1.0, iters: int = 50):
        self.lam, self.iters = lam, iters

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.zeros(Z.shape[1])
        pen = np.r_[0.0, np.full(Z.shape[1] - 1, self.lam)]
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (p - y) + pen * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w
        return self

    def predict(self, X):
        Z = np.c_[np.ones(len(X)), (np.asarray(X, float) - self.mu) / self.sd]
        return 1 / (1 + np.exp(-Z @ self.w))


def grouped_cv_predict(X, y, groups, k: int = 5, seed: int = 0, lam: float = 1.0) -> np.ndarray:
    """Out-of-fold probabilities; folds are unions of whole loci."""
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % k, strict=True))
    f = np.array([fold_of[g] for g in groups])
    out = np.zeros(len(y))
    for j in range(k):
        tr, te = f != j, f == j
        out[te] = Logistic(lam).fit(X[tr], y[tr]).predict(X[te])
    return out


# ---------------------------------------------------------------- features and experiments

def features(df: pd.DataFrame) -> pd.DataFrame:
    """Annotation matrix (numeric + 0/1 flags) from an annotated, scored variant table."""
    d = df.copy()
    d["log_tss_dist"] = np.log10(d.tss_dist.clip(lower=1))
    d["log_k562_dnase"] = np.log1p(d.k562_dnase.clip(lower=0))
    d["log_k562_atac"] = np.log1p(d.k562_atac.clip(lower=0))
    cols = [c for c in NUMERIC + FLAGS if c in d]
    return d[cols].astype(float).fillna(0.0)


def gate_order(df: pd.DataFrame, gate: str, seed: int = 0) -> np.ndarray:
    """Indices from most to least confident under `gate`."""
    if gate == "sd":
        key = df.sd.to_numpy()
    elif gate == "snr":                                      # secondary (added after chr8): |mu| relative to sd
        key = -(df.mu.abs().to_numpy() / (df.sd.to_numpy() + 1e-6))
    elif gate == "abs_mu":                                   # control for snr: effect size alone, no sd
        key = -df.mu.abs().to_numpy()
    elif gate == "accessibility":
        key = -df.k562_dnase.to_numpy()
    elif gate == "mappability":
        key = -(df.umap_k100.to_numpy() - df.repeat_frac.to_numpy())
    elif gate == "random":
        key = np.random.default_rng(seed).random(len(df))
    else:
        raise ValueError(gate)
    return np.argsort(key, kind="mergesort")


def risk_coverage(df: pd.DataFrame, gates=("sd", "snr", "abs_mu", "accessibility", "mappability", "random"),
                  coverage=COVERAGE, random_reps: int = 20) -> pd.DataFrame:
    """Experiment A. For each gate and coverage, emVar AP of |mu| and Spearman(mu, skew | active)."""
    rows = []
    for gate in gates:
        reps = random_reps if gate == "random" else 1
        for c in coverage:
            ap, rho, base = [], [], []
            for r in range(reps):
                keep = gate_order(df, gate, seed=r)[: max(1, int(round(c * len(df))))]
                k = df.iloc[keep]
                ap.append(average_precision(k.emVar, k.mu.abs()))
                base.append(k.emVar.mean())
                a = k[k.active]
                rho.append(spearman(a.mu, a.log2Skew))
            rows.append({"gate": gate, "coverage": c, "n": len(keep), "emvar_rate": float(np.mean(base)),
                         "ap_abs_mu": float(np.nanmean(ap)), "spearman_active": float(np.nanmean(rho))})
    return pd.DataFrame(rows)


def ranking_scores(df: pd.DataFrame, k: int = 5, seed: int = 0, lam: float = 1.0) -> dict[str, np.ndarray]:
    """Experiment B scores (out-of-fold for the fitted ones)."""
    X = features(df).to_numpy()
    y = df.emVar.to_numpy().astype(float)
    g = df.locus_id.to_numpy()
    amu, sd = df.mu.abs().to_numpy()[:, None], df.sd.to_numpy()[:, None]
    return {
        "single_seed": df.d0.abs().to_numpy(),
        "ensemble_mu": amu[:, 0],
        "annotations_only": grouped_cv_predict(X, y, g, k, seed, lam),
        "mu+annotations": grouped_cv_predict(np.c_[amu, X], y, g, k, seed, lam),
        "mu+annotations+sd": grouped_cv_predict(np.c_[amu, X, sd, amu * sd], y, g, k, seed, lam),
    }


def bootstrap_ap(df: pd.DataFrame, scores: dict[str, np.ndarray], pairs, n: int = 1000, seed: int = 0) -> dict:
    """AP per score and AP differences for `pairs` (a, b) = a - b, with 95% CIs from a locus bootstrap."""
    y = df.emVar.to_numpy()
    g = df.locus_id.to_numpy()
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    rng = np.random.default_rng(seed)
    names = list(scores)
    point = {k: average_precision(y, scores[k]) for k in names}
    boot = {k: [] for k in names}
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        for k in names:
            boot[k].append(average_precision(y[idx], scores[k][idx]))
    out = {"ap": {k: {"value": point[k], "ci": list(np.nanpercentile(boot[k], [2.5, 97.5]))} for k in names}}
    out["diff"] = {}
    for a, b in pairs:
        diff = np.array(boot[a]) - np.array(boot[b])
        out["diff"][f"{a} - {b}"] = {"value": point[a] - point[b], "ci": list(np.nanpercentile(diff, [2.5, 97.5])),
                                     "p_le_0": float(np.mean(diff <= 0))}
    out["n"], out["positives"], out["loci"] = int(len(y)), int(y.sum()), int(len(ug))
    return out


def fit_on_apply(dev: pd.DataFrame, test: pd.DataFrame, lam: float = 1.0) -> dict[str, np.ndarray]:
    """Final, once: fit the logistic models on all of `dev` (chr8) and score `test` (chr9)."""
    Xd, Xt = features(dev).to_numpy(), features(test).to_numpy()
    yd = dev.emVar.to_numpy().astype(float)
    amu_d, sd_d = dev.mu.abs().to_numpy()[:, None], dev.sd.to_numpy()[:, None]
    amu_t, sd_t = test.mu.abs().to_numpy()[:, None], test.sd.to_numpy()[:, None]
    return {
        "single_seed": test.d0.abs().to_numpy(),
        "ensemble_mu": amu_t[:, 0],
        "annotations_only": Logistic(lam).fit(Xd, yd).predict(Xt),
        "mu+annotations": Logistic(lam).fit(np.c_[amu_d, Xd], yd).predict(np.c_[amu_t, Xt]),
        "mu+annotations+sd": Logistic(lam).fit(np.c_[amu_d, Xd, sd_d, amu_d * sd_d], yd)
                                       .predict(np.c_[amu_t, Xt, sd_t, amu_t * sd_t]),
    }


PAIRS = [("ensemble_mu", "single_seed"), ("mu+annotations", "annotations_only"),
         ("mu+annotations+sd", "mu+annotations")]


# ---------------------------------------------------------------- driver

def load_scored(table, npz, cell_type: str, chroms, track: str = "dnase") -> pd.DataFrame:
    """Annotated MPRA rows for one cell type joined with ensemble scores for one predicted track.
    `track="max"` uses, per variant, the track with the largest |mu|."""
    d = pd.read_csv(table, sep="\t")
    d = d[(d.cell_type == cell_type) & d.chrom.isin(chroms)].copy()
    z = np.load(npz, allow_pickle=True)
    deltas, tracks = z["deltas"], list(z["tracks"])                   # [seeds, n, tracks]
    key = pd.DataFrame({"chrom": z["chrom"], "pos": z["pos"], "ref": z["ref"], "alt": z["alt"],
                        "k": np.arange(len(z["pos"]))})
    d = d.merge(key, on=["chrom", "pos", "ref", "alt"], how="inner")
    D = deltas[:, d.k.to_numpy(), :]
    mu, var = D.mean(0), D.var(0, ddof=1)
    if track == "max":
        j = np.abs(mu).argmax(1)
        pick = lambda a: a[np.arange(len(a)), j]                     # noqa: E731
        d["mu"], d["sd"], d["d0"] = pick(mu), np.sqrt(pick(var)), pick(D[0])
    else:
        t = tracks.index(track)
        d["mu"], d["sd"], d["d0"] = mu[:, t], np.sqrt(var[:, t]), D[0][:, t]
    d["locus_id"] = loci(d.chrom.to_numpy(), d.pos.to_numpy())
    return d.reset_index(drop=True)


def study(table, npz, cell_type: str, chroms, track: str = "dnase", n_boot: int = 1000) -> dict:
    """Experiments A and B on one cell type and chromosome set (cross-validated within it)."""
    df = load_scored(table, npz, cell_type, chroms, track)
    rc = risk_coverage(df)
    scores = ranking_scores(df)
    boot = bootstrap_ap(df, scores, PAIRS, n=n_boot)
    return {"cell_type": cell_type, "chroms": list(chroms), "track": track, "n": len(df),
            "emvar": int(df.emVar.sum()), "risk_coverage": rc.to_dict("records"), "ranking": boot,
            "sd_vs_abs_mu_spearman": spearman(df.sd, df.mu.abs())}


def final_test(table, npz, cell_type: str, dev_chroms, test_chroms, track: str = "dnase", n_boot: int = 1000) -> dict:
    """Fit on the dev chromosomes, score the test chromosomes once."""
    dev = load_scored(table, npz, cell_type, dev_chroms, track)
    test = load_scored(table, npz, cell_type, test_chroms, track)
    scores = fit_on_apply(dev, test)
    return {"cell_type": cell_type, "dev": list(dev_chroms), "test": list(test_chroms), "track": track,
            "n": len(test), "emvar": int(test.emVar.sum()), "risk_coverage": risk_coverage(test).to_dict("records"),
            "ranking": bootstrap_ap(test, scores, PAIRS, n=n_boot)}


def gate_diff_bootstrap(df: pd.DataFrame, a: str, b: str, coverage: float = 0.4, n: int = 500,
                        seed: int = 0) -> dict:
    """Spearman(mu, skew | active) and emVar AP of the variants kept by gate `a` minus gate `b` at
    `coverage`, with a 95% CI from a locus bootstrap (each resample re-applies both gates).
    For `random`, the expected value is used: the metric on the whole resample."""
    ug, inv = np.unique(df.locus_id.to_numpy(), return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    rng = np.random.default_rng(seed)

    def metrics(d):
        out = []
        for g in (a, b):
            k = d if g == "random" else d.iloc[gate_order(d, g)[: max(1, int(round(coverage * len(d))))]]
            act = k[k.active]
            out.append((spearman(act.mu, act.log2Skew), average_precision(k.emVar, k.mu.abs())))
        return out[0][0] - out[1][0], out[0][1] - out[1][1]

    point = metrics(df)
    boots = np.array([metrics(df.iloc[np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])]
                              .reset_index(drop=True)) for _ in range(n)])
    return {"gates": f"{a} - {b}", "coverage": coverage,
            "spearman": {"value": point[0], "ci": list(np.nanpercentile(boots[:, 0], [2.5, 97.5]))},
            "ap": {"value": point[1], "ci": list(np.nanpercentile(boots[:, 1], [2.5, 97.5]))}}


GATE_TESTS = [("sd", "random"),          # primary, pre-registered
              ("snr", "abs_mu"),         # secondary, chosen after chr8
              ("accessibility", "random")]
