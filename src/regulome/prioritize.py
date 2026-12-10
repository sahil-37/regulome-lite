"""Research mode, version 1: combine two kinds of model with portable annotations into a calibrated
probability that a variant has a measurable allelic effect, then label how far to trust it.

Inputs per (variant, cell type), all computable for any SNV at serve time (`regulome.annotate`):
    ours_*     the K562 sequence ensemble (this repo): log1p |mean effect| on DNase, and the largest
               log1p |mean effect| over its 8 tracks
    cbp_*      the ENCODE ChromBPNet model of the requested cell type, held-out fold only:
               log1p |log2 fold change|, profile Jensen-Shannon distance, predicted accessibility of the locus
    annotations  repeat fraction, k100 mappability, log10 TSS distance, segmental duplication

The combiner is an L2 logistic regression fit on chr8 MPRA variants of K562 and HepG2 together (the
outcome is `emVar`, a significant allelic skew in the Siraj et al. 2024 MPRA). Its output is read as
"probability this variant is an MPRA emVar in this cell type", not as a probability of disease relevance.

Pre-registered tests, scored once on chr9 (the pipeline is frozen on chr8 first; `freeze` records it):
  1. Ensemble: AP(combined) - AP(best single model + annotations), best chosen by chr8 grouped CV.
     95% CI from a locus bootstrap. Pass in K562 (primary) if the CI is above 0; HepG2 reported.
  2. Budget calibration: for the top N in (50, 100, 200, 500), the observed emVar count lies inside the
     90% interval of the predicted count (Poisson-binomial of the probabilities). Pass if all four do,
     in both cell types.
  3. Trust labels: `validated` (in scope: k100 mappability >= 0.9, not in a segmental duplication) versus
     `plausible` (out of scope). Pass if the top-decile emVar enrichment over the group's own base rate is
     higher for validated, in both cell types (point estimates; CI reported).
  4. Direction: among emVars, the share whose measured direction matches the prediction, when the two
     models agree on direction versus over all emVars. Reported; it sets whether direction is shown only
     when the models agree.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from regulome.uq_eval import Logistic, average_precision, loci

ANNOT = ["repeat_frac", "umap_k100", "log_tss_dist", "segdup"]
OURS = ["ours_abs_dnase", "ours_abs_max"]
CBP = ["cbp_abs_logfc", "cbp_jsd", "cbp_ref_logcounts"]
SPECS = {
    "annotations": ANNOT,
    "ours+annotations": OURS + ANNOT,
    "chrombpnet+annotations": CBP + ANNOT,
    "combined": OURS + CBP + ANNOT,
}
BUDGETS = (50, 100, 200, 500)
VALIDATED_CELL_TYPES = ("K562", "HEPG2")          # cell types with an MPRA-validated ChromBPNet model
IN_SCOPE_UMAP = 0.9


# ---------------------------------------------------------------- features

def model_features(ours_mu: np.ndarray, cbp: dict, dnase_col: int) -> pd.DataFrame:
    """ours_mu [n, tracks] (mean effect over seeds; DNase is column `dnase_col`), cbp: chrombpnet.score_variants
    output for the requested cell type."""
    return pd.DataFrame({
        "ours_abs_dnase": np.log1p(np.abs(ours_mu[:, dnase_col])),
        "ours_abs_max": np.log1p(np.abs(ours_mu).max(1)),
        "cbp_abs_logfc": np.log1p(np.abs(cbp["logfc"])),
        "cbp_jsd": cbp["jsd"],
        "cbp_ref_logcounts": cbp["ref_logcounts"],
    })


def annotation_features(ann: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "repeat_frac": ann.repeat_frac.to_numpy(float),
        "umap_k100": ann.umap_k100.to_numpy(float),
        "log_tss_dist": np.log10(np.clip(ann.tss_dist.to_numpy(float), 1, None)),
        "segdup": ann.segdup.to_numpy(float),
    })


# ---------------------------------------------------------------- the fitted combiner

@dataclass
class Combiner:
    features: list[str]
    lam: float = 1.0
    mu: list = field(default_factory=list)
    sd: list = field(default_factory=list)
    w: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    recalibration: dict = field(default_factory=dict)   # {"x", "y": isotonic knots, "tau": list-level spread}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Combiner:
        m = Logistic(self.lam).fit(X[self.features].to_numpy(float), np.asarray(y, float))
        self.mu, self.sd, self.w = m.mu.tolist(), m.sd.tolist(), m.w.tolist()
        return self

    def predict(self, X: pd.DataFrame, raw: bool = False) -> np.ndarray:
        """P(effect). With a recalibration, the logistic output goes through its isotonic map, which keeps the
        ranking (knots are interpolated) and changes only the probabilities; `raw` skips it."""
        Z = (X[self.features].to_numpy(float) - np.array(self.mu)) / np.array(self.sd)
        Z = np.nan_to_num(Z)                     # a missing feature sits at the training mean
        p = 1 / (1 + np.exp(-(self.w[0] + Z @ np.array(self.w[1:]))))
        if raw or not self.recalibration:
            return p
        return np.interp(p, self.recalibration["x"], self.recalibration["y"])

    @property
    def tau(self) -> float:
        return float(self.recalibration.get("tau", 0.0))

    def to_json(self) -> dict:
        d = {"features": self.features, "lam": self.lam, "mu": self.mu, "sd": self.sd, "w": self.w, "meta": self.meta}
        if self.recalibration:
            d["recalibration"] = self.recalibration
        return d

    @classmethod
    def from_json(cls, d: dict) -> Combiner:
        return cls(d["features"], d["lam"], d["mu"], d["sd"], d["w"], d.get("meta", {}), d.get("recalibration", {}))


# ---------------------------------------------------------------- budget, trust, direction

def poisson_binomial(p: np.ndarray) -> np.ndarray:
    """Exact distribution of the number of successes for independent Bernoulli(p_i)."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for i, q in enumerate(p, start=1):
        dist[1:i + 1] = dist[1:i + 1] * (1 - q) + dist[:i] * q
        dist[0] *= 1 - q
    return dist


def expected_hits(p: np.ndarray, level: float = 0.9, tau: float = 0.0) -> dict:
    """Expected count and central `level` interval of real effects among variants with probabilities p.

    tau = 0: the exact Poisson-binomial interval (variants independent, probabilities exact). tau > 0: the hit
    rate of a whole list also varies by a factor with sd tau (genome-wide, lists from different chromosomes
    differ by about 10% more than chance allows), so the variance is sum p(1-p) + tau^2 E^2, normal approx."""
    p = np.asarray(p, float)
    e = float(np.sum(p))
    if tau > 0:
        from statistics import NormalDist
        sd = float(np.sqrt(np.sum(p * (1 - p)) + (tau * e) ** 2))
        z = NormalDist().inv_cdf(1 - (1 - level) / 2)
        lo, hi = max(0, int(np.floor(e - z * sd))), min(len(p), int(np.ceil(e + z * sd)))
        return {"expected": e, "interval": [lo, hi], "level": level, "tau": tau}
    cdf = np.cumsum(poisson_binomial(p))
    lo = int(np.searchsorted(cdf, (1 - level) / 2))
    hi = int(np.searchsorted(cdf, 1 - (1 - level) / 2))
    return {"expected": e, "interval": [lo, hi], "level": level}


def budget(p: np.ndarray, n: int, level: float = 0.9, tau: float = 0.0) -> dict:
    """The top n by probability, with the expected number of real effects among them."""
    order = np.argsort(-np.asarray(p, float), kind="mergesort")[:n]
    return {"n": int(len(order)), "indices": order.tolist(), **expected_hits(np.asarray(p)[order], level, tau)}


def trust_label(cell_type: str, umap_k100: float, segdup: bool, has_cell_model: bool,
                seq_model_held_out: bool = True) -> tuple[str, list[str]]:
    """`validated` only when every condition the chr9 MPRA test covered holds; otherwise the reasons."""
    reasons = []
    if not has_cell_model:
        reasons.append("no accessibility model for this cell type: only the K562 sequence model scores it")
    elif cell_type.upper() not in VALIDATED_CELL_TYPES:
        reasons.append("cell type has an ENCODE ChromBPNet model but no MPRA validation")
    if umap_k100 != umap_k100:                                     # NaN
        reasons.append("mappability unknown")
    elif umap_k100 < IN_SCOPE_UMAP:
        reasons.append(f"low mappability ({umap_k100:.2f} < {IN_SCOPE_UMAP})")
    if segdup:
        reasons.append("inside a segmental duplication")
    if not seq_model_held_out:
        reasons.append("the sequence model trained on this chromosome")
    if not has_cell_model:
        return "exploratory", reasons
    return ("validated" if not reasons else "plausible"), reasons


def direction(ours_dnase: np.ndarray, cbp_logfc: np.ndarray) -> np.ndarray:
    """+1 / -1 when both models agree on the sign of the effect, 0 when they disagree."""
    a, b = np.sign(ours_dnase), np.sign(cbp_logfc)
    return np.where(a == b, a, 0).astype(int)


# ---------------------------------------------------------------- evaluation

def _locus_members(d: pd.DataFrame):
    ug, inv = np.unique(d.locus_id.to_numpy(), return_inverse=True)
    return [np.flatnonzero(inv == i) for i in range(len(ug))]


def grouped_cv_ap(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, features: list[str], k: int = 5,
                  seed: int = 0, lam: float = 1.0) -> float:
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % k, strict=True))
    f = np.array([fold_of[g] for g in groups])
    p = np.zeros(len(y))
    for j in range(k):
        tr, te = f != j, f == j
        p[te] = Combiner(features, lam).fit(X[tr], y[tr]).predict(X[te])
    return average_precision(y, p)


def bootstrap_diff(d: pd.DataFrame, a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    y = d.emVar.to_numpy()
    members = _locus_members(d)
    rng = np.random.default_rng(seed)
    diffs, pa, pb = [], [], []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        pa.append(average_precision(y[idx], a[idx]))
        pb.append(average_precision(y[idx], b[idx]))
        diffs.append(pa[-1] - pb[-1])
    return {"a": average_precision(y, a), "b": average_precision(y, b),
            "diff": average_precision(y, a) - average_precision(y, b),
            "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "a_ci": [float(np.percentile(pa, 2.5)), float(np.percentile(pa, 97.5))],
            "b_ci": [float(np.percentile(pb, 2.5)), float(np.percentile(pb, 97.5))]}


def top_decile_enrichment(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 10 or y.mean() == 0:
        return float("nan")
    k = max(1, len(y) // 10)
    top = np.argsort(-p, kind="mergesort")[:k]
    return float(y[top].mean() / y.mean())


def trust_test(d: pd.DataFrame, p: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    in_scope = (d.umap_k100.to_numpy() >= IN_SCOPE_UMAP) & ~d.segdup.to_numpy(bool)
    y = d.emVar.to_numpy()
    out = {}
    for name, m in (("validated", in_scope), ("plausible", ~in_scope)):
        out[name] = {"n": int(m.sum()), "emvars": int(y[m].sum()), "base": float(y[m].mean()),
                     "top_decile_enrichment": top_decile_enrichment(y[m], p[m]),
                     "ap": average_precision(y[m], p[m])}
    members = _locus_members(d)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        v, q = in_scope[idx], ~in_scope[idx]
        diffs.append(top_decile_enrichment(y[idx][v], p[idx][v]) - top_decile_enrichment(y[idx][q], p[idx][q]))
    out["enrichment_diff"] = {"value": out["validated"]["top_decile_enrichment"]
                              - out["plausible"]["top_decile_enrichment"],
                              "ci": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))]}
    out["pass"] = bool(out["enrichment_diff"]["value"] > 0)
    return out


def calibration_test(d: pd.DataFrame, p: np.ndarray) -> dict:
    y = d.emVar.to_numpy()
    rows = []
    for n in BUDGETS:
        b = budget(p, n)
        obs = int(y[b["indices"]].sum())
        rows.append({"n": n, "expected": round(b["expected"], 1), "interval90": b["interval"], "observed": obs,
                     "inside": b["interval"][0] <= obs <= b["interval"][1]})
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
    rel = [{"decile": int(k), "mean_p": float(p[dec == k].mean()), "observed": float(y[dec == k].mean())}
           for k in range(10)]
    return {"budgets": rows, "reliability": rel, "brier": float(np.mean((p - y) ** 2)),
            "brier_base_rate": float(np.mean((y.mean() - y) ** 2)), "pass": all(r["inside"] for r in rows)}


def direction_test(d: pd.DataFrame) -> dict:
    e = d[d.emVar].copy()
    s = np.sign(e.log2Skew.to_numpy())
    ours, cbp = np.sign(e.ours_dnase.to_numpy()), np.sign(e.cbp_logfc.to_numpy())
    agree = ours == cbp
    acc = lambda pred, m: float((pred[m] == s[m]).mean()) if m.any() else float("nan")   # noqa: E731
    allm = np.ones(len(e), bool)
    return {"emvars": int(len(e)), "agree_share": float(agree.mean()),
            "accuracy_ours_all": acc(ours, allm), "accuracy_chrombpnet_all": acc(cbp, allm),
            "accuracy_when_agree": acc(ours, agree), "accuracy_when_disagree_ours": acc(ours, ~agree),
            "accuracy_when_disagree_chrombpnet": acc(cbp, ~agree)}


def load_training_table(annotated, deltas, cbp_scores, genome, resources="data/annotations") -> pd.DataFrame:
    """One row per (variant, cell type): MPRA labels, both models' features (the ChromBPNet model of the
    row's own cell type), and the annotations recomputed with `Annotator` (umap from the Modal table: same
    formula, `tests` check parity)."""
    from regulome.annotate import Annotator
    a = pd.read_csv(annotated, sep="\t")
    z = np.load(deltas, allow_pickle=True)
    c = np.load(cbp_scores, allow_pickle=True)
    key = pd.DataFrame({"chrom": z["chrom"], "pos": z["pos"], "ref": z["ref"], "alt": z["alt"],
                        "k": np.arange(len(z["pos"]))})
    assert (c["pos"] == z["pos"]).all() and (c["chrom"] == z["chrom"]).all()
    d = a.merge(key, on=["chrom", "pos", "ref", "alt"], how="inner")
    mu = z["deltas"].mean(0)[d.k.to_numpy()]
    tracks = list(z["tracks"])
    d["ours_dnase"] = mu[:, tracks.index("dnase")]
    cbp = {}
    for col in ("logfc", "jsd", "ref_logcounts"):
        cbp[col] = np.where(d.cell_type == "K562", c[f"K562_{col}"][d.k], c[f"HEPG2_{col}"][d.k])
    d["cbp_logfc"] = cbp["logfc"]
    ann = Annotator(genome, resources, umap=None).annotate(d[["chrom", "pos"]])
    ann["umap_k100"] = d.umap_k100.to_numpy()
    d = d.drop(columns=["repeat_frac", "tss_dist", "segdup"]).join(ann[["repeat_frac", "tss_dist", "segdup"]])
    d = pd.concat([d.reset_index(drop=True), model_features(mu, cbp, tracks.index("dnase")),
                   annotation_features(d).drop(columns=["repeat_frac", "umap_k100", "segdup"])], axis=1)
    d["locus_id"] = loci(d.chrom.to_numpy(), d.pos.to_numpy())
    return d


def freeze(dev: pd.DataFrame, lam: float = 1.0) -> dict:
    """Everything decided on chr8: CV AP per spec, the best single-model spec, and the fitted models."""
    y = dev.emVar.to_numpy().astype(float)
    g = dev.locus_id.to_numpy()
    cv = {s: grouped_cv_ap(dev, y, g, f, lam=lam) for s, f in SPECS.items()}
    best_single = max(("ours+annotations", "chrombpnet+annotations"), key=lambda s: cv[s])
    models = {s: Combiner(f, lam).fit(dev, y) for s, f in SPECS.items()}
    return {"cv_ap_chr8": cv, "best_single": best_single, "models": models}


def evaluate(test: pd.DataFrame, frozen: dict, n_boot: int = 1000) -> dict:
    """The pre-registered tests on the held-out chromosome, per cell type."""
    out = {}
    for ct, d in test.groupby("cell_type"):
        d = d.reset_index(drop=True)
        p = {s: m.predict(d) for s, m in frozen["models"].items()}
        y = d.emVar.to_numpy()
        raw = {"ours_abs_dnase": d.ours_abs_dnase.to_numpy(), "cbp_abs_logfc": d.cbp_abs_logfc.to_numpy()}
        out[ct] = {
            "n": int(len(d)), "emvars": int(y.sum()), "base_rate": float(y.mean()),
            "ap": {**{s: average_precision(y, v) for s, v in p.items()},
                   **{f"raw:{k}": average_precision(y, v) for k, v in raw.items()}},
            "ensemble_test": bootstrap_diff(d, p["combined"], p[frozen["best_single"]], n_boot),
            "raw_models": bootstrap_diff(d, raw["cbp_abs_logfc"], raw["ours_abs_dnase"], n_boot),
            "calibration": calibration_test(d, p["combined"]),
            "trust": trust_test(d, p["combined"], n_boot),
            "direction": direction_test(d),
        }
        e = out[ct]["ensemble_test"]
        out[ct]["ensemble_test"]["pass"] = bool(e["ci"][0] > 0)
    return out


# ---------------------------------------------------------------- serving

class Prioritizer:
    """The shipped combiner with the scorers it was fit on, for the workbench and the CLI.

        pr = Prioritizer.load("bundles/platform-v1", seq_bundle, "data/external/chrombpnet", genome)
        out = pr.score(variants, cell_type="K562")      # p_effect, trust, reasons, direction per variant
        pr.budget(out, 50)                               # top 50 + expected real effects with a 90% interval

    The sequence bundle must be the one whose scores trained the combiner (bundle.json name recorded in
    prioritizer.json); the radius is fixed at the training value (128 bp)."""

    RADIUS = 128

    def __init__(self, combiner: Combiner, seq_bundle, models_dir, genome, annotator=None, device="cpu"):
        self.combiner, self.seq, self.models_dir = combiner, seq_bundle, Path(models_dir)
        self.genome, self.device = genome, device
        self.annotator = annotator
        self._cache: dict = {}

    @classmethod
    def load(cls, root, seq_bundle, models_dir, genome, annotator=None, device="cpu") -> Prioritizer:
        c = Combiner.from_json(json.loads((Path(root) / "prioritizer.json").read_text()))
        want = c.meta.get("sequence_bundle")
        if want and seq_bundle.meta.get("name") != want:
            raise ValueError(f"the combiner was fit on scores from bundle {want!r}, not {seq_bundle.meta.get('name')!r}")
        return cls(c, seq_bundle, models_dir, genome, annotator, device)

    def cell_types(self) -> list[str]:
        return sorted(p.name for p in self.models_dir.iterdir() if (p / "models.json").exists()) \
            if self.models_dir.exists() else []

    def _models(self, cell: str, chrom: str):
        from regulome import chrombpnet as cb
        man = json.loads((self.models_dir / cell / "models.json").read_text())
        folds = cb.held_out_folds(man, chrom) or [int(k) for k in man["folds"]]
        key = (cell, tuple(folds))
        if key not in self._cache:
            self._cache[key] = ([cb.load_pt(self.models_dir / cell / man["folds"][str(k)]["file"], self.device)
                                 for k in folds], folds)
        return self._cache[key]

    def score(self, variants: pd.DataFrame, cell_type: str) -> pd.DataFrame:
        from regulome import chrombpnet as cb
        from regulome.dataset import encode_sequence
        from regulome.variants import CODE
        cell = cell_type.upper()
        has_cell = cell in self.cell_types()
        v = self.seq.score_variants(variants, self.genome, radius=self.RADIUS)
        ok = v.ref_matches_genome.astype(bool).to_numpy()
        mu = v[[f"mu_{t}" for t in self.seq.tracks]].to_numpy(float)
        cbp = {k: np.full(len(v), np.nan) for k in ("logfc", "jsd", "ref_logcounts")}
        v["chrombpnet_folds"] = ""
        if has_cell:
            for chrom, idx in v[ok].groupby("chrom").indices.items():
                rows = np.flatnonzero(ok)[idx]
                models, folds = self._models(cell, chrom)
                seq = encode_sequence(str(self.genome[chrom][:]).upper())
                r = cb.score_variants(models, seq, v.pos.to_numpy()[rows], v.ref.map(CODE).to_numpy()[rows],
                                      v.alt.map(CODE).to_numpy()[rows], device=self.device)
                for k in cbp:
                    cbp[k][rows] = r[k]
                v.loc[rows, "chrombpnet_folds"] = ",".join(map(str, folds))
        ann = self.annotator.annotate(v[["chrom", "pos"]]) if self.annotator is not None else \
            pd.DataFrame({"repeat_frac": np.nan, "umap_k100": np.nan, "tss_dist": np.nan, "segdup": False},
                         index=v.index)
        key = "dnase" if "dnase" in self.seq.tracks else self.seq.tracks[0]
        X = pd.concat([model_features(mu, cbp, self.seq.tracks.index(key)), annotation_features(ann)], axis=1)
        p = self.combiner.predict(X)
        p[~ok] = np.nan
        held = set(self.seq.meta.get("split", {}).get("valid", [])) | {"chr9"}
        labels = [trust_label(cell, u, bool(s), has_cell, c in held)
                  for u, s, c in zip(ann.umap_k100, ann.segdup, v.chrom, strict=True)]
        v["p_effect"] = p
        v["trust"] = [lab if o else "not scored" for (lab, _), o in zip(labels, ok, strict=True)]
        v["trust_reasons"] = ["; ".join(r) for _, r in labels]
        v["cbp_logfc"], v["cbp_jsd"], v["cbp_ref_logcounts"] = cbp["logfc"], cbp["jsd"], cbp["ref_logcounts"]
        dnase = v[f"mu_{key}"].to_numpy(float)
        v["direction"] = np.where(np.isnan(cbp["logfc"]), 0, direction(dnase, np.nan_to_num(cbp["logfc"])))
        for c in ("repeat_frac", "umap_k100", "tss_dist", "segdup"):
            v[c] = ann[c].to_numpy()
        return v

    def budget(self, scored: pd.DataFrame, n: int, level: float = 0.9) -> dict:
        p = scored.p_effect.fillna(-1).to_numpy()
        b = budget(np.where(p < 0, 0, p), min(n, int((p >= 0).sum())), level, self.combiner.tau)
        b["ids"] = scored.iloc[b["indices"]].get("id", pd.Series(b["indices"])).tolist()
        return b


def summary_json(frozen: dict, results: dict) -> str:
    f = {k: v for k, v in frozen.items() if k != "models"}
    f["models"] = {k: m.to_json() for k, m in frozen["models"].items()}
    return json.dumps({"frozen_on_chr8": f, "chr9": results}, indent=1, default=float)
