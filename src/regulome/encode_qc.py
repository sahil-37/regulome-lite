"""ENCODE's own quality numbers for every experiment in one or more manifests.

    regulome encode-qc manifests/k562.tsv manifests/gm12878.tsv manifests/hepg2.tsv --out results/data_qc.json

For each signal track: the experiment's audit categories (ERROR / NOT_COMPLIANT / WARNING) and the
quality metrics ENCODE's pipelines attached to its GRCh38 files: FRiP and IDR reproducibility for
peaks; NRF, PBC1, PBC2 (library complexity), NSC and RSC (strand cross-correlation) and usable reads
for alignments; TSS enrichment for ATAC; SPOT for DNase. Per-replicate values are kept, and
`summary()` reduces them for a README table (worst replicate for depth and complexity, best file for
FRiP and peak counts).
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

from regulome.encode import Encode

METRICS = {"frip", "reproducible_peaks", "rescue_ratio", "self_consistency_ratio", "NRF", "PBC1", "PBC2", "NSC",
           "RSC", "tss_enrichment", "usable_fragments", "mapped_reads", "spot1_score"}


def experiment_qc(client: Encode, accession: str, assembly: str = "GRCh38") -> dict:
    e = client.get(f"/experiments/{accession}/")
    audit = {lvl: sorted({x["category"] for x in e.get("audit", {}).get(lvl, [])})
             for lvl in ("ERROR", "NOT_COMPLIANT", "WARNING")}
    files = client.get("/search/", type="File", dataset=f"/experiments/{accession}/", assembly=assembly,
                       status="released", limit="all", frame="embedded")["@graph"]
    metrics = defaultdict(list)
    for f in files:
        for q in f.get("quality_metrics", []):
            if isinstance(q, dict):
                for k, v in q.items():
                    if k in METRICS and isinstance(v, int | float):
                        metrics[f"{k}|{f['output_type']}"].append(v)
    return {"audit": audit, "metrics": dict(metrics)}


def manifest_qc(manifests: dict[str, pd.DataFrame], client: Encode | None = None, log=print) -> list[dict]:
    client = client or Encode()
    rows = []
    for cell, m in manifests.items():
        for r in m[m.role == "signal"].itertuples():
            q = experiment_qc(client, r.experiment)
            rows.append({"cell": cell, "track": r.track, "experiment": r.experiment, "assay": r.assay,
                         "replicates": str(r.biological_replicates), "lab": getattr(r, "lab", ""), **q})
            log(f"{cell:8s} {r.track:8s} {r.experiment} errors {q['audit']['ERROR'] or '-'}")
    return rows


def _pick(metrics: dict, key: str, agg):
    v = [x for k, xs in metrics.items() if k.split("|")[0] == key for x in xs]
    return agg(v) if v else None


def summary(row: dict) -> dict:
    m = row["metrics"]
    return {"frip": _pick(m, "frip", max), "reproducible_peaks": _pick(m, "reproducible_peaks", max),
            "usable_reads_min": _pick(m, "usable_fragments", min), "NRF_min": _pick(m, "NRF", min),
            "PBC1_min": _pick(m, "PBC1", min), "NSC_min": _pick(m, "NSC", min), "RSC_min": _pick(m, "RSC", min),
            "tss_enrichment": _pick(m, "tss_enrichment", min), "spot": _pick(m, "spot1_score", max)}
