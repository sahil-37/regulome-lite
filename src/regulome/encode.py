"""Resolve a track config to exact ENCODE files (a manifest).

    cfg = yaml.safe_load(open("configs/k562.yaml"))
    manifest = build_manifest(cfg)            # DataFrame, one row per file
    manifest.to_csv("manifests/k562.tsv", sep="\t", index=False)

Selection rules (pure functions below, unit-tested without network):
  experiment: released, unperturbed, matching cell type / assay / target. Ranked by fewest ERROR
              audits, fewest NOT_COMPLIANT, most biological replicates, most recent release.
  signal:     bigWig of the configured output_type, GRCh38, released, from the experiment's
              default analysis, with the most biological replicates (the pooled track).
  peaks:      the default analysis's preferred_default narrowPeak bed; falls back through
              PEAK_PRIORITY when no file is flagged.
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

BASE = "https://www.encodeproject.org"
HEADERS = {"Accept": "application/json", "User-Agent": "regulome-lite/0.1 (research portfolio)"}
PEAK_PRIORITY = ["conservative IDR thresholded peaks", "IDR thresholded peaks", "pseudoreplicated peaks",
                 "replicated peaks", "peaks"]
MANIFEST_COLS = ["track", "role", "accession", "experiment", "assay", "target", "output_type", "file_format",
                 "biological_replicates", "analysis", "file_size", "md5sum", "url", "lab"]


class Encode:
    def __init__(self, base: str = BASE, retries: int = 4):
        self.base, self.retries = base, retries
        self.s = requests.Session()
        self.s.headers.update(HEADERS)

    def get(self, path: str, **params) -> dict:
        for attempt in range(self.retries):
            r = self.s.get(self.base + path, params={"format": "json", **params}, timeout=60)
            if r.status_code == 404 and path.startswith("/search/"):
                return {"@graph": []}          # ENCODE answers 404 for an empty search
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r.json()
            time.sleep(2 ** attempt)
        r.raise_for_status()
        return r.json()

    def experiments(self, cell_type: str, assay: str, target: str | None = None) -> list[dict]:
        params = {"type": "Experiment", "status": "released", "perturbed": "false", "limit": "all",
                  "biosample_ontology.term_name": cell_type, "assay_title": assay,
                  "field": ["accession", "assay_title", "target.label", "audit", "date_released",
                            "replicates.biological_replicate_number", "default_analysis", "lab.title"]}
        if target:
            params["target.label"] = target
        return self.get("/search/", **params)["@graph"]

    def experiment(self, accession: str) -> dict:
        return self.get(f"/experiments/{accession}/")

    def file(self, accession: str) -> dict:
        return self.get(f"/files/{accession}/")


# --------------------------------------------------------------------------- pure selection rules
def _n_reps(exp: dict) -> int:
    return len({r.get("biological_replicate_number") for r in exp.get("replicates", [])})


def rank_key(exp: dict) -> tuple:
    a = exp.get("audit", {})
    return (len(a.get("ERROR", [])), len(a.get("NOT_COMPLIANT", [])), -_n_reps(exp))


def choose_experiment(exps: list[dict]) -> dict:
    """Best experiment by rank_key; ties go to the most recently released (then accession)."""
    if not exps:
        raise LookupError("no matching experiment")
    by_recency = sorted(exps, key=lambda e: (e.get("date_released", ""), e["accession"]), reverse=True)
    return sorted(by_recency, key=rank_key)[0]       # stable: keeps recency order within ties


def _analysis_ids(f: dict) -> set[str]:
    return {a if isinstance(a, str) else a.get("@id") for a in f.get("analyses", [])}


def _default_files(exp: dict, assembly: str) -> list[dict]:
    default = exp.get("default_analysis")
    out = []
    for f in exp.get("files", []):
        if not isinstance(f, dict) or f.get("status") != "released" or f.get("assembly") != assembly:
            continue
        if default and default not in _analysis_ids(f):
            continue
        out.append(f)
    return out


def choose_signal(exp: dict, output_type: str, assembly: str = "GRCh38") -> dict:
    fs = [f for f in _default_files(exp, assembly)
          if f.get("file_format") == "bigWig" and f.get("output_type") == output_type]
    if not fs:
        raise LookupError(f"{exp['accession']}: no {output_type!r} bigWig in the default analysis")
    return max(fs, key=lambda f: (len(f.get("biological_replicates", [])), f.get("file_size", 0)))


def replicate_signals(exp: dict, output_type: str, assembly: str = "GRCh38") -> list[dict]:
    """The default analysis's single-biological-replicate bigWigs of `output_type` (for replicate ceilings)."""
    return sorted([f for f in _default_files(exp, assembly)
                   if f.get("file_format") == "bigWig" and f.get("output_type") == output_type
                   and len(f.get("biological_replicates", [])) == 1],
                  key=lambda f: f["biological_replicates"][0])


def choose_peaks(exp: dict, assembly: str = "GRCh38") -> dict | None:
    fs = [f for f in _default_files(exp, assembly) if f.get("file_format") == "bed"]
    flagged = [f for f in fs if f.get("preferred_default") and f.get("output_type") in PEAK_PRIORITY]
    if flagged:
        return max(flagged, key=lambda f: len(f.get("biological_replicates", [])))
    for ot in PEAK_PRIORITY:
        c = [f for f in fs if f.get("output_type") == ot]
        if c:
            return max(c, key=lambda f: len(f.get("biological_replicates", [])))
    return None


def file_row(f: dict, track: str, role: str, exp: dict | None = None) -> dict[str, Any]:
    tgt = (exp or {}).get("target") or {}
    return {
        "track": track, "role": role, "accession": f["accession"],
        "experiment": (exp or {}).get("accession", ""), "assay": (exp or {}).get("assay_title", ""),
        "target": tgt.get("label", "") if isinstance(tgt, dict) else "",
        "output_type": f.get("output_type", ""), "file_format": f.get("file_format", ""),
        "biological_replicates": ",".join(str(r) for r in f.get("biological_replicates", [])),
        "analysis": ",".join(sorted(_analysis_ids(f))), "file_size": int(f.get("file_size", 0)),
        "md5sum": f.get("md5sum", ""), "url": BASE + f["href"],
        "lab": ((exp or {}).get("lab") or {}).get("title", "") if isinstance((exp or {}).get("lab"), dict) else "",
    }


# --------------------------------------------------------------------------- manifest
def build_manifest(cfg: dict, client: Encode | None = None, log=print) -> pd.DataFrame:
    enc = client or Encode()
    asm = cfg.get("assembly", "GRCh38")
    rows = []
    for t in cfg["tracks"]:
        if t.get("experiment"):
            acc = t["experiment"]
        else:
            hits = enc.experiments(cfg["cell_type"], t["assay"], t.get("target"))
            acc = choose_experiment(hits)["accession"]
        exp = enc.experiment(acc)
        sig = choose_signal(exp, t["output_type"], asm)
        if len(sig.get("biological_replicates", [])) < _n_reps(exp):
            log(f"WARNING {t['name']}: {sig['accession']} covers replicates {sig.get('biological_replicates')}"
                f" of {_n_reps(exp)}; no pooled track. Consider pinning another experiment.")
        rows.append(file_row(sig, t["name"], "signal", exp))
        pk = choose_peaks(exp, asm)
        if pk is not None:
            rows.append(file_row(pk, t["name"], "peaks", exp))
        log(f"{t['name']:8s} {acc}  signal {sig['accession']} ({sig['file_size'] / 1e9:.2f} GB)"
            f"  peaks {pk['accession'] if pk else '-'}")
    for name, acc in (cfg.get("references") or {}).items():
        rows.append(file_row(enc.file(acc), name, "reference"))
    return pd.DataFrame(rows, columns=MANIFEST_COLS)
