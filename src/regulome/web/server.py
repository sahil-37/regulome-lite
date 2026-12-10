"""The workbench server: a FastAPI app over model bundles, run locally.

    regulome ui --bundles bundles --genome data/genome --measured data/k562_dev     # http://127.0.0.1:8000
    regulome ui ... --allow-spend        # also lets the Retrain page launch paid Modal runs

Endpoints (JSON unless noted):

    GET  /api/config                     bundles, loaded chromosomes, ATAC presets, example loci, flags
    GET  /api/evidence                   measured tier and risk-coverage results behind the variant page
    POST /api/predict/locus              mean and seed spread per track for one window (+ measured, if local)
    POST /api/predict/locus/export       the same as a zip of bigWigs (one per track) or an .npz
    POST /api/predict/variants           score SNVs (multipart: VCF file and/or pasted text); with `cell_type`,
                                         research mode: probability of an effect, trust label, budget
    POST /api/predict/variant-overlay    reference vs alternate prediction around one variant
    POST /api/retrain                    start `modal run modal_app/train.py::retrain`; server-sent events
    GET  /api/retrain/stream             re-attach to the running (or last) job's events
    GET  /api/retrain/results            past retraining decisions (results/*.json)

The server binds to 127.0.0.1 by default and reads local paths (ATAC bigWigs, dataset directories): it
is meant for the machine it runs on, not for a shared host.

Retraining spends Modal credit. The page's default is the dry run (pre-flight checks and a cost
estimate, under $0.01 of CPU). A paid run needs the server to be started with --allow-spend and the
request to repeat the run's tag as confirmation. The job is not killed when the browser disconnects:
the local `modal run` process owns the remote run, so stopping it would stop the training it paid for.
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import re
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from regulome.genome import Genome  # noqa: F401  (re-exported: tests and callers use server.Genome)

STATIC = Path(__file__).parent / "static"
MAX_VARIANTS = 5000                      # one request; CPU scoring is ~10-50 variants/s per seed
MAX_PRIORITIZE = 2000                    # research mode adds ChromBPNet (4 passes of a 2 kb model per variant)
_TEXT_VARIANT = re.compile(r"^\s*(\S+):\s*([\d,]+)\s+([ACGTacgt])\s*>\s*([ACGTacgt])\s*$")
_SAFE_PATH = re.compile(r"^[A-Za-z0-9_./-]+$")
_CHECK_LINE = re.compile(r"^\s*\[(ok  |FAIL|warn)\]\s+(.+?)\s{2,}(.*)$")
_ESTIMATE = re.compile(r"^estimate: .*?~ \$([\d.]+)")

EXAMPLES = [
    {"label": "MYC promoter (chr8, validation)", "chrom": "chr8", "center": 127_736_231,
     "why": "held out from training, but used to choose models, so not a clean test"},
    {"label": "PVT1 promoter (chr8, validation)", "chrom": "chr8", "center": 127_794_533,
     "why": "held out from training"},
    {"label": "ABL1 promoter (chr9, test)", "chrom": "chr9", "center": 130_714_000,
     "why": "the test chromosome: held out from training and from model choices"},
    {"label": "Strongest H3K4me3 on chr21 (training)", "chrom": "chr21", "center": 43_719_392,
     "why": "a training chromosome with measured tracks to compare: agreement shows fit, not generalization"},
]


# ---------------------------------------------------------------------------------- inputs
def _split_of(meta: dict, chrom: str) -> str:
    sp = meta.get("split", {})
    if chrom in sp.get("train", []):
        return "train"
    if chrom in sp.get("valid", []):
        return "validation"
    if chrom in sp.get("test", []) or chrom == "chr9":       # chr9 is the repo-wide test chromosome
        return "test"
    return "not in split"


SPLIT_NOTE = {"train": "This chromosome was in training: agreement here shows fit, not generalization.",
              "validation": "Validation chromosome: held out from training but used to choose models.",
              "test": "Test chromosome: held out from training and from model choices.",
              "not in split": "This sequence is outside the training split."}


def _floats(a, nd: int = 4):
    """JSON-safe floats (NaN -> None), rounded to keep responses small."""
    a = np.asarray(a, dtype=float)
    out = np.round(a, nd).tolist()
    if np.isnan(a).any():
        def fix(x):
            return [fix(v) for v in x] if isinstance(x, list) else (None if isinstance(x, float) and math.isnan(x)
                                                                       else x)
        out = fix(out)
    return out


# ---------------------------------------------------------------------------------- requests
class LocusRequest(BaseModel):
    bundle: str
    chrom: str | None = None
    center: int | None = Field(None, ge=0)
    sequence: str | None = None
    atac: str | None = None


class ExportRequest(LocusRequest):
    format: str = Field("bigwig", pattern="^(bigwig|npz)$")


class OverlayRequest(BaseModel):
    bundle: str
    chrom: str
    pos: int = Field(..., ge=1)
    ref: str = Field(..., pattern="^[ACGTacgt]$")
    alt: str = Field(..., pattern="^[ACGTacgt]$")
    flank_bins: int = Field(64, ge=4, le=180)


class RetrainRequest(BaseModel):
    config: str = "mini"
    init_from: str = "runs/final/final_100k"
    incumbent: str = "runs/final/final_100k"
    seeds: str = Field("0,1,2", pattern=r"^\d{1,3}(,\d{1,3}){0,7}$")
    freeze_steps: int = Field(1000, ge=0, le=200_000)
    steps: int = Field(5000, ge=100, le=200_000)
    lr: float = Field(3e-4, gt=0, lt=1e-2)
    aux_dropout: float = Field(0.0, ge=0, lt=1)
    manifest: str = "manifests/k562.tsv"
    kind: str = Field("sequence", pattern=r"^(sequence|dna\+atac)$")
    tag: str = Field("retrain", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    go: bool = False
    confirm: str = ""


# ---------------------------------------------------------------------------------- retraining job
class Job:
    """One `modal run` process; its output is kept so a page can re-attach after a reload."""

    def __init__(self, cmd: list[str], cwd: Path, go: bool, tag: str, log_path: Path | None):
        self.cmd, self.cwd, self.go, self.tag, self.log_path = cmd, cwd, go, tag, log_path
        self.events: list[dict] = []
        self.done = False
        self.code: int | None = None
        self.started = time.time()
        self.cond = asyncio.Condition()

    def summary(self) -> dict:
        return {"tag": self.tag, "go": self.go, "done": self.done, "code": self.code, "started": self.started,
                "command": " ".join(self.cmd[1:])}

    async def _emit(self, ev: dict):
        async with self.cond:
            self.events.append(ev)
            self.cond.notify_all()

    async def run(self):
        await self._emit({"type": "start", **self.summary()})
        log = open(self.log_path, "w") if self.log_path else None            # noqa: SIM115
        try:
            proc = await asyncio.create_subprocess_exec(*self.cmd, cwd=str(self.cwd),
                                                        stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT)
            async for raw in proc.stdout:
                line = raw.decode(errors="replace").rstrip()
                if log:
                    log.write(line + "\n")
                    log.flush()
                await self._emit(_classify(line))
            self.code = await proc.wait()
        except OSError as e:
            await self._emit({"type": "log", "line": f"could not start modal: {e}"})
            self.code = -1
        finally:
            if log:
                log.close()
        result = None
        path = self.cwd / "results" / f"{self.tag}.json"
        if self.go and path.exists() and path.stat().st_mtime >= self.started:
            result = _decision_summary(self.tag, json.loads(path.read_text()))
        self.done = True
        await self._emit({"type": "done", "code": self.code, "result": result})

    async def stream(self):
        i = 0
        while True:
            async with self.cond:
                while i >= len(self.events):
                    await self.cond.wait()
                batch = self.events[i:]
            for ev in batch:
                yield f"data: {json.dumps(ev)}\n\n"
                if ev["type"] == "done":
                    return
            i += len(batch)


def _classify(line: str) -> dict:
    m = _CHECK_LINE.match(line)
    if m:
        status = {"ok  ": "ok", "FAIL": "fail", "warn": "warn"}[m.group(1)]
        return {"type": "check", "status": status, "check": m.group(2).strip(), "detail": m.group(3), "line": line}
    m = _ESTIMATE.match(line)
    if m:
        return {"type": "estimate", "usd": float(m.group(1)), "line": line}
    if line.startswith(("PROMOTE", "KEEP INCUMBENT")):
        return {"type": "decision", "promote": line.startswith("PROMOTE"), "line": line}
    return {"type": "log", "line": line}


def _decision_summary(tag: str, rec: dict) -> dict:
    d = rec["decision"]
    return {"tag": tag, "promote": d["promote"], "reasons": d["reasons"], "chrom": rec.get("chrom"),
            "init_from": rec.get("init_from"), "incumbent": d.get("incumbent_ceiling_fraction_32bp"),
            "mean": d["ceiling_fraction_32bp_mean"], "range": d["ceiling_fraction_32bp_range"],
            "per_seed": {s: {"share": r["ceiling_fraction_32bp"], "verdict": r.get("verdict"),
                             "gain": r.get("gain"), "calibration_failures": len(r["calibration_failures"])}
                         for s, r in d["per_seed"].items()}}


def _modal_binary() -> str | None:
    found = shutil.which("modal")
    if found:
        return found
    sibling = Path(sys.executable).parent / "modal"
    return str(sibling) if sibling.exists() else None


def find_repo(start: Path | None = None) -> Path | None:
    """The regulome-lite checkout (has modal_app/train.py): from the working directory, then the package."""
    for base in (start or Path.cwd(), Path(__file__).resolve()):
        for p in [base, *base.parents]:
            if (p / "modal_app" / "train.py").exists():
                return p
    return None


# ---------------------------------------------------------------------------------- app
def create_app(bundles_dir="bundles", genome=("data/genome",), measured=None, atac_presets=None,
               device: str = "auto", allow_spend: bool = False, repo=None,
               chrombpnet_dir="data/external/chrombpnet", annotations="data/annotations",
               umap: str | None = "remote") -> FastAPI:
    from regulome.bundle import Bundle, parse_variant, read_vcf

    bundles_dir = Path(bundles_dir)
    gen = Genome([g for g in genome if Path(g).exists()])
    measured = Path(measured) if measured and Path(measured).exists() else None
    presets = dict(atac_presets or {})
    if measured is not None:
        presets.setdefault(f"{measured.name} (local dataset)", str(measured))
    repo = Path(repo) if repo else find_repo()
    measured_meta = json.loads((measured / "meta.json").read_text()) if measured else None

    app = FastAPI(title="regulome workbench", docs_url="/api/docs", openapi_url="/api/openapi.json")
    cache: dict[str, Bundle] = {}
    lock = threading.Lock()
    state: dict = {"job": None}

    def bundle(name: str) -> Bundle:
        root = bundles_dir / name
        if not _SAFE_PATH.match(name) or ".." in name or not (root / "bundle.json").exists():
            raise HTTPException(404, f"no bundle {name!r} in {bundles_dir}")
        with lock:
            if name not in cache:
                cache[name] = Bundle.load(root, device)
            return cache[name]

    platform_root = bundles_dir / "platform-v1"
    chrombpnet_dir = Path(chrombpnet_dir)

    def platform_info() -> dict | None:
        f = platform_root / "prioritizer.json"
        if not f.exists():
            return None
        spec = json.loads(f.read_text())
        meta, recal = spec.get("meta", {}), spec.get("recalibration") or {}
        cells = sorted(p.parent.name for p in chrombpnet_dir.glob("*/models.json")) if chrombpnet_dir.exists() else []
        names = {}
        for c in cells:
            m = json.loads((chrombpnet_dir / c / "models.json").read_text())
            names[c] = m.get("biosample") or m.get("cell_type") or c
        return {"cell_types": [{"key": c, "name": names[c], "validated": c in meta.get("validated_cell_types", [])}
                               for c in cells],
                "sequence_bundle": meta.get("sequence_bundle"), "spec": meta.get("spec"),
                "gates": meta.get("gates"), "chr9_calibration": meta.get("chr9_calibration"),
                "trained_on": meta.get("trained_on"), "validated_on": meta.get("validated_on"),
                "recalibration": {"tau": recal.get("tau"), "fit_on": recal.get("fit_on")} if recal else None}

    def prioritizer():
        from regulome.prioritize import Prioritizer
        info = platform_info()
        if info is None:
            raise HTTPException(400, "research mode is not set up: bundles/platform-v1/prioritizer.json is missing "
                                     "(scripts/platform_phase1.py)")
        with lock:
            if "_prioritizer" not in cache:
                from regulome.annotate import UMAP_URL, Annotator
                from regulome.train import pick_device
                soft = Genome([g for g in genome if Path(g).exists()], upper=False)      # repeats are lowercase
                ann = Annotator(soft, annotations, umap=UMAP_URL if umap == "remote" else (None if umap in (None, "none") else umap))
                name = info["sequence_bundle"]
                root = next((d for d in sorted(bundles_dir.glob("*/bundle.json"))
                             if json.loads(d.read_text()).get("name") == name), None)
                if root is None:
                    raise HTTPException(400, f"research mode needs sequence bundle {name!r} under {bundles_dir}")
                seq = Bundle.load(root.parent, device)
                cache["_prioritizer"] = Prioritizer.load(platform_root, seq, chrombpnet_dir, gen, ann,
                                                         pick_device(device))
            return cache["_prioritizer"]

    def bundle_info(root: Path) -> dict:
        m = json.loads((root / "bundle.json").read_text())
        return {k: m.get(k) for k in ("name", "kind", "description", "tracks", "aux", "seq_len", "bin_size",
                                       "evaluation", "notes", "variant_tiers", "split")} | {
            "dir": root.name, "seeds": len(m["checkpoints"])}

    def resolve_atac(value: str | None):
        if not value:
            return None
        value = presets.get(value, value)
        if value.startswith(("http://", "https://")) or Path(value).exists():
            return value
        raise HTTPException(400, f"ATAC input not found: {value}")

    def check_chrom(chrom: str | None):
        if chrom not in gen:
            raise HTTPException(400, f"{chrom!r} is not in the loaded genome ({', '.join(gen.keys()) or 'none'}): "
                                     "start the server with --genome pointing at a FASTA that has it")

    def measured_slice(chrom: str, start: int, end: int, tracks: list[str], bin_size: int):
        if measured_meta is None or measured_meta.get("bin_size") != bin_size:
            return None
        f = measured / "targets" / f"{chrom}.npy"
        if not f.exists():
            return None
        arr = np.load(f, mmap_mode="r")
        names = measured_meta["tracks"]
        lo, hi = start // bin_size, end // bin_size
        out = {}
        for t in tracks:
            if t in names:
                v = np.full(hi - lo, np.nan, np.float32)
                a, b = max(lo, 0), min(hi, len(arr))
                if b > a:
                    v[a - lo:b - lo] = arr[a:b, names.index(t)]
                out[t] = _floats(v, 3)
        return out or None

    def locus(req: LocusRequest) -> tuple[Bundle, dict]:
        b = bundle(req.bundle)
        atac = resolve_atac(req.atac)
        if b.kind == "dna+atac" and atac is None:
            raise HTTPException(400, "this bundle is DNA + ATAC: choose an ATAC preset or give a bigWig")
        try:
            if req.sequence:
                seq = "".join(x.strip() for x in req.sequence.splitlines() if x.strip() and not x.startswith(">"))
                if atac is not None:
                    raise HTTPException(400, "a pasted sequence has no genomic position, so ATAC can't be read "
                                             "for it: use a genomic locus with DNA + ATAC bundles")
                return b, b.predict_locus(sequence=seq)
            check_chrom(req.chrom)
            if req.center is None:
                raise HTTPException(400, "give a center position")
            start = (req.center - b.seq_len // 2) // b.bin_size * b.bin_size      # bins line up with datasets
            return b, b.predict_locus(genome=gen, chrom=req.chrom, start=start, atac=atac)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    # ------------------------------------------------------------------ read-only
    @app.get("/api/config")
    def config():
        roots = sorted(p.parent for p in bundles_dir.glob("*/bundle.json")) if bundles_dir.exists() else []
        roots = [r for r in roots if r.name != "platform-v1"]
        configs = sorted(p.stem for p in (repo / "configs" / "train").glob("*.yaml")) if repo else []
        return {"bundles": [bundle_info(r) for r in roots], "genome": gen.lengths(), "genome_files": gen.files,
                "atac_presets": sorted(presets), "measured": measured.name if measured else None,
                "measured_chroms": sorted(p.stem for p in (measured / "targets").glob("*.npy")) if measured else [],
                "examples": [e for e in EXAMPLES if e["chrom"] in gen], "allow_spend": allow_spend,
                "modal": _modal_binary() is not None, "repo": str(repo) if repo else None,
                "train_configs": configs, "max_variants": MAX_VARIANTS, "research_mode": platform_info(),
                "max_prioritize": MAX_PRIORITIZE}

    @app.get("/api/evidence")
    def evidence():
        out = {}
        if repo and (repo / "results" / "variant_tiers.json").exists():
            out["tiers"] = json.loads((repo / "results" / "variant_tiers.json").read_text())
        if repo and (repo / "results" / "uq_test_chr9.json").exists():
            d = json.loads((repo / "results" / "uq_test_chr9.json").read_text())
            out["risk_coverage"] = {cell: {"chrom": "chr9", "n": v["n"], "emvar": v["emvar"], "rows": [
                r for r in v["risk_coverage"] if r["gate"] in ("abs_mu", "random", "sd")]} for cell, v in d.items()}
        return out

    # ------------------------------------------------------------------ locus
    @app.post("/api/predict/locus")
    def predict_locus(req: LocusRequest):
        b, res = locus(req)
        split = _split_of(b.meta, res["chrom"]) if not req.sequence else "not in split"
        out = {k: res[k] for k in ("bundle", "chrom", "start", "end", "bin_size", "tracks", "seeds", "units")}
        out |= {"mean": _floats(res["mean"].T), "std": _floats(res["std"].T) if "std" in res else None,
                "note": res.get("note"), "split": split, "split_note": SPLIT_NOTE[split],
                "input": {"start": res["start"] - b.crop * b.bin_size, "length": b.seq_len},
                "measured": None if req.sequence else measured_slice(res["chrom"], res["start"], res["end"],
                                                                     res["tracks"], res["bin_size"])}
        if b.kind == "dna+atac":
            out["aux"] = req.atac
        return out

    @app.post("/api/predict/locus/export")
    def export_locus(req: ExportRequest):
        import tempfile
        b, res = locus(req)
        stem = f"{res['bundle']}_{res['chrom']}_{res['start']}"
        if req.format == "npz":
            buf = io.BytesIO()
            np.savez_compressed(buf, mean=res["mean"], std=res.get("std", np.zeros(0)),
                                tracks=np.array(res["tracks"]), chrom=res["chrom"], start=res["start"],
                                end=res["end"], bin_size=res["bin_size"], units=res["units"])
            return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/octet-stream",
                                     headers={"Content-Disposition": f'attachment; filename="{stem}.npz"'})
        with tempfile.TemporaryDirectory() as tmp:
            paths = b.export(res, Path(tmp) / f"{stem}.bw")
            if "std" in res:
                paths += b.export(res, Path(tmp) / f"{stem}.bw", "std")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for p in paths:
                    z.write(p, p.name)
                z.writestr("README.txt", f"{res['bundle']} prediction, {res['chrom']}:{res['start']}-{res['end']}, "
                           f"{res['bin_size']} bp bins, {res['units']}.\n<track>.bw is the mean over "
                           f"{res['seeds']} seed(s); <track>.std.bw the spread across seeds (not a calibrated "
                           "error bar).\n")
        return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{stem}.zip"'})

    # ------------------------------------------------------------------ variants
    @app.post("/api/predict/variants")
    def predict_variants(bundle_name: Annotated[str, Form(alias="bundle")], text: Annotated[str, Form()] = "",
                         radius: Annotated[int, Form()] = 128, file: Annotated[UploadFile | None, File()] = None,
                         cell_type: Annotated[str, Form()] = "", budget: Annotated[int, Form()] = 50):
        b = bundle(bundle_name)
        if b.kind != "sequence":
            raise HTTPException(400, "variant scoring needs a sequence-only bundle: a DNA + ATAC model reads ATAC "
                                     "measured on the reference allele, so it can't score the alternate one")
        if radius not in (32, 64, 128, 256, 512):
            raise HTTPException(400, "radius must be one of 32, 64, 128, 256, 512 bp")
        body = text + ("\n" + file.file.read().decode(errors="replace") if file is not None else "")
        rows, vcf_lines, bad = [], [], 0
        for line in body.splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            m = _TEXT_VARIANT.match(line)
            if m:
                rows.append(parse_variant(f"{m.group(1)}:{m.group(2)} {m.group(3)}>{m.group(4)}"))
            elif len(line.split()) >= 5:
                vcf_lines.append(line)
            else:
                bad += 1
        v = pd.concat([pd.DataFrame(rows, columns=["chrom", "pos", "id", "ref", "alt"]),
                       read_vcf("\n".join(vcf_lines) + "\n") if vcf_lines else None], ignore_index=True)
        n_vcf = sum(len(x.split()[4].split(",")) for x in vcf_lines)
        skipped = bad + n_vcf - (len(v) - len(rows))
        if v.empty:
            raise HTTPException(400, "no SNVs found: one per line as 'chr8:127736200 G>A', or VCF records "
                                     "(indels are skipped)")
        if len(v) > MAX_VARIANTS:
            raise HTTPException(413, f"{len(v):,} variants: at most {MAX_VARIANTS:,} per request on CPU")
        v = v.drop_duplicates(["chrom", "pos", "ref", "alt"]).reset_index(drop=True)
        research = None
        if cell_type:
            if len(v) > MAX_PRIORITIZE:
                raise HTTPException(413, f"{len(v):,} variants: research mode takes at most {MAX_PRIORITIZE:,} "
                                         "per request")
            pr = prioritizer()
            if b.meta["name"] != pr.combiner.meta.get("sequence_bundle"):
                raise HTTPException(400, f"research mode uses bundle {pr.combiner.meta.get('sequence_bundle')!r}, "
                                         "whose scores the combiner was fit on")
            if not _SAFE_PATH.match(cell_type) or cell_type.upper() not in pr.cell_types():
                raise HTTPException(400, f"no ChromBPNet model for {cell_type!r} here; fetch one with "
                                         "`regulome chrombpnet fetch <K562|HEPG2|ENCSR...>`")
            radius = pr.RADIUS
        try:
            out = pr.score(v, cell_type) if cell_type else b.score_variants(v, gen, radius=radius)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        out.loc[~out.chrom.isin(list(gen.keys())), "tier"] = "chromosome not loaded"
        out["split"] = [_split_of(b.meta, c) for c in out.chrom]
        tiers = b.meta.get("variant_tiers")
        key = f"mu_{tiers['track']}" if tiers else "top_effect"
        if cell_type:
            key = "p_effect"
            out = out.sort_values("p_effect", ascending=False, na_position="last").reset_index(drop=True)
            bud = pr.budget(out, max(1, min(budget, len(out))))
            research = {"cell_type": cell_type.upper(), "budget": {k: bud[k] for k in ("n", "expected", "interval",
                                                                                       "level")},
                        "trust": out.trust.value_counts().to_dict(),
                        "umap": "unknown" if out.umap_k100.isna().all() else "computed",
                        "meaning": "p_effect: probability of a significant allelic effect in an MPRA in this cell "
                                   "type (Siraj et al. 2024 emVar), from a combiner fit on chr8 and tested on chr9"}
            out["in_budget"] = out.index < bud["n"]
        else:
            out = out.reindex(out[key].abs().sort_values(ascending=False, na_position="last").index)
        records = json.loads(out.to_json(orient="records", double_precision=5))
        return {"bundle": b.meta["name"], "bundle_dir": bundle_name, "tracks": b.tracks, "seeds": len(b.models),
                "radius": radius,
                "rank_by": key, "tiers": tiers, "notes": b.meta.get("notes", []), "skipped": int(skipped),
                "rows": records, "n": len(records), "research": research,
                "on_training_chroms": int((out.split == "train").sum())}

    @app.post("/api/predict/variant-overlay")
    def variant_overlay(req: OverlayRequest):
        from regulome.dataset import encode_sequence
        b = bundle(req.bundle)
        if b.kind != "sequence":
            raise HTTPException(400, "reference vs alternate needs a sequence-only bundle")
        check_chrom(req.chrom)
        p0 = req.pos - 1
        start = p0 - b.seq_len // 2                         # the variant sits where the scorer puts it
        codes = b.window(gen, req.chrom, start)
        c = b.seq_len // 2
        ref, alt = req.ref.upper(), req.alt.upper()
        if codes[c] != encode_sequence(ref)[0]:
            got = str(gen[req.chrom][p0:p0 + 1]) if 0 <= p0 < len(gen[req.chrom]) else "?"
            raise HTTPException(400, f"reference allele {ref} does not match the genome ({got}) at "
                                     f"{req.chrom}:{req.pos}")
        alt_codes = codes.copy()
        alt_codes[c] = encode_sequence(alt)[0]
        r, a = b.predict_codes(codes), b.predict_codes(alt_codes)       # [seeds, bins, tracks]
        out_start = start + b.crop * b.bin_size
        vb = (p0 - out_start) // b.bin_size
        lo, hi = max(vb - req.flank_bins, 0), min(vb + req.flank_bins + 1, r.shape[1])
        d = np.log1p(a) - np.log1p(r)                                   # per seed, the scorer's scale
        return {"bundle": b.meta["name"], "chrom": req.chrom, "pos": req.pos, "ref": ref, "alt": alt,
                "tracks": b.tracks, "bin_size": b.bin_size, "start": out_start + lo * b.bin_size,
                "variant_bin": vb - lo, "units": "training bigWig units",
                "ref_mean": _floats(r.mean(0)[lo:hi].T), "alt_mean": _floats(a.mean(0)[lo:hi].T),
                "delta_log1p_bin": _floats(d.mean(0)[vb].T), "split": _split_of(b.meta, req.chrom)}

    # ------------------------------------------------------------------ retraining
    @app.get("/api/retrain/results")
    def retrain_results():
        if not repo:
            return []
        out = []
        for p in sorted((repo / "results").glob("*.json")):
            try:
                rec = json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(rec, dict) and "decision" in rec and "preflight" in rec:
                out.append(_decision_summary(p.stem, rec) | {"modified": p.stat().st_mtime})
        return sorted(out, key=lambda r: -r["modified"])

    @app.post("/api/retrain")
    async def retrain(req: RetrainRequest):
        if not repo:
            raise HTTPException(400, "no regulome-lite checkout found (modal_app/train.py): start the server "
                                     "from the repository or pass --repo")
        modal = _modal_binary()
        if not modal:
            raise HTTPException(400, "the modal CLI is not installed in this environment (pip install modal)")
        configs = {p.stem for p in (repo / "configs" / "train").glob("*.yaml")}
        if req.config not in configs:
            raise HTTPException(400, f"unknown config {req.config!r}: one of {sorted(configs)}")
        for name in ("init_from", "incumbent", "manifest"):
            val = getattr(req, name)
            if val and (not _SAFE_PATH.match(val) or ".." in val or val.startswith("/")):
                raise HTTPException(400, f"{name} must be a relative path inside the volume or repository")
        if req.manifest and not (repo / req.manifest).exists():
            raise HTTPException(400, f"manifest {req.manifest} not found in {repo}")
        if req.freeze_steps >= req.steps:
            raise HTTPException(400, "freeze_steps must be below steps, or the body never trains")
        if req.go and not allow_spend:
            raise HTTPException(403, "paid runs are off: restart with `regulome ui --allow-spend` to allow them")
        if req.go and req.confirm != req.tag:
            raise HTTPException(400, "type the run's tag to confirm a paid run")
        job = state["job"]
        if job is not None and not job.done:
            raise HTTPException(409, f"a retraining job ({job.tag}) is still running: re-attach to it")
        cmd = [modal, "run", "modal_app/train.py::retrain", "--config", req.config, "--init-from", req.init_from,
               "--incumbent", req.incumbent, "--seeds", req.seeds, "--freeze-steps", str(req.freeze_steps),
               "--steps", str(req.steps), "--lr", str(req.lr), "--aux-dropout", str(req.aux_dropout),
               "--manifest", req.manifest, "--kind", req.kind, "--tag", req.tag]
        if req.go:
            cmd.append("--go")
        log_dir = repo / "runs" / "ui"
        log_dir.mkdir(parents=True, exist_ok=True)
        job = Job(cmd, repo, req.go, req.tag, log_dir / f"{req.tag}-{time.strftime('%Y%m%d-%H%M%S')}.log")
        state["job"] = job
        state["task"] = asyncio.create_task(job.run())            # outlives the request on purpose
        return StreamingResponse(job.stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/retrain/stream")
    async def retrain_stream():
        job = state["job"]
        if job is None:
            return JSONResponse({"job": None})
        return StreamingResponse(job.stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/retrain/job")
    def retrain_job():
        job = state["job"]
        return {"job": job.summary() if job else None}

    # ------------------------------------------------------------------ page
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(host: str = "127.0.0.1", port: int = 8000, **kw):
    import uvicorn
    app = create_app(**kw)
    print(f"regulome workbench on http://{host}:{port}  (API docs at /api/docs)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
