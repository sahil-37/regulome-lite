"""Markdown tables for the README, generated from results/*.json (so no number is typed by hand).

    python -m regulome.report results          # prints every table this module knows
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def _table(head, rows) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "--:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ablations(results: Path) -> str:
    rows = []
    labels = {"base": "baseline: per-bin Poisson, clip 32", "clip384": "clip 384", "pm": "Poisson-multinomial, no clip",
              "pool4": "attention over 128 bp tokens"}
    for r in _load(results / "phase1.json") or []:
        rows.append([labels.get(r["name"], r["name"]), f"{r['pearson_mean']:.3f}", f"{r['pearson_strict_mean']:.3f}",
                     f"{r['peak_height_mean']:.2f}", f"{r['samples_per_s']:.0f}", f"{r['train_min']:.1f}",
                     f"${r['usd_container']:.2f}"])
    for r in _load(results / "ensemble.json") or []:
        rows.append([f"both changes, {r['name']}", f"{r['pearson_mean']:.3f}", f"{r['pearson_strict_mean']:.3f}",
                     f"{r['peak_height_mean']:.2f}", f"{r['samples_per_s']:.0f}", f"{r['train_min']:.1f}",
                     f"${r['usd_container']:.2f}"])
    return _table(["run (16 kb in, 1 x A10, 10k steps x 32)", "chr8 r", "r without seg. dups", "peak height",
                   "windows/s", "train min", "cost"], rows)


def _ci(v) -> str:
    return f"{v['value']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"


def uq(results: Path, name: str = "uq_test_chr9.json") -> str:
    res = _load(results / name)
    if not res:
        return ""
    cells = list(res)
    rank = [("predicted effect: 3-seed mean vs 1 seed (AP)", "ensemble_mu - single_seed"),
            ("predicted effect added to annotations (AP)", "mu+annotations - annotations_only"),
            ("seed disagreement added to effect + annotations (AP)", "mu+annotations+sd - mu+annotations")]
    rows = [[q] + [_ci(res[c]["ranking"]["diff"][k]) for c in cells] for q, k in rank]
    gate_q = {"sd - random": "keep 40% with lowest disagreement vs random (AP)",
              "snr - abs_mu": "keep 40% with highest effect/disagreement vs highest effect (AP)",
              "accessibility - random": "keep 40% most accessible in K562 vs random (AP)"}
    for i, g in enumerate(res[cells[0]]["gate_tests"]):
        rows.append([gate_q.get(g["gates"], g["gates"])] + [_ci(res[c]["gate_tests"][i]["ap"]) for c in cells])
    head = ["chr9, scored once"] + [f"{c} MPRA ({res[c]['n']:,} variants, {res[c]['emvar']} emVars)" for c in cells]
    return _table(head, rows)


def uq_ap(results: Path, name: str = "uq_test_chr9.json") -> str:
    res = _load(results / name)
    if not res:
        return ""
    cells = list(res)
    keys = list(res[cells[0]]["ranking"]["ap"])
    rows = [[k] + [f"{res[c]['ranking']['ap'][k]['value']:.3f} [{res[c]['ranking']['ap'][k]['ci'][0]:.3f}, "
                   f"{res[c]['ranking']['ap'][k]['ci'][1]:.3f}]" for c in cells] for k in keys]
    rows.append(["(emVar base rate)"] + [f"{res[c]['emvar'] / res[c]['n']:.3f}" for c in cells])
    return _table(["emVar average precision, chr9"] + cells, rows)


def xcell(results: Path) -> str:
    res = _load(results / "xcell.json")
    if not res:
        return ""
    r = res["results"]
    methods = ["dna+atac", "atac_only", "sequence_only", "copy_k562"]
    rows = []
    for cell, by in r.items():
        for m in methods:
            if m in by:
                rows.append([cell, m, f"{by[m]['pearson_mean']:.3f}"] + [f"{v:.2f}" for v in by[m]["pearson"].values()])
    tracks = list(next(iter(r.values()))["dna+atac"]["pearson"])
    return _table(["cell (" + "+".join(res["chroms"]) + ")", "method", "mean r", *tracks], rows)


def scaling(results: Path) -> str:
    rows = _load(results / "scaling.json") or []
    names = {"k562": "131 kb in, batch 8/GPU", "mini": "16 kb in, batch 32/GPU",
             "k562_full_attention": "131 kb, full attention (stage 3)"}
    out = []
    for r in rows:
        sps = r.get("repeat_samples_per_s")
        speed = " / ".join(f"{v:,.0f}" for v in sps) if sps else f"{r['samples_per_s']:,.0f}"
        eff = r.get("scaling_efficiency")
        eff = "-" if eff is None or r["gpus"] == 1 else f"{eff:.0%}"
        usd = r["usd_per_hour"] / 3600 / (sum(sps) / len(sps) if sps else r["samples_per_s"]) * 1000
        out.append([names.get(r["config"], r["config"]), f"{r['gpus']} x {r['gpu'].replace('A10G', 'A10')}",
                    speed, eff, f"{r['usd_per_hour']:.2f}", f"{usd:.4f}"])
    return _table(["model", "GPUs (DDP)", "windows/s", "scaling efficiency", "$/h", "$ per 1k windows"], out)


def pilots(results: Path) -> str:
    ev = _load(results / "pilot_eval.json")
    if not ev:
        return ""
    ev |= _load(results / "final_eval.json") or {}
    cost = {r["name"]: r for r in (_load(results / "pilot.json") or []) + (_load(results / "final.json") or [])}
    cost["seed0"] = next((r for r in _load(results / "ensemble.json") or [] if r["name"] == "seed0"), {})
    labels = {"runs/ensemble/seed0": ("seed0", "phase-1 config, 10k steps, warmup 500 (ensemble seed 0)"),
              "runs/pilot/long": ("long", "30k steps, warmup 2,000"),
              "runs/pilot/long_map": ("long_map", "30k steps + mappability mask"),
              "runs/pilot/long_map_lr5e-4": ("long_map_lr5e-4", "30k steps + mask, learning rate 5e-4"),
              "runs/final/final_100k": ("final_100k", "**final: 100k steps (~10 epochs), warmup 2,000**")}
    rows = []
    for run, by in ev.items():
        key, label = labels.get(run, (run, run))
        c = cost.get(key, {})
        rows.append([label, f"{by['all_bins']['pearson_mean']:.3f}", f"{by['mappable']['pearson_mean']:.3f}",
                     f"{by['mappable']['peak_height_mean']:.2f}",
                     f"{c['train_min']:.0f}" if c.get("train_min") else "-",
                     f"${c['usd_container']:.2f}" if c.get("usd_container") else "-"])
    return _table(["run (1 x A10, batch 32)", "chr8 r, all bins", "chr8 r, mappable bins", "peak height (mappable)",
                   "train min", "cost"], rows)


def deep_eval(results: Path, run: str = "runs/final/final_100k", proto: str = "all_bins") -> str:
    res = _load(results / "deep_eval.json")
    if not res:
        return ""

    def f(v, p=2):
        return "-" if v is None else f"{v:.{p}f}"

    def pct(v, d):
        if d.get("ceiling_invalid"):
            return "n/a (see text)"
        return "-" if v is None else f"{v:.0%}"

    rows = []
    for t, v in res[run][proto]["tracks"].items():
        a, wp = v["32bp"], v["within_peaks"]
        rows.append([t, a["replicates"], f(a["r_pairwise"]), f(v.get("pooled_vs_mean_of_replicates_r"), 3),
                     f(a["ceiling"]), f(a["r"]), pct(a["fraction_of_ceiling"], a), f(v["128bp"]["r"]), f(v["1kb"]["r"]),
                     f"{v['peaks']['auprc']:.3f} ({v['peaks']['auprc'] / v['peaks']['base_rate']:.0f}x)",
                     f(wp["r"]), f(wp["ceiling"]), pct(wp["fraction_of_ceiling"], wp)])
    return _table(["track", "reps", "rep vs rep r", "pooled vs mean of reps r", "ceiling", "model r", "of ceiling",
                   "r 128 bp", "r 1 kb", "peak AUPRC (vs base)", "in-peak r", "in-peak ceiling", "of ceiling"], rows)


def deep_eval_summary(results: Path, tag: str = "deep_eval") -> str:
    res, ci = _load(results / f"{tag}.json"), _load(results / f"{tag}_ci.json")
    if not res:
        return ""
    names = {"runs/ensemble/seed0": "phase 1 (10k steps)", "runs/final/final_100k": "final (100k steps)"}

    def c(proto, which, key, pct=False):
        if not ci or proto not in ci:
            return ""
        v = ci[proto][which][key]["ci"]
        return f" [{v[0]:.0%}, {v[1]:.0%}]" if pct else f" [{v[0]:.3f}, {v[1]:.3f}]"

    rows = []
    for run, by in res.items():
        which = "a" if ci and run == ci.get("a") else "b"
        for proto, r in by.items():
            s = r["summary"]
            rows.append([names.get(run, run), proto.replace("_", " "),
                         f"{s['r_32bp']:.3f}" + c(proto, which, "r_32bp"),
                         f"{s['ceiling_fraction_32bp']:.0%}" + c(proto, which, "ceiling_fraction_32bp", True),
                         f"{s['ratio_of_means_32bp']:.0%}", f"{s['r_128bp']:.3f}", f"{s['r_1kb']:.3f}",
                         f"{s['auprc']:.3f} (base {s['auprc_base_rate']:.3f})",
                         f"{s['r_within_peaks']:.3f}" + c(proto, which, "r_within_peaks")])
    out = _table(["model", "bins", "r 32 bp (8 tracks)", "share of ceiling: mean of track shares",
                  "share: mean r / mean ceiling", "r 128 bp", "r 1 kb", "peak AUPRC", "in-peak r"], rows)
    if ci:
        d = ci["all_bins"]["b_minus_a"]
        out += (f"\n\nFinal minus phase 1 ({next(iter(res.values()))['all_bins']['chrom']}), all bins, paired over the same blocks: r {d['r_32bp']['value']:+.3f} "
                f"[{d['r_32bp']['ci'][0]:+.3f}, {d['r_32bp']['ci'][1]:+.3f}], share of ceiling "
                f"{100 * d['ceiling_fraction_32bp']['value']:+.1f} points [{100 * d['ceiling_fraction_32bp']['ci'][0]:+.1f}, "
                f"{100 * d['ceiling_fraction_32bp']['ci'][1]:+.1f}], in-peak r {d['r_within_peaks']['value']:+.3f} "
                f"[{d['r_within_peaks']['ci'][0]:+.3f}, {d['r_within_peaks']['ci'][1]:+.3f}].")
    return out


def calibration(results: Path, run: str = "runs/final/final_100k", proto: str = "all_bins",
                name: str = "deep_eval.json") -> str:
    res = _load(results / name)
    if not res:
        return ""
    rows = []
    for t, v in res[run][proto]["tracks"].items():
        g = v["calibration_by_prediction"]
        m = [x["ratio"] for x in v["calibration"]]
        rows.append([t] + [f"{x['ratio']:.2f}" for x in g] + [f"{g[-1]['measured']:.1f}", f"{m[-1]:.2f}"])
    return _table(["track", "predicted / measured: lowest 50% of predictions", "50-90%", "90-99%", "99-99.9%",
                   "top 0.1%", "measured mean, top 0.1%", "(biased) sorted by measured: top 1% of peak bins"], rows)


def data_qc(results: Path) -> str:
    from regulome.encode_qc import summary
    rows = _load(results / "data_qc.json")
    if not rows:
        return ""

    def f(v, p=2):
        return "-" if v is None else (f"{v / 1e6:.0f}M" if v >= 1e5 else f"{v:.{p}f}")

    out = []
    for r in rows:
        s = summary(r)
        flags = [f"**{c}**" for c in r["audit"]["ERROR"]] + r["audit"]["NOT_COMPLIANT"]
        out.append([r["cell"], r["track"], r["replicates"], f(s["frip"]), f(s["usable_reads_min"]),
                    f(s["NRF_min"]), f(s["PBC1_min"]), f(s["RSC_min"]), f(s["tss_enrichment"], 1), f(s["spot"]),
                    "; ".join(flags) or "-"])
    return _table(["cell", "track", "reps", "FRiP", "reads (worst rep)", "NRF", "PBC1", "RSC", "TSS enr.",
                   "SPOT", "ENCODE errors / not compliant"], out)



def variant_tiers(results: Path) -> str:
    res = _load(results / "variant_tiers.json")
    if not res:
        return ""
    rows = []
    for name, v in res["by_set"].items():
        rows.append([name, f"{v['n']:,}", f"{v['base']:.1%}"] + [
            f"{v[k]['emvar_rate']:.1%} [{v[k]['ci'][0]:.1%}, {v[k]['ci'][1]:.1%}] (n {v[k]['n']:,})"
            for k in ("high", "review", "low")])
    return _table(["MPRA set", "variants", "emVar base rate", "high tier", "review tier", "low tier"], rows)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    for title, fn in [("ablations", ablations), ("uq", uq), ("uq_ap", uq_ap), ("xcell", xcell), ("data_qc", data_qc), ("pilots", pilots), ("scaling", scaling), ("deep_eval", deep_eval), ("deep_eval_summary", deep_eval_summary), ("calibration", calibration),
                      ("deep_eval_chr9", lambda r: deep_eval_summary(r, "deep_eval_chr9")),
                      ("calibration_chr9", lambda r: calibration(r, name="deep_eval_chr9.json")),
                      ("variant_tiers", variant_tiers)]:
        print(f"\n<!-- {title} -->\n{fn(root)}")
