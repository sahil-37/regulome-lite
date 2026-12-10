"""Platform phase 1 (research mode v1): freeze the combiner on chr8, then score chr9 once.

    python scripts/platform_phase1.py freeze     # chr8 only -> results/platform_v1_chr8.json
    python scripts/platform_phase1.py test       # chr9, once -> results/platform_v1.json, bundles/platform-v1/

`test` refuses to run before `freeze`, and refuses to run twice (the chr9 numbers are the record; a second
look would turn the test set into a development set). Inputs: data/external/siraj/{annotated table,
deltas.npz (sequence ensemble), chrombpnet_scores.npz (scripts/score_chrombpnet_mpra.py)}.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

from regulome import prioritize as pz

S = Path("data/external/siraj")
DEV, TEST = Path("results/platform_v1_chr8.json"), Path("results/platform_v1.json")
BUNDLE = Path("bundles/platform-v1")


def table():
    return pz.load_training_table(S / "siraj_chr8_chr9.annotated.tsv.gz", S / "deltas.npz",
                                  S / "chrombpnet_scores.npz", "data/genome/chr8_chr9.fa")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def freeze():
    d = table()
    dev = d[d.chrom == "chr8"].reset_index(drop=True)
    fz = pz.freeze(dev)
    look = pz.evaluate(dev, fz, n_boot=200)              # in-sample on chr8: a development look only
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": int(len(dev)),
           "emvars": int(dev.emVar.sum()), "cv_ap_chr8": fz["cv_ap_chr8"], "best_single": fz["best_single"],
           "models": {k: m.to_json() for k, m in fz["models"].items()},
           "inputs_sha256_16": {p.name: sha(p) for p in (S / "deltas.npz", S / "chrombpnet_scores.npz")},
           "chr8_in_sample": {ct: {k: v[k] for k in ("ap", "trust", "direction")} for ct, v in look.items()}}
    DEV.write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"cv_ap_chr8": fz["cv_ap_chr8"], "best_single": fz["best_single"]}, indent=1))
    for ct, v in look.items():
        print(ct, "trust (chr8, in-sample):", json.dumps(v["trust"]["enrichment_diff"]),
              "direction:", json.dumps(v["direction"]))


def test():
    if not DEV.exists():
        sys.exit("run `freeze` first")
    if TEST.exists() and "--force" not in sys.argv:
        sys.exit(f"{TEST} exists: chr9 has been scored. Re-running would reuse the test set.")
    rec = json.loads(DEV.read_text())
    fz = {"best_single": rec["best_single"],
          "models": {k: pz.Combiner.from_json(m) for k, m in rec["models"].items()}}
    d = table()
    t = d[d.chrom == "chr9"].reset_index(drop=True)
    res = pz.evaluate(t, fz, n_boot=1000)
    out = {"scored_at": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen_at": rec["frozen_at"],
           "best_single": rec["best_single"], "chr9": res,
           "gates": {ct: {"ensemble": v["ensemble_test"]["pass"], "calibration": v["calibration"]["pass"],
                          "trust": v["trust"]["pass"]} for ct, v in res.items()}}
    TEST.write_text(json.dumps(out, indent=1, default=float))
    BUNDLE.mkdir(parents=True, exist_ok=True)
    ship = rec["models"]["combined"] if res["K562"]["ensemble_test"]["pass"] else rec["models"][rec["best_single"]]
    ship["meta"] = {"trained_on": "Siraj et al. 2024 MPRA, chr8, K562 + HepG2 (emVar)",
                    "sequence_bundle": "k562-ensemble", "radius": 128,
                    "chrombpnet": "ENCODE ChromBPNet nobias, held-out fold per chromosome",
                    "validated_on": "chr9, K562 and HepG2 (results/platform_v1.json)",
                    "spec": "combined" if res["K562"]["ensemble_test"]["pass"] else rec["best_single"],
                    "validated_cell_types": list(pz.VALIDATED_CELL_TYPES), "in_scope_umap": pz.IN_SCOPE_UMAP,
                    "gates": out["gates"],
                    "chr9_calibration": {ct: v["calibration"]["budgets"] for ct, v in res.items()}}
    (BUNDLE / "prioritizer.json").write_text(json.dumps(ship, indent=1, default=float))
    for ct, v in res.items():
        e = v["ensemble_test"]
        print(f"{ct}: AP combined {e['a']:.3f} vs {rec['best_single']} {e['b']:.3f}, diff {e['diff']:+.3f} "
              f"CI [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]  gates {out['gates'][ct]}")
        print("   budgets", json.dumps(v["calibration"]["budgets"]))
        print("   trust", json.dumps(v["trust"]["enrichment_diff"]), " direction", json.dumps(v["direction"]))
        print("   ap", json.dumps({k: round(x, 3) for k, x in v["ap"].items()}))


if __name__ == "__main__":
    {"freeze": freeze, "test": test}[sys.argv[1]]()
