"""Build the three demo bundles from checkpoints downloaded to runs/remote (README, stage 6).

    for r in ensemble/seed0 ensemble/seed1 ensemble/seed2 final/final_100k xcell_dna_atac/seed0; do
        mkdir -p runs/remote/$r && modal volume get regulome-data runs/$r/best.pt runs/remote/$r/best.pt
    done
    python scripts/make_bundles.py
"""
import json
import shutil
from pathlib import Path

from regulome.bundle import validate_tiers, variant_tiers, write_bundle

R = Path("runs/remote")
S = Path("data/external/siraj")


def place(name, runs):
    root = Path("bundles") / name
    root.mkdir(parents=True, exist_ok=True)
    names = []
    for i, r in enumerate(runs):
        names.append(f"seed{i}.pt")
        shutil.copy(R / r / "best.pt", root / names[-1])
    return root, names


root, names = place("k562-ensemble", ["ensemble/seed0", "ensemble/seed1", "ensemble/seed2"])
tiers = variant_tiers(S / "siraj_chr8_chr9.annotated.tsv.gz", S / "deltas.npz", track="dnase")
# the chr8 thresholds applied unchanged to chr9 (held-out test) and to HepG2 (another cell type)
check = validate_tiers(S / "siraj_chr8_chr9.annotated.tsv.gz", S / "deltas.npz", tiers)
Path("results/variant_tiers.json").write_text(json.dumps({"thresholds": tiers, "by_set": check}, indent=1))
tiers["validation"] = {k: {t: v[t]["emvar_rate"] for t in ("high", "review", "low")} | {"base": v["base"]}
                       for k, v in check.items()}
write_bundle(root, "k562-ensemble", names, "sequence",
             "K562, 8 tracks, sequence only; 3 seeds of the phase-1 recipe (10k steps). The variant-scoring bundle: "
             "its chr8 MPRA tiers were measured with these exact checkpoints.",
             {"chrom": "chr8", "pearson_mean_per_seed": [0.487, 0.486, 0.483], "results": "results/ensemble.json"},
             tiers)
print("k562-ensemble tiers", json.dumps(tiers))

root, names = place("k562-final", ["final/final_100k"])
write_bundle(root, "k562-final", names, "sequence",
             "K562, 8 tracks, sequence only; one seed, 100k steps. Most accurate track predictor; no variant tiers "
             "(they were measured with k562-ensemble).",
             {"chr8": {"r_32bp": 0.554, "ceiling_fraction_32bp": [0.730, 0.707, 0.749]},
              "chr9_test": {"r_32bp": [0.573, 0.545, 0.596], "ceiling_fraction_32bp": [0.672, 0.641, 0.699]},
              "results": ["results/deep_eval_ci.json", "results/deep_eval_chr9_ci.json"]})

root, names = place("k562-dna-atac", ["xcell_dna_atac/seed0"])
write_bundle(root, "k562-dna-atac", names, "dna+atac",
             "DNA + ATAC measured in the cell -> CTCF, POLR2A, H3K27ac, H3K4me3. Trained on K562; applies to other "
             "cells given their ATAC. Not for variant scoring.",
             {"pearson_mean_chr8_chr9": {"k562": 0.635, "gm12878": 0.462, "hepg2": 0.492}, "results": "results/xcell.json"})
