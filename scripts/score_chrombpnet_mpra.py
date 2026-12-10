"""Score the Siraj MPRA variants on chr8 and chr9 with the ENCODE ChromBPNet models (platform phase 1).

    python scripts/score_chrombpnet_mpra.py            # writes data/external/siraj/chrombpnet_scores.npz

Same variants, same order and same alleles as `deltas.npz` (the sequence model's scores), so the two
scorers line up row for row. Each cell type's model scores every variant; the evaluation pairs K562 rows
with the K562 model (cell-type matched) and can also look at the mismatched pairing. Only folds that held
the variant's chromosome out as a test chromosome are used (fold 1 for chr8 and chr9).
"""
import json
import time
from pathlib import Path

import numpy as np
from pyfaidx import Fasta

from regulome import chrombpnet as cb
from regulome.dataset import encode_sequence
from regulome.train import pick_device
from regulome.variants import CODE

S = Path("data/external/siraj")
M = Path("data/external/chrombpnet")


def main():
    z = np.load(S / "deltas.npz", allow_pickle=True)
    chrom, pos = z["chrom"].astype(str), z["pos"].astype(np.int64)
    ref = np.array([CODE[b] for b in z["ref"]], np.uint8)
    alt = np.array([CODE[b] for b in z["alt"]], np.uint8)
    dev = pick_device("auto")
    fa = Fasta("data/genome/chr8_chr9.fa", as_raw=True, sequence_always_upper=True)
    out, meta = {}, {}
    for ct in ("K562", "HEPG2"):
        man = json.loads((M / ct / "models.json").read_text())
        res = {k: np.full(len(pos), np.nan, np.float32) for k in ("logfc", "abs_logfc", "jsd", "ref_logcounts")}
        for c in sorted(set(chrom)):
            folds = cb.held_out_folds(man, c)
            models = [cb.load_pt(M / ct / f"fold_{k}.pt", dev) for k in folds]
            seq = encode_sequence(fa[c][:])
            i = np.flatnonzero(chrom == c)
            assert (seq[pos[i] - 1] == ref[i]).all(), "reference allele mismatch"
            t = time.time()
            r = cb.score_variants(models, seq, pos[i], ref[i], alt[i], device=dev, batch=128)
            for k, v in r.items():
                res[k][i] = v
            meta[f"{ct}_{c}"] = {"folds": folds, "n": len(i), "seconds": round(time.time() - t, 1)}
            print(ct, c, meta[f"{ct}_{c}"], flush=True)
        for k, v in res.items():
            out[f"{ct}_{k}"] = v
    np.savez(S / "chrombpnet_scores.npz", chrom=chrom, pos=pos, ref=z["ref"], alt=z["alt"], **out,
             meta=json.dumps({"device": str(dev), "by_set": meta, "models": {ct: cb.KNOWN[ct] for ct in cb.KNOWN}}))
    print("wrote", S / "chrombpnet_scores.npz")


if __name__ == "__main__":
    main()
