"""Shared fixture: a synthetic two-chromosome genome with bigWigs, peaks and a blacklist (no network)."""
import gzip

import numpy as np
import pandas as pd
import pyBigWig
import pytest

BIN = 32
LEN = {"chrA": 3200 + 17, "chrB": 1600}        # chrA has a partial last bin, which is dropped


def write_bigwig(path, values: dict[str, np.ndarray]):
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([(c, len(v)) for c, v in values.items()])
    for c, v in values.items():
        bw.addEntries(c, 0, values=v.astype(np.float64).tolist(), span=1, step=1)
    bw.close()


def write_bed_gz(path, rows):
    with gzip.open(path, "wt") as fh:
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    fasta = tmp_path / "g.fa"
    with open(fasta, "w") as fh:
        for c, n in LEN.items():
            s = "".join(rng.choice(list("ACGTacgt"), n))
            s = s[:100] + "N" * 50 + s[150:]
            fh.write(f">{c}\n" + "\n".join(s[i:i + 60] for i in range(0, n, 60)) + "\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    signals = {}
    for acc, scale in [("SIG1", 1.0), ("SIG2", 5.0)]:
        vals = {c: np.full(n, scale) for c, n in LEN.items()}
        vals["chrA"][320:640] = 10 * scale                   # a "peak": bins 10..19
        write_bigwig(raw / f"{acc}.bigWig", vals)
        signals[acc] = vals
    write_bed_gz(raw / "PK1.bed.gz", [("chrA", 320, 640, ".", 0)])
    write_bed_gz(raw / "BL.bed.gz", [("chrA", 0, 64), ("chrB", 1590, 1600)])
    manifest = pd.DataFrame([
        {"track": "t1", "role": "signal", "accession": "SIG1", "file_format": "bigWig"},
        {"track": "t1", "role": "peaks", "accession": "PK1", "file_format": "bed"},
        {"track": "t2", "role": "signal", "accession": "SIG2", "file_format": "bigWig"},
        {"track": "blacklist", "role": "reference", "accession": "BL", "file_format": "bed"},
    ]).assign(url="", md5sum="", file_size=0)
    return {"fasta": fasta, "raw": raw, "manifest": manifest, "signals": signals, "tmp": tmp_path}
