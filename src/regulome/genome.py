"""Several FASTA files read as one {chrom: sequence} mapping (the shape Bundle and Annotator expect)."""
from __future__ import annotations

from pathlib import Path


class Genome:
    def __init__(self, paths, upper: bool = True):
        """`paths`: FASTA files or directories of *.fa / *.fasta. `upper=False` keeps soft-masked
        (lowercase) repeat bases, which the annotator counts."""
        from pyfaidx import Fasta
        self.records, self.files = {}, {}
        for p in paths:
            p = Path(p)
            files = sorted(f for f in p.iterdir() if f.suffix in (".fa", ".fasta")) if p.is_dir() else [p]
            for f in files:
                fa = Fasta(str(f), as_raw=True, sequence_always_upper=upper)
                for c in fa.keys():
                    if c not in self.records:
                        self.records[c], self.files[c] = fa[c], f.name

    def keys(self):
        return self.records.keys()

    def __contains__(self, c):
        return c in self.records

    def __getitem__(self, c):
        return self.records[c]

    def lengths(self) -> dict[str, int]:
        return {c: len(r) for c, r in self.records.items()}
