"""Download files with resume and MD5 verification; open bigWigs locally or over HTTP."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import requests

from regulome.encode import HEADERS

CHUNK = 1 << 20


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, md5sum: str | None = None, size: int | None = None,
             log=print) -> Path:
    """Fetch `url` to `dest`, resuming a partial `dest.part`; verify size and MD5 when given."""
    dest = Path(dest)
    if dest.exists() and (md5sum is None or md5(dest) == md5sum):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = dict(HEADERS, **({"Range": f"bytes={have}-"} if have else {}))
    with requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as r:
        if have and r.status_code != 206:          # server ignored the range: start over
            have = 0
        r.raise_for_status()
        with open(part, "ab" if have else "wb") as fh:
            for block in r.iter_content(CHUNK):
                fh.write(block)
    if size is not None and part.stat().st_size != size:
        raise OSError(f"{dest.name}: got {part.stat().st_size} bytes, expected {size}")
    if md5sum is not None and (got := md5(part)) != md5sum:
        part.unlink()
        raise OSError(f"{dest.name}: md5 {got} != {md5sum}")
    part.rename(dest)
    log(f"downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def resolve(url: str) -> str:
    """Follow ENCODE's @@download redirect to the storage URL (pyBigWig does not follow redirects)."""
    with requests.get(url, headers=HEADERS, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        return r.url


def extract_fasta(gz_url_or_path: str, chroms: list[str], dest: Path, log=print) -> Path:
    """Stream a gzipped multi-FASTA and keep only `chroms` (avoids storing the whole genome)."""
    dest = Path(dest)
    if dest.exists():
        return dest
    want, keep, seen = set(chroms), False, set()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    if str(gz_url_or_path).startswith("http"):
        r = requests.get(gz_url_or_path, headers=HEADERS, stream=True, timeout=120)
        r.raise_for_status()
        r.raw.decode_content = False
        src = gzip.GzipFile(fileobj=r.raw)
    else:
        src = gzip.open(gz_url_or_path, "rb")
    with src, open(tmp, "wb") as out:
        for line in src:
            if line.startswith(b">"):
                name = line[1:].split()[0].decode()
                keep = name in want
                if keep:
                    seen.add(name)
                    log(f"  keeping {name}")
                elif seen == want:
                    break                           # all wanted chromosomes written
            if keep:
                out.write(line)
    missing = want - seen
    if missing:
        tmp.unlink()
        raise LookupError(f"chromosomes not in FASTA: {sorted(missing)}")
    tmp.rename(dest)
    return dest
