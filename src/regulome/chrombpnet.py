"""ChromBPNet models from the ENCODE portal, run in PyTorch, as a second variant scorer.

ENCODE publishes ChromBPNet models (Pampari et al.) for hundreds of cell types and tissues, each as a
tarball of five chromosome-holdout folds. A model reads 2,114 bp of DNA and predicts the DNase/ATAC
profile over the central 1,000 bp (a softmax over positions) and its total (log counts). The
`chrombpnet_nobias` file is the accessibility model with the enzyme's cutting bias removed; it is the
one used for variant effects.

The published weights are Keras HDF5. This module reads them with h5py into an equivalent PyTorch
module (`BPNet`), so the platform needs no TensorFlow. `tests/test_chrombpnet.py` checks the port
against a direct numpy implementation of the Keras layers; `modal_app/chrombpnet_check.py` checks it
against TensorFlow itself.

Variant effect, per fold, averaged over the forward and reverse-complement strands:
    logfc = (logcounts_alt - logcounts_ref) / ln 2        log2 fold change in predicted accessibility
    jsd   = Jensen-Shannon distance between the ref and alt profile distributions (natural log)
    ref_logcounts                                         predicted accessibility of the locus itself

Which folds to use: the evaluation uses only folds whose held-out chromosomes include the variant's
chromosome (`held_out_folds`), so a model never scores sequence it was trained on. For chr8 and chr9
that is fold 1 in the ENCODE splits, which matches this repo's validation and test chromosomes.
"""
from __future__ import annotations

import json
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ENCODE = "https://www.encodeproject.org"
INPUT_LEN, OUTPUT_LEN = 2114, 1000

# The two models the platform validated (DNase-seq, as for the headline track of the sequence model).
KNOWN = {
    "K562": {"annotation": "ENCSR296UHQ", "models": "ENCFF574YLK", "regions": "ENCFF926SHM", "assay": "DNase-seq"},
    "HEPG2": {"annotation": "ENCSR006CUK", "models": "ENCFF615AKY", "regions": "ENCFF425GNN", "assay": "DNase-seq"},
}


# ---------------------------------------------------------------- the network

def _torch():
    import torch
    return torch


def build_bpnet(filters: int = 512, n_dil_layers: int = 8, input_len: int = INPUT_LEN,
                output_len: int = OUTPUT_LEN):
    torch = _torch()
    nn = torch.nn

    class BPNet(nn.Module):
        """BPNet as ChromBPNet defines it: a 21-wide conv, `n_dil_layers` residual dilated convs
        (kernel 3, dilation 2**i, 'valid' padding with the residual center-cropped), then a 75-wide
        profile conv cropped to `output_len` and a counts head on the global average of the tower."""

        def __init__(self):
            super().__init__()
            self.filters, self.n_dil_layers = filters, n_dil_layers
            self.input_len, self.output_len = input_len, output_len
            self.conv1 = nn.Conv1d(4, filters, 21)
            self.dil = nn.ModuleList(nn.Conv1d(filters, filters, 3, dilation=2 ** i)
                                     for i in range(1, n_dil_layers + 1))
            self.prof = nn.Conv1d(filters, 1, 75)
            self.count = nn.Linear(filters, 1)

        def forward(self, x):
            """x: one-hot [B, L, 4] (A C G T; N all zero) -> (profile logits [B, output_len], logcounts [B])."""
            h = torch.relu(self.conv1(x.transpose(1, 2)))
            for conv in self.dil:
                c = torch.relu(conv(h))
                cut = (h.shape[-1] - c.shape[-1]) // 2
                h = c + h[..., cut:h.shape[-1] - cut]
            p = self.prof(h)[:, 0]
            cut = p.shape[-1] // 2 - self.output_len // 2
            p = p[:, cut:cut + self.output_len]
            return p, self.count(h.mean(-1))[:, 0]

    return BPNet()


def _layer_weights(h5) -> dict[str, list[np.ndarray]]:
    """Layer name -> [kernel, bias] from a Keras HDF5 file (whole-model or weights-only layout)."""
    g = h5["model_weights"] if "model_weights" in h5 else h5
    out = {}

    def visit(name, obj):
        if hasattr(obj, "shape"):
            layer = name.split("/")[0]
            out.setdefault(layer, {})[name.rsplit("/", 1)[-1]] = np.asarray(obj)

    g.visititems(visit)
    return {k: [v[n] for n in sorted(v, key=lambda n: (not n.startswith("kernel"), n))] for k, v in out.items()}


def load_keras_h5(path: str | Path):
    """A ChromBPNet `*_nobias.h5` (or a plain BPNet / bias model) as a PyTorch `BPNet`."""
    import h5py
    torch = _torch()
    with h5py.File(path, "r") as h5:
        w = _layer_weights(h5)
    prefix = "wo_bias_bpnet_" if any(k.startswith("wo_bias_bpnet_") for k in w) else "bpnet_"
    first = w[prefix + "1st_conv"][0]                              # Keras Conv1D kernel: [k, in, out]
    n_dil = sum(1 for k in w if re.fullmatch(re.escape(prefix) + r"\d+conv", k))
    m = build_bpnet(filters=first.shape[2], n_dil_layers=n_dil)
    prof_name = next(k for k in w if k.startswith(prefix) and "prof_out_precrop" in k)
    count_name = next(k for k in w if k.startswith(prefix) and "logcount" in k)

    def conv(layer, name):
        k, b = w[name]
        layer.weight.data = torch.from_numpy(np.ascontiguousarray(k.transpose(2, 1, 0))).float()
        layer.bias.data = torch.from_numpy(b).float()

    conv(m.conv1, prefix + "1st_conv")
    for i, layer in enumerate(m.dil, start=1):
        conv(layer, f"{prefix}{i}conv")
    conv(m.prof, prof_name)
    k, b = w[count_name]
    m.count.weight.data = torch.from_numpy(np.ascontiguousarray(k.T)).float()
    m.count.bias.data = torch.from_numpy(b).float()
    return m.eval()


def save_pt(model, path: str | Path, meta: dict) -> None:
    torch = _torch()
    torch.save({"state_dict": model.state_dict(), "filters": model.filters, "n_dil_layers": model.n_dil_layers,
                "input_len": model.input_len, "output_len": model.output_len, "meta": meta}, path)


def load_pt(path: str | Path, device="cpu"):
    torch = _torch()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_bpnet(ck["filters"], ck["n_dil_layers"], ck["input_len"], ck["output_len"])
    m.load_state_dict(ck["state_dict"])
    m.meta = ck.get("meta", {})
    return m.to(device).eval()


# ---------------------------------------------------------------- fetching from ENCODE

CATALOG = Path(__file__).parent / "resources" / "chrombpnet_encode.tsv"


def catalog():
    """The released human ChromBPNet models on ENCODE (annotation, biosample, classification, assay, file
    accessions), as a DataFrame. Refresh with `regulome chrombpnet catalog --refresh`."""
    import pandas as pd
    return pd.read_csv(CATALOG, sep="\t", dtype=str).fillna("")


def refresh_catalog(path: str | Path = CATALOG) -> int:
    import csv
    url = (f"{ENCODE}/search/?type=Annotation&annotation_type=ChromBPNet-model&status=released&format=json"
           "&limit=all&field=accession&field=description&field=biosample_ontology.term_name"
           "&field=biosample_ontology.classification&field=organism.scientific_name&field=files.accession"
           "&field=files.output_type&field=files.status&field=assay_term_name")
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    graph = json.loads(urllib.request.urlopen(req, timeout=120).read())["@graph"]
    rows = []
    for x in graph:
        if (x.get("organism") or {}).get("scientific_name") != "Homo sapiens":
            continue
        f = {ff["output_type"]: ff["accession"] for ff in x.get("files", []) if ff.get("status") == "released"}
        if "models" not in f:
            continue
        bo = x.get("biosample_ontology") or {}
        rows.append({"annotation": x["accession"], "biosample": bo.get("term_name", ""),
                     "classification": bo.get("classification", ""), "assay": ",".join(x.get("assay_term_name") or []),
                     "models": f["models"], "regions": f.get("training and test regions", ""),
                     "description": x.get("description", "").replace("\t", " ")})
    rows.sort(key=lambda r: (r["biosample"].lower(), r["assay"], r["annotation"]))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def resolve(key: str) -> tuple[str, dict]:
    """A validated cell type (K562, HEPG2) or any ENCODE annotation accession -> (local dir name, info)."""
    if key.upper() in KNOWN:
        return key.upper(), KNOWN[key.upper()]
    row = catalog().set_index("annotation").loc[key.upper()]
    return key.upper(), {"annotation": key.upper(), "models": row["models"], "regions": row["regions"],
                         "assay": row["assay"], "biosample": row["biosample"]}


def fetch(key: str, dest: str | Path, folds=(0, 1, 2, 3, 4)) -> dict:
    """Download the ENCODE model tarball for `key` (a validated cell type or an annotation accession from
    `catalog()`), keep the bias-free model of each fold as a PyTorch checkpoint, and record the fold splits.
    Returns the manifest written to dest/<key>/models.json. About 750 MB is downloaded; 125 MB is kept."""
    name, info = resolve(key)
    cell_type = info.get("biosample", name)
    dest = Path(dest) / name
    dest.mkdir(parents=True, exist_ok=True)
    tars = {}
    for kind in ("models", "regions"):
        acc = info[kind]
        t = dest / f"{acc}.tar.gz"
        if not t.exists():
            urllib.request.urlretrieve(f"{ENCODE}/files/{acc}/@@download/{acc}.tar.gz", t.with_suffix(".part"))
            t.with_suffix(".part").rename(t)
        tars[kind] = t
    return convert(tars["models"], tars["regions"], dest, cell_type, info, folds)


def convert(models_tar, regions_tar, dest, cell_type: str, info: dict, folds=(0, 1, 2, 3, 4)) -> dict:
    """Extract fold splits and the `chrombpnet_nobias` HDF5 per fold; write fold_<k>.pt and models.json."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    splits = {}
    with tarfile.open(regions_tar) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".json") and "cv_params" in m.name:
                k = int(m.name.split("fold_")[1].split("/")[0].split(".")[0])
                splits[k] = json.loads(tf.extractfile(m).read())
    written = {}
    with tarfile.open(models_tar) as tf:
        for m in tf.getmembers():
            name = m.name.lower()
            if not (m.isfile() and name.endswith(".h5") and "nobias" in name and "chrombpnet" in name):
                continue
            k = int(name.split("fold_")[1].split("/")[0].split(".")[0])
            if k not in folds:
                continue
            h5 = dest / f"fold_{k}.h5"
            with tf.extractfile(m) as src, open(h5, "wb") as out:
                out.write(src.read())
            model = load_keras_h5(h5)
            save_pt(model, dest / f"fold_{k}.pt", {"cell_type": cell_type, "fold": k, "source": m.name, **info,
                                                   "split": splits.get(k)})
            h5.unlink()
            written[k] = f"fold_{k}.pt"
    manifest = {"cell_type": cell_type.upper(), **info, "folds": {str(k): {"file": f, "split": splits.get(k)}
                                                                  for k, f in sorted(written.items())}}
    (dest / "models.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def held_out_folds(manifest: dict, chrom: str) -> list[int]:
    """Folds that held `chrom` out as a test chromosome. A validation chromosome is excluded too: it
    chose the fold's stopping epoch, so it is not untouched."""
    return [int(k) for k, f in manifest["folds"].items()
            if f.get("split") and chrom in f["split"]["test"]]


# ---------------------------------------------------------------- scoring

def _one_hot(codes: np.ndarray) -> np.ndarray:
    """uint8 codes [B, L] (A0 C1 G2 T3 N4) -> float32 [B, L, 4]; N is all-zero."""
    eye = np.vstack([np.eye(4, dtype=np.float32), np.zeros((1, 4), np.float32)])
    return eye[codes]


def predict(model, codes: np.ndarray, device="cpu", batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Strand-averaged (profile probabilities [B, 1000], logcounts [B]) for base-code windows [B, 2114]."""
    torch = _torch()
    probs, counts = [], []
    with torch.no_grad():
        for s in range(0, len(codes), batch):
            x = torch.from_numpy(_one_hot(codes[s:s + batch])).to(device)
            p_f, c_f = model(x)
            p_r, c_r = model(x.flip(1).flip(2))                    # reverse complement: reverse, swap A<->T C<->G
            p = (torch.softmax(p_f, -1) + torch.softmax(p_r, -1).flip(-1)) / 2
            probs.append(p.float().cpu().numpy())
            counts.append(((c_f + c_r) / 2).float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(counts)


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon distance (sqrt of the divergence, natural log) between rows of p and q."""
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda a, b: np.where(a > 0, a * np.log(a / b), 0.0).sum(-1)   # noqa: E731
    return np.sqrt(np.clip((kl(p, m) + kl(q, m)) / 2, 0, None))


def score_variants(models: list, seq: np.ndarray, pos: np.ndarray, ref: np.ndarray, alt: np.ndarray,
                   device="cpu", batch: int = 64) -> dict[str, np.ndarray]:
    """Per-variant effects, averaged over `models` (folds). seq: uint8 codes of one chromosome;
    pos 1-based; ref/alt base codes. Returns logfc, abs_logfc, jsd and ref_logcounts, each [n]."""
    from regulome.variants import _windows
    c = INPUT_LEN // 2
    w = _windows(seq, pos - 1, INPUT_LEN)
    wr, wa = w.copy(), w.copy()
    wr[:, c], wa[:, c] = ref, alt
    out = {"logfc": [], "jsd": [], "ref_logcounts": []}
    for m in models:
        pr, cr = predict(m, wr, device, batch)
        pa, ca = predict(m, wa, device, batch)
        out["logfc"].append((ca - cr) / np.log(2))
        out["jsd"].append(jensen_shannon(pr, pa))
        out["ref_logcounts"].append(cr)
    res = {k: np.mean(v, 0) for k, v in out.items()}
    res["abs_logfc"] = np.abs(res["logfc"])
    return res
