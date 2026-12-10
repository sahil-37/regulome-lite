"""Cross-cell transfer: score a K562-trained model against another cell type's measurements.

Every cell has the same DNA, so a sequence-only model predicts the same profile for every cell type.
The cross-cell model also reads ATAC measured in the target cell. This module scores any checkpoint on
another dataset (same genome and bins, e.g. GM12878 or HepG2), on the tracks both share, plus the naive
baseline of copying K562's measured track:

    evaluate_transfer("runs/xcell/dna_atac/best.pt", "/vol/gm12878_32bp", ["chr8"],
                      ["ctcf", "polr2a", "h3k27ac", "h3k4me3"], k562_root="/vol/k562_32bp")

Conventions: each dataset's targets are divided by its own per-track mean over the training
chromosomes, and so is its aux input. Both are things a user would have for a new sample: its ATAC,
and, for scoring only, its measured tracks.
"""
from __future__ import annotations

from torch import nn

from regulome.model import PearsonAccumulator
from regulome.train import evaluate, load_checkpoint, pick_device
from regulome.windows import WindowDataset, load_meta, track_scale


class _Select(nn.Module):
    """A model's outputs restricted to the given track columns."""

    def __init__(self, model, cols):
        super().__init__()
        self.model, self.cols = model, list(cols)

    def forward(self, seq, aux=None):
        out = self.model(seq, aux) if aux is not None else self.model(seq)
        return out[..., self.cols]


def evaluate_transfer(ckpt, root, chroms, tracks, max_windows=2000, device="auto", k562_root=None,
                      batch_size=32) -> dict:
    dev = pick_device(device)
    model, ck = load_checkpoint(ckpt, dev)
    dc = ck["config"]["data"]
    tracks = [t for t in tracks if t in ck["tracks"]]
    names = load_meta(root)["tracks"]
    own = track_scale(root, dc["train"])
    aux = ck.get("aux") or []
    ds = WindowDataset(root, chroms, dc["seq_len"], dc["crop_bins"], train=False, scale=own, tracks=tracks,
                       aux=aux, aux_scale=own[[names.index(a) for a in aux]] if aux else None,
                       max_windows=max_windows, no_seq=dc.get("no_seq", False),
                       target_pool=dc.get("target_pool", 1))
    sel = _Select(model, [ck["tracks"].index(t) for t in tracks]).to(dev)
    ev = evaluate(sel, ds, dev, batch_size, ck["config"]["train"].get("precision", "auto"),
                  loss_cfg=ck["config"]["train"])
    out = {"model": {"pearson": ev["pearson"], "pearson_mean": ev["pearson_mean"],
                     "peak_height_mean": ev["peak_height_mean"]}, "windows": len(ds), "tracks": tracks}
    if k562_root:
        out["copy_k562"] = copy_baseline(ds, k562_root, dc["train"])
    return out


def copy_baseline(ds: WindowDataset, k562_root, train_chroms) -> dict:
    """Pearson of the target cell's tracks with K562's *measured* tracks over the same windows."""
    k = WindowDataset(k562_root, [ds.windows[0][0]], ds.seq_len, ds.crop, train=False,
                      scale=track_scale(k562_root, train_chroms), tracks=ds.tracks, max_windows=1,
                      target_pool=ds.pool)
    k.windows = ds.windows                                    # same genome and bins: identical coordinates
    acc = PearsonAccumulator(len(ds.tracks))
    for i in range(len(ds)):
        a, b = ds[i], k[i]
        acc.update(b["y"][None], a["y"][None], (a["w"] & b["w"])[None])
    r = acc.compute()
    return {"pearson": dict(zip(ds.tracks, r.tolist(), strict=True)), "pearson_mean": float(r.mean())}


def summarize(results: dict) -> list[dict]:
    """Rows of (cell, method, track, r) for a results file."""
    rows = []
    for cell, by_method in results.items():
        for method, res in by_method.items():
            for t, r in res["pearson"].items():
                rows.append({"cell": cell, "method": method, "track": t, "pearson": r})
    return rows

