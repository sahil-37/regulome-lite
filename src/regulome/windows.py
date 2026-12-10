"""Training windows over the per-chromosome arrays written by `regulome.dataset`.

A window is `seq_len` bp of sequence. The model predicts the central bins:
`seq_len / bin_size - 2 * crop_bins` of them. The crop keeps context on both sides of every
predicted bin.

    WindowDataset(root, ["chr21"], seq_len=16384, crop_bins=64, train=True)[i] ->
        seq     uint8  [seq_len]          base codes, A0 C1 G2 T3 N4
        y       float  [out_bins, tracks] signal / per-track scale
        w       bool   [out_bins]         False on blacklisted bins (excluded from loss and metrics)
        aux     float  [win_bins, n_aux]  only with `aux`: input tracks over the whole window / aux scale
        w2      bool   [out_bins]         only with `exclude`: w and not excluded (e.g. homology mask)

`lowmap` ({chrom: bool per bin}, see mappability.py) marks bins whose signal is missing because reads
can't map there; they are treated like blacklisted bins (out of the loss, the metrics and window choice).

`tracks` picks the predicted tracks by name (default: all), `aux` the input tracks. `scale` is always
per track of the dataset (meta.json order); the selected tracks use their own entries. `target_pool=p`
averages targets over p bins (32 bp -> 128 bp with p=4); a pooled bin is masked if any part is.
`no_seq` replaces the DNA with N (the ATAC-only baseline of the cross-cell model).

Training windows are augmented with a small random shift and, half the time, the reverse
complement. All 8 tracks are unstranded, so reversing the bins is the correct target.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_meta(root: str | Path) -> dict:
    return json.loads((Path(root) / "meta.json").read_text())


def track_scale(root: str | Path, chroms: list[str]) -> np.ndarray:
    """Mean signal per track over unmasked bins of `chroms`: divides targets to put tracks on one scale."""
    root = Path(root)
    total, n = 0.0, 0
    for c in chroms:
        y = np.load(root / "targets" / f"{c}.npy", mmap_mode="r")
        keep = ~np.load(root / "mask" / f"{c}.npy")
        for s in range(0, len(y), 1 << 20):
            blk = np.asarray(y[s:s + (1 << 20)], dtype=np.float64)[keep[s:s + (1 << 20)]]
            total = total + blk.sum(axis=0)
            n += len(blk)
    return np.maximum(total / max(n, 1), 1e-6).astype(np.float32)


def n_fraction_per_bin(seq: np.ndarray, n_bins: int, bin_size: int) -> np.ndarray:
    out = np.empty(n_bins, dtype=np.float32)
    step = 1 << 16
    for b in range(0, n_bins, step):
        e = min(b + step, n_bins)
        out[b:e] = (seq[b * bin_size:e * bin_size].reshape(e - b, bin_size) == 4).mean(axis=1)
    return out


class WindowDataset(Dataset):
    def __init__(self, root, chroms, seq_len, crop_bins, train, scale=None, stride_bins=None,
                 max_masked=0.25, max_n=0.1, max_shift=3, rc=True, max_windows=None, tracks=None, aux=None,
                 aux_scale=None, target_pool=1, exclude=None, no_seq=False, lowmap=None):
        self.root = Path(root)
        meta = load_meta(root)
        self.bin_size = meta["bin_size"]
        self.all_tracks = meta["tracks"]
        self.tracks = list(tracks or self.all_tracks)
        self.aux_tracks = list(aux or [])
        missing = sorted(set(self.tracks + self.aux_tracks) - set(self.all_tracks))
        if missing:
            raise ValueError(f"tracks {missing} are not in {root} ({self.all_tracks})")
        self._out_idx = [self.all_tracks.index(t) for t in self.tracks]
        self._aux_idx = [self.all_tracks.index(t) for t in self.aux_tracks]
        if seq_len % self.bin_size:
            raise ValueError("seq_len must be a multiple of bin_size")
        self.seq_len, self.crop = seq_len, crop_bins
        self.win_bins = seq_len // self.bin_size
        self.out_bins = self.win_bins - 2 * crop_bins
        if self.out_bins % target_pool or crop_bins % target_pool:
            raise ValueError(f"target_pool {target_pool} must divide crop_bins and the predicted bins")
        self.pool = target_pool
        self.train, self.max_shift, self.rc = train, max_shift if train else 0, rc and train
        self.scale_all = np.asarray(scale if scale is not None else track_scale(root, chroms), dtype=np.float32)
        if len(self.scale_all) != len(self.all_tracks):
            raise ValueError(f"scale has {len(self.scale_all)} entries for {len(self.all_tracks)} tracks")
        self.scale = self.scale_all[self._out_idx]
        if self.aux_tracks:
            a = aux_scale if aux_scale is not None else track_scale(root, chroms)[self._aux_idx]
            self.aux_scale = np.asarray(a, dtype=np.float32)
        self.exclude = exclude or {}
        self.lowmap = lowmap or {}
        self.no_seq = no_seq                                      # all-N sequence: an aux-only baseline
        self._peak_thr = None
        stride = stride_bins or (self.win_bins // 2 if train else self.out_bins)

        windows = []
        for c in chroms:
            mask = np.load(self.root / "mask" / f"{c}.npy")
            if c in self.lowmap:
                mask = mask | self.lowmap[c]
            seq = np.load(self.root / "seq" / f"{c}.npy", mmap_mode="r")
            nfrac = n_fraction_per_bin(seq, len(mask), self.bin_size)
            for b0 in range(0, len(mask) - self.win_bins + 1, stride):
                out = slice(b0 + crop_bins, b0 + self.win_bins - crop_bins)
                if mask[out].mean() <= max_masked and nfrac[b0:b0 + self.win_bins].mean() <= max_n:
                    windows.append((c, b0))
        if max_windows and len(windows) > max_windows:            # evenly spaced, deterministic
            idx = np.linspace(0, len(windows) - 1, max_windows).round().astype(int)
            windows = [windows[i] for i in idx]
        self.windows = windows
        self._arrays: dict = {}

    def __len__(self):
        return len(self.windows)

    def _get(self, chrom):
        # opened lazily so each DataLoader worker holds its own memory maps
        if chrom not in self._arrays:
            self._arrays[chrom] = tuple(np.load(self.root / d / f"{chrom}.npy", mmap_mode="r")
                                        for d in ("seq", "targets", "mask"))
        return self._arrays[chrom]

    @property
    def out_bin_size(self) -> int:
        return self.bin_size * self.pool

    @property
    def n_out(self) -> int:
        return self.out_bins // self.pool

    def peak_threshold(self, q: float = 0.99) -> np.ndarray:
        """Per-track q-quantile of the (scaled, pooled) targets over this dataset's unmasked output bins."""
        if self._peak_thr is None:
            ys = []
            for i in range(len(self)):
                it = self._item(i, shift=0, flip=False)
                ys.append(it["y"].numpy()[it["w"].numpy()])
            self._peak_thr = np.quantile(np.concatenate(ys), q, axis=0) if ys else np.zeros(len(self.tracks))
        return self._peak_thr

    def __getitem__(self, i):
        shift = int(torch.randint(-self.max_shift, self.max_shift + 1, ()).item()) if self.max_shift else 0
        flip = bool(self.rc and torch.rand(()).item() < 0.5)
        return self._item(i, shift, flip)

    def _item(self, i, shift, flip):
        chrom, b0 = self.windows[i]
        seq, y, mask = self._get(chrom)
        s = b0 * self.bin_size + shift
        lo, hi = max(s, 0), min(s + self.seq_len, len(seq))
        codes = np.full(self.seq_len, 4, dtype=np.uint8)
        if not self.no_seq:
            codes[lo - s:hi - s] = seq[lo:hi]
        out = slice(b0 + self.crop, b0 + self.win_bins - self.crop)
        tgt = np.asarray(y[out], dtype=np.float32)[:, self._out_idx] / self.scale
        w = ~np.asarray(mask[out])
        lm = self.lowmap.get(chrom)
        if lm is not None:
            w &= ~np.asarray(lm[out])
        ex = self.exclude.get(chrom)
        w2 = w & ~np.asarray(ex[out]) if ex is not None else None
        if self.pool > 1:
            tgt = tgt.reshape(-1, self.pool, tgt.shape[1]).mean(1)
            w = w.reshape(-1, self.pool).all(1)
            w2 = w2.reshape(-1, self.pool).all(1) if w2 is not None else None
        a = None
        if self.aux_tracks:
            a = np.asarray(y[b0:b0 + self.win_bins], dtype=np.float32)[:, self._aux_idx] / self.aux_scale
        if flip:
            codes = np.where(codes < 4, 3 - codes, 4).astype(np.uint8)[::-1]
            tgt, w = tgt[::-1], w[::-1]
            w2 = w2[::-1] if w2 is not None else None
            a = a[::-1] if a is not None else None
        item = {"seq": torch.from_numpy(codes.copy()), "y": torch.from_numpy(tgt.copy()),
                "w": torch.from_numpy(w.copy())}
        if a is not None:
            item["aux"] = torch.from_numpy(np.nan_to_num(a).copy())
        if w2 is not None:
            item["w2"] = torch.from_numpy(w2.copy())
        return item

    def window_coords(self, i) -> tuple[str, int, int]:
        """(chrom, start, end) in bp of the predicted bins of window i."""
        chrom, b0 = self.windows[i]
        return chrom, (b0 + self.crop) * self.bin_size, (b0 + self.win_bins - self.crop) * self.bin_size
