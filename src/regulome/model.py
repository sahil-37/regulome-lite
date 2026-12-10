"""Sequence -> multi-track chromatin signal: a small Basenji/Borzoi-style network.

    one-hot DNA [B, 4, L]
      -> stem conv + pool 2
      -> conv tower: residual conv blocks, each followed by pool 2   (total pooling = bin_size)
      -> [optional] + projected per-bin input tracks (aux, e.g. ATAC measured in the target cell)
      -> transformer encoder over bins (long-range interactions, e.g. enhancer-promoter);
         with attn_pool=p it runs on p-bin averages (p x fewer tokens, ~p^2 x cheaper attention),
         is upsampled back and added to the conv features, so the output stays at bin_size
      -> crop the edge bins, pointwise head, softplus                -> [B, out_bins, tracks]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Module):
    """BatchNorm -> GELU -> Conv1d (pre-activation, as in Basenji)."""

    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.norm = nn.BatchNorm1d(c_in)
        self.conv = nn.Conv1d(c_in, c_out, k, padding=k // 2)

    def forward(self, x):
        return self.conv(F.gelu(self.norm(x)))


class TowerStage(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.conv = ConvBlock(c_in, c_out, k)
        self.res = ConvBlock(c_out, c_out, 1)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv(x)
        return self.pool(x + self.res(x))


class SeqModel(nn.Module):
    def __init__(self, n_tracks: int, seq_len: int, bin_size: int = 32, crop_bins: int = 64,
                 channels=(64, 96, 128, 160, 192), stem_kernel: int = 15, conv_kernel: int = 5,
                 n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1, attn_pool: int = 1,
                 aux_tracks: int = 0, aux_dropout: float = 0.0):
        super().__init__()
        if 2 ** len(channels) != bin_size:
            raise ValueError(f"{len(channels)} pooling stages give {2 ** len(channels)} bp bins, not {bin_size}")
        self.seq_len, self.bin_size, self.crop = seq_len, bin_size, crop_bins
        self.n_bins = seq_len // bin_size
        if self.n_bins % attn_pool:
            raise ValueError(f"attn_pool {attn_pool} does not divide {self.n_bins} bins")
        self.attn_pool, self.aux_tracks, self.aux_dropout = attn_pool, aux_tracks, aux_dropout
        self.stem = nn.Sequential(nn.Conv1d(4, channels[0], stem_kernel, padding=stem_kernel // 2),
                                  nn.MaxPool1d(2))
        self.tower = nn.Sequential(*[TowerStage(a, b, conv_kernel) for a, b in zip(channels[:-1], channels[1:], strict=True)])
        d = channels[-1]
        self.aux = nn.Linear(aux_tracks, d) if aux_tracks else None
        self.pos = nn.Parameter(torch.randn(1, self.n_bins // attn_pool, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * d, n_tracks))

    @property
    def out_bins(self) -> int:
        return self.n_bins - 2 * self.crop

    def embed(self, seq: torch.Tensor) -> torch.Tensor:
        """uint8/long base codes [B, L] -> one-hot float [B, 4, L]; N becomes all zeros."""
        return F.one_hot(seq.long(), 5)[..., :4].transpose(1, 2).float()

    def forward(self, seq: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        """seq [B, L] base codes (or one-hot [B, 4, L]); aux [B, n_bins, aux_tracks] signal, all window bins."""
        x = seq if seq.is_floating_point() else self.embed(seq)
        x = self.tower(self.stem(x)).transpose(1, 2)            # [B, bins, d]
        if self.aux is not None:
            if aux is None:
                raise ValueError("this model takes aux input tracks")
            a = torch.log1p(aux.to(x.dtype))
            if self.training and self.aux_dropout > 0:     # hide the whole aux input for some windows, so
                keep = torch.rand(a.shape[0], 1, 1, device=a.device) >= self.aux_dropout   # DNA keeps a say
                a = a * keep
            x = x + self.aux(a)
        if self.attn_pool > 1:
            h = F.avg_pool1d(x.transpose(1, 2), self.attn_pool).transpose(1, 2)
            x = x + self.trunk(h + self.pos).repeat_interleave(self.attn_pool, dim=1)
        else:
            x = self.trunk(x + self.pos)
        x = x[:, self.crop:self.n_bins - self.crop]
        return F.softplus(self.head(x))


def soft_clip(y: torch.Tensor, clip: float) -> torch.Tensor:
    """Compress extreme targets: y below `clip`, clip + sqrt(y - clip) above (Basenji2)."""
    return torch.where(y > clip, clip + torch.sqrt(torch.clamp(y - clip, min=0)), y)


def poisson_loss(pred, y, w, clip: float | None = 32.0) -> torch.Tensor:
    """Poisson NLL per bin and track, averaged over unmasked bins."""
    if clip:
        y = soft_clip(y, clip)
    nll = pred - y * torch.log(pred + 1e-8)
    m = w.unsqueeze(-1).to(nll.dtype)
    return (nll * m).sum() / (m.sum() * nll.shape[-1]).clamp(min=1)


def poisson_multinomial_loss(pred, y, w, clip: float | None = None, total_weight: float = 0.2,
                              eps: float = 1e-7) -> torch.Tensor:
    """Borzoi-style loss: separate *how much* signal a window has from *where* it is.

    Per window and track: a Poisson term on the total over unmasked bins (the count), plus a multinomial
    term on how that total is shared across bins (the shape). Per-bin Poisson ties the two together, and
    with soft-clipped targets it learns to under-call tall peaks. Both terms are divided by the number
    of unmasked bins, so the scale is comparable to `poisson_loss`.
    """
    if clip:
        y = soft_clip(y, clip)
    m = w.unsqueeze(-1).to(pred.dtype)
    p, t = pred * m, y * m
    sp, st = p.sum(1), t.sum(1)                                   # [B, T]
    n = m.sum(1).clamp(min=1)                                     # [B, 1]
    total = (sp - st * torch.log(sp + eps)) / n
    shape = -(t * torch.log((p + eps) / (sp.unsqueeze(1) + eps))).sum(1) / n
    return (shape + total_weight * total).mean()


class PeakHeight:
    """Mean predicted / mean real signal over bins whose real value is above a per-track threshold
    (the top 1% of the evaluation set). 1.0 = peaks at the right height; the first model reached ~0.1."""

    def __init__(self, threshold):
        self.thr = torch.as_tensor(threshold, dtype=torch.float64)
        self.s = torch.zeros(2, len(self.thr), dtype=torch.float64)   # sum pred, sum real

    @torch.no_grad()
    def update(self, pred, y, w):
        x, t = pred.float().flatten(0, 1).cpu().double(), y.float().flatten(0, 1).cpu().double()
        k = w.flatten().cpu().unsqueeze(-1) & (t > self.thr)
        self.s += torch.stack([(x * k).sum(0), (t * k).sum(0)])

    def compute(self) -> torch.Tensor:
        return (self.s[0] / self.s[1].clamp(min=1e-12)).float()


class PearsonAccumulator:
    """Streaming per-track Pearson r between log1p(pred) and log1p(target) over unmasked bins."""

    def __init__(self, n_tracks: int):
        self.s = torch.zeros(6, n_tracks, dtype=torch.float64)     # n, x, y, xx, yy, xy

    @torch.no_grad()
    def update(self, pred, y, w):
        x = torch.log1p(pred.float()).flatten(0, 1).cpu().double()      # MPS has no float64
        t = torch.log1p(y.float()).flatten(0, 1).cpu().double()
        k = w.flatten().cpu()
        x, t = x[k], t[k]
        self.s += torch.stack([torch.full_like(x[0], len(x)), x.sum(0), t.sum(0),
                               (x * x).sum(0), (t * t).sum(0), (x * t).sum(0)])

    def compute(self) -> torch.Tensor:
        n, sx, sy, sxx, syy, sxy = self.s
        cov = sxy / n - sx * sy / n ** 2
        vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        return (cov / torch.sqrt(vx * vy).clamp(min=1e-12)).float()


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def receptive_field_note(model: SeqModel) -> str:
    return (f"{model.seq_len:,} bp in, {model.out_bins} x {model.bin_size} bp bins out "
            f"({model.out_bins * model.bin_size:,} bp), {n_params(model) / 1e6:.2f} M params, "
            f"attention over {model.n_bins} bins")
