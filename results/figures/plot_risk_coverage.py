"""results/uq_test_chr9.json -> risk_coverage_chr9.png (run with any Python that has matplotlib)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
res = json.loads((here.parent / "uq_test_chr9.json").read_text())
gates = [("accessibility", "most accessible in K562", "#257de0", "-"),
         ("abs_mu", "largest predicted effect", "#f47230", "-"),
         ("snr", "largest effect / disagreement", "#00b894", "-"),
         ("sd", "lowest seed disagreement", "#6a4ce2", "-"),
         ("random", "random", "#9a9a9a", "--")]
TXT, TXT2, GRID = "#191919", "#666666", "#ececec"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, cell in zip(axes, ["K562", "HEPG2"], strict=True):
    rc = [r for r in res[cell]["risk_coverage"]]
    for g, label, col, ls in gates:
        pts = sorted((r["coverage"], r["ap_abs_mu"]) for r in rc if r["gate"] == g)
        ax.plot([100 * c for c, _ in pts], [a for _, a in pts], ls, color=col, lw=2, marker="o", ms=5,
                label=label)
    base = res[cell]["emvar"] / res[cell]["n"]
    ax.axhline(base, color=GRID, lw=1)
    ax.set_title(f"{cell} MPRA, chr9 ({res[cell]['n']:,} variants)", loc="left", color=TXT, fontsize=10)
    ax.invert_xaxis()
    ax.set_xticks([100, 80, 60, 40])
    ax.set_xlabel("% of variants kept (most confident first)", color=TXT2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TXT2)
axes[0].set_ylabel("emVar average precision of |predicted effect|", color=TXT2)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Filtering on seed disagreement removes the real effects; filtering on accessibility helps",
             x=0.01, ha="left", color=TXT, fontsize=11, weight="bold")
fig.tight_layout()
fig.savefig(here / "risk_coverage_chr9.png", dpi=150, facecolor="white")
