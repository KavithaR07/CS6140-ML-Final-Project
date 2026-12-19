"""EDA charts on development data only (nothing after December 31, 2019).

Development-period versions of two charts from src/eda_modeling_table.py, whose originals run to
October 2026 and so include the check period:

    results/figures/eda/development_next_day_returns.png   next-day returns, June 29, 2010 to Dec 31, 2019
    results/figures/eda/development_macro_inputs.png       market and macro inputs, 2009 to 2019

The macro chart shows the inputs the models use (VIX, 10-year yield, yield-curve slope, jobless claims).
Run build_modeling_table.py first.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "data" / "processed" / "modeling"
FIGS = ROOT / "results" / "figures" / "eda"
END = "2019-12-31"

COLOR = {"BRK-B": "#2a78d6", "PEP": "#eb6834", "TSLA": "#1baf7a"}
NAME = {"BRK-B": "Berkshire", "PEP": "PepsiCo", "TSLA": "Tesla"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
})


def title(fig, main, sub):
    fig.text(0.01, 0.985, main, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.935, sub, fontsize=10, color=INK2, va="top")


tables = {t: pd.read_csv(TABLES / f"{t}.csv", parse_dates=["date", "target_date"]) for t in COLOR}
FIGS.mkdir(parents=True, exist_ok=True)

# 1. Next-day returns: the label we predict ----------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
bins = np.arange(-10, 10.5, 0.5)
for ax, (t, d) in zip(axes, tables.items()):
    dev = d[(d.date >= "2010-06-29") & (d.target_date <= END)]
    r = dev["ret_next"].dropna() * 100
    w = np.ones(len(r)) / len(r) * 100
    ax.hist(r.clip(-10, 10), bins=bins, weights=w, color=COLOR[t], edgecolor=SURFACE, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(NAME[t])
    ax.set_xlabel("Next-day return (%)")
    ax.text(0.97, 0.95, f"up {np.mean(r > 0):.1%} of days\ntypical move ±{r.std():.1f}%\n"
            f"beyond ±5%: {np.mean(r.abs() > 5):.1%}",
            transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=9)
axes[0].set_ylabel("Share of days (%)")
title(fig, "Next-day returns, June 2010 to December 2019",
      "Each bar is a 0.5% slice. Moves past ±10% are piled into the end bars.")
fig.subplots_adjust(top=0.80, left=0.06, right=0.99, bottom=0.14, wspace=0.08)
fig.savefig(FIGS / "development_next_day_returns.png", dpi=200)
plt.close(fig)

# 2. Market and macro inputs, stressed periods shaded ------------------------------
m = tables["BRK-B"].set_index("date").loc["2009-01-01":END]
stress = m["VIX"] > 25
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
panels = [("VIX", "VIX, close from the day before (market fear gauge)", None, 1),
          ("DGS10", "10-year Treasury yield (%)", None, 1),
          ("T10Y2Y", "Yield curve slope: 10-year minus 2-year (%)", 0, 1),
          ("ICSA", "Initial jobless claims (thousands, weekly)", None, 1e-3)]
for ax, (col, label, ref, scale) in zip(axes.flat, panels):
    s = m[col] * scale
    lo, hi = s.min(), s.max()
    ax.fill_between(s.index, lo, hi, where=stress, color=GRID, alpha=0.9, lw=0, step="mid")
    ax.plot(s.index, s, color="#2a78d6", lw=1.2)
    if ref is not None:
        ax.axhline(ref, color=AXIS, lw=1)
    ax.set_title(label)
    ax.set_ylim(lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
title(fig, "The market and macro inputs, 2009 to 2019",
      "Gray bands: days the VIX was above 25 (stressed market). Values as known at each day's close.")
fig.subplots_adjust(top=0.84, left=0.06, right=0.98, bottom=0.06, hspace=0.35, wspace=0.18)
fig.savefig(FIGS / "development_macro_inputs.png", dpi=200)
plt.close(fig)

print("Saved 2 charts to results/figures/eda/")
