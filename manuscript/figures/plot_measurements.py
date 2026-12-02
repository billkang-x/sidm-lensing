"""Reproduce the two manuscript figures from the accompanying numerical data."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent
data = json.loads((folder / "measurements.json").read_text(encoding="utf8"))
navy, orange = "#245379", "#b3541e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                     "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.axisbelow": True, "lines.markersize": 4})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), layout="constrained")
r = data["radius_pc"]
axes[0].plot(r, data["mass_change_percent"], "o-", color=navy)
axes[0].set_ylabel("Enclosed mass change (%)")
axes[0].set_title("Enclosed projected mass", loc="left")
axes[1].set_title("Surface-density slopes", loc="left")
axes[1].plot(r, data["slope_local"], "o-", color=navy, label="Adjacent annuli")
axes[1].plot(r, data["slope_mean"], "s--", color=orange, label="Enclosed mean", markersize=3.5)
axes[1].set_ylabel("Change in logarithmic slope")
axes[1].legend(loc="lower left", fontsize=8, frameon=False)
for ax in axes:
    ax.axhline(0, color="#747474", lw=0.7, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("Projected radius (pc)")
    ax.grid(axis="y", alpha=.17)
fig.savefig(folder / "projected.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
for ax, key, labels, title, xlabel in [
    (axes[0], "baseline_change", data["baseline_labels"], "Baseline length", "Projected baseline (million wavelengths)"),
    (axes[1], "band_change", list(map(str, range(1, 9))), "Frequency band", "Band number")]:
    values = np.asarray(data[key])
    ax.bar(range(len(values)), values, color=[navy if y < 0 else orange for y in values], width=.69)
    ax.set_xticks(range(len(values)), labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.axhline(0, color="#383838", lw=.8)
    ax.grid(axis="y", alpha=.18)
axes[0].set_ylim(-1400, 130)
axes[1].set_ylim(-500, 0)
axes[1].set_yticks(np.arange(-500, 1, 100))
axes[0].set_ylabel(r"Held-out score change, $\Delta Q$")
fig.savefig(folder / "visibility.pdf")
plt.close(fig)

