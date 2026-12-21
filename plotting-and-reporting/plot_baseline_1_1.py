"""Figures for experiment 1.1: the temperature variance spectrum of the 4096 baseline, and its per-seed metrics."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

metrics = json.load(open("results/1.1/metrics.json"))
grid_width_cells = 4096

figure, axis = plt.subplots(figsize=(8, 4.5))
for run in metrics["perSeed"]:
    shares = np.array(run["octaveVarianceShare"])
    lowest_wavenumber_of_octave = 2.0 ** np.arange(len(shares))
    wavelength_cells = grid_width_cells / lowest_wavenumber_of_octave
    axis.bar(np.arange(len(shares)) + 0.25 * (run["seed"] - 2), np.maximum(shares, 1e-18), width=0.25, label=f"seed {run['seed']}")
axis.set_yscale("log")
axis.set_xticks(np.arange(len(shares)))
axis.set_xticklabels([f"{int(w)}" if w >= 1 else f"{w:g}" for w in wavelength_cells], rotation=0)
axis.set_xlabel("Longest x-wavelength of the octave (cells of the 4096 grid)")
axis.set_ylabel("Share of temperature-row variance")
axis.axvspan(3.5, 5.5, color="tab:green", alpha=0.12, label="fine band guardrail (k 16–63)")
axis.axvspan(6.5, len(shares) - 0.5, color="gray", alpha=0.15, label="wavelengths of 32 cells and shorter: float rounding only")
axis.set_title("Baseline 4096×2048: temperature has no variance below ~64-cell wavelengths")
axis.legend(fontsize=8, loc="lower left")
figure.tight_layout()
figure.savefig("results/figures/1.1.1_temperature_variance_by_wavelength_octave.png", dpi=130)

figure, axes = plt.subplots(1, 4, figsize=(11, 3.4))
seeds = [run["seed"] for run in metrics["perSeed"]]
for axis, key, label in zip(
    axes,
    ["framesPerSecond", "nusselt", "plumeWavenumber", "fineScaleFraction"],
    ["Frames per second", "Nusselt number", "Plume wavenumber", "Fine-band variance share"],
):
    values = metrics[key]["values"]
    axis.bar([str(seed) for seed in seeds], values, color="tab:blue")
    axis.axhline(np.mean(values), color="black", linestyle="--", linewidth=1, label="mean")
    axis.set_title(label, fontsize=10)
    axis.set_xlabel("seed")
axes[0].axhline(60, color="tab:red", linewidth=1, label="target 60")
axes[0].legend(fontsize=8)
figure.suptitle("Baseline 4096×2048 (7 steps per frame): speed is stable, plume statistics vary by seed", fontsize=11)
figure.tight_layout()
figure.savefig("results/figures/1.1.2_baseline_metrics_per_seed.png", dpi=130)
print("ok")
