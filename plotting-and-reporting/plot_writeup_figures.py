"""Data figures for WRITEUP.md: a simulation snapshot, the mean temperature profile, the Rayleigh-number regimes, and resolution cost."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
snapshot = np.load("data/writeup_snapshot_seed1.npz")
temperature = snapshot["temperature"]
height_cells, width_cells = temperature.shape
cells_between_plates = height_cells - 1

# Snapshot with flow arrows. Row 0 is the hot bottom plate, so draw with origin at the bottom.
figure, axis = plt.subplots(figsize=(10, 5.6))
axis.imshow(temperature, cmap="gray_r", origin="lower", extent=[0, 2, 0, 1], vmin=0, vmax=1, interpolation="bilinear")
arrow_spacing = 32
rows = np.arange(arrow_spacing // 2, height_cells, arrow_spacing)
columns = np.arange(arrow_spacing // 2, width_cells, arrow_spacing)
grid_columns, grid_rows = np.meshgrid(columns, rows)
velocity_x = snapshot["velocity_x_cells_per_step"][grid_rows, grid_columns]
velocity_y = snapshot["velocity_y_cells_per_step"][grid_rows, grid_columns]
axis.quiver(grid_columns / width_cells * 2, grid_rows / cells_between_plates, velocity_x, velocity_y, color="tab:red", scale=12, width=0.0025, alpha=0.9)
axis.add_patch(Rectangle((0, -0.035), 2, 0.03, color="#c0392b", clip_on=False))
axis.add_patch(Rectangle((0, 1.005), 2, 0.03, color="#2e86de", clip_on=False))
axis.text(1, -0.07, "hot plate (T = 1)", ha="center", va="top", color="#c0392b", fontsize=11)
axis.text(1, 1.07, "cold plate (T = 0)", ha="center", va="bottom", color="#2e86de", fontsize=11)
axis.set_xlabel("width (tank heights; the sides wrap around)")
axis.set_ylabel("height (tank heights)")
axis.set_title(f"A real frame: black = hot, white = cold, red arrows = flow (Ra 3.2 million, Pr 32, t = {float(snapshot['sim_time']):.0f})", pad=34, fontsize=11)
axis.set_ylim(-0.12, 1.12)
figure.tight_layout()
figure.savefig("writeup-figures/snapshot_with_flow.png", dpi=140)

# Horizontally averaged temperature against height: thin boundary layers at the plates, well mixed in between.
mean_temperature = temperature.mean(axis=1)
height_tank_units = np.arange(height_cells) / cells_between_plates
nusselt_bottom = (mean_temperature[0] - mean_temperature[1]) * cells_between_plates
boundary_layer_thickness = 1 / (2 * nusselt_bottom)
figure, axis = plt.subplots(figsize=(6.5, 5))
axis.plot(1 - height_tank_units, height_tank_units, color="gray", linestyle=":", label="no flow: straight line (pure conduction)")
axis.plot(mean_temperature, height_tank_units, color="black", linewidth=2, label="with convection (this simulation)")
for edge in [boundary_layer_thickness, 1 - boundary_layer_thickness]:
    axis.axhline(edge, color="tab:orange", linewidth=1)
axis.axhspan(0, boundary_layer_thickness, color="tab:orange", alpha=0.15, label=f"boundary layers (≈ 1/(2·Nu) = {boundary_layer_thickness:.3f} of the height)")
axis.axhspan(1 - boundary_layer_thickness, 1, color="tab:orange", alpha=0.15)
axis.set_xlabel("temperature averaged across the width")
axis.set_ylabel("height (tank heights)")
axis.set_title("Temperature drops almost entirely inside thin layers at the plates", fontsize=11)
axis.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 0.12))
figure.tight_layout()
figure.savefig("writeup-figures/mean_temperature_profile.png", dpi=140)
print(f"Nusselt from the bottom plate of this snapshot: {nusselt_bottom:.1f}")

# Rayleigh-number regimes on a log axis.
figure, axis = plt.subplots(figsize=(10, 2.6))
regimes = [(1e2, 1.7e3, "#d6eaf8", "still:\nheat conducts"), (1.7e3, 5e4, "#aed6f1", "steady\nrolls"), (5e4, 1e8, "#f9e79f", "wobbly plumes\n(merge, split)"), (1e8, 1e11, "#f5b7b1", "turbulence")]
for low, high, color, label in regimes:
    axis.axvspan(low, high, color=color)
    axis.text(10**5.25 if low == 5e4 else np.sqrt(low * high), 0.5, label, ha="center", va="center", fontsize=10)
axis.axvline(10**6.5, color="black", linewidth=2)
axis.text(10**6.6, 1.3, "◀ this simulation: Ra = 10^6.5 ≈ 3.2 million", ha="left", va="center", fontsize=10, fontweight="bold")
axis.annotate("", xy=(10**3, -0.25), xytext=(10**9, -0.25), arrowprops={"arrowstyle": "<->", "color": "#555"})
axis.text(10**4.9, -0.42, "slider range (10^3 to 10^9)", ha="center", fontsize=9, color="#555")
axis.set_xscale("log")
axis.set_xlim(1e2, 1e11)
axis.set_ylim(-0.55, 1.7)
axis.set_yticks([])
axis.spines["left"].set_visible(False)
axis.set_xlabel("Rayleigh number (how hard buoyancy drives the liquid against viscosity and diffusion)")
figure.tight_layout()
figure.savefig("writeup-figures/rayleigh_regimes.png", dpi=140)

# Cost of resolution: cells and steps both grow, measured frame rate falls.
widths = [1024, 2048, 4096]
cells_millions = [w * w / 2 / 1e6 for w in widths]
steps_per_frame = [round(0.01 * (w / 2 - 1) / 3) for w in widths]
relative_work = [c * s for c, s in zip(cells_millions, steps_per_frame)]
figure, axes = plt.subplots(1, 3, figsize=(11, 3.6))
labels = [f"{w}×{w // 2}" for w in widths]
axes[0].bar(labels, cells_millions, color="tab:blue")
axes[0].set_title("Cells (millions)")
axes[1].bar(labels, steps_per_frame, color="tab:purple")
axes[1].set_title("Steps per frame (3-cell step limit)")
axes[2].bar(labels, [w / relative_work[0] for w in relative_work], color="tab:red")
axes[2].set_title("Work per frame (× the 1024 grid)")
for axis, values in zip(axes, [cells_millions, steps_per_frame, [w / relative_work[0] for w in relative_work]]):
    for index, value in enumerate(values):
        axis.text(index, value, f"{value:.3g}", ha="center", va="bottom", fontsize=10)
    axis.set_ylim(0, max(values) * 1.18)
figure.suptitle("Each doubling of width gives 4× the cells and about 2× the steps, so roughly 8× the work", fontsize=12)
figure.tight_layout()
figure.savefig("writeup-figures/resolution_cost.png", dpi=140)
print("ok")
