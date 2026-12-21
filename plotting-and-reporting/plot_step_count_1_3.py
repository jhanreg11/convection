"""Figures for experiments 1.2 and 1.3: frame time against steps per frame, and paired fidelity ratios against the baseline."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

runs = {experiment_id: json.load(open(f"results/{experiment_id}/metrics.json")) for experiment_id in ["1.1", "1.2", "1.3"]}
steps_per_frame = {"1.1": 7, "1.2": 2, "1.3": 1}

figure, axis = plt.subplots(figsize=(7, 4.2))
for experiment_id, metrics in runs.items():
    frame_time_ms = [1000 / fps for fps in metrics["framesPerSecond"]["values"]]
    axis.bar(str(steps_per_frame[experiment_id]), np.mean(frame_time_ms), color="tab:blue")
    axis.text(str(steps_per_frame[experiment_id]), np.mean(frame_time_ms) + 4, f"{experiment_id}: {metrics['primaryMetric']:.1f} FPS", ha="center", fontsize=9)
axis.axhline(1000 / 60, color="tab:red", linestyle="--", label="60 FPS (16.7 ms)")
axis.set_xlabel("Physics steps per frame (same 0.01 tank time per frame)")
axis.set_ylabel("Mean frame time (ms), seeds 1–3")
axis.set_title("Frame time is about 30 ms per step at 4096×2048")
axis.legend()
figure.tight_layout()
figure.savefig("results/figures/1.3.1_frame_time_by_steps_per_frame.png", dpi=130)

metric_labels = {"nusselt": "Nusselt number", "plumeWavenumber": "Plume wavenumber", "fineScaleFraction": "Fine-band variance share"}
tolerances = {"nusselt": 0.10, "plumeWavenumber": 0.10, "fineScaleFraction": 0.25}
figure, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
seeds = [1, 2, 3]
bar_width = 0.38
for axis, (key, label) in zip(axes, metric_labels.items()):
    baseline_values = np.array(runs["1.1"][key]["values"])
    for offset, experiment_id in zip([-bar_width / 2, bar_width / 2], ["1.2", "1.3"]):
        ratios = np.array(runs[experiment_id][key]["values"]) / baseline_values
        axis.bar(np.arange(3) + offset, ratios, width=bar_width, label=f"{experiment_id} ({steps_per_frame[experiment_id]} step{'s' if steps_per_frame[experiment_id] > 1 else ''})")
    axis.axhline(1, color="black", linewidth=1)
    axis.axhspan(1 - tolerances[key], 1 + tolerances[key], color="tab:green", alpha=0.12, label=f"tolerance on the mean (±{tolerances[key]:.0%})")
    axis.set_xticks(np.arange(3))
    axis.set_xticklabels([f"seed {seed}" for seed in seeds])
    axis.set_title(label, fontsize=10)
    axis.set_ylim(0.6, 1.45)
axes[0].set_ylabel("Ratio to baseline, same seed")
axes[0].legend(fontsize=7, loc="lower left")
figure.suptitle("Fewer steps per frame: heat flux holds; plumes get sharper (fine band up 22–28% at 1 step)", fontsize=11)
figure.tight_layout()
figure.savefig("results/figures/1.3.2_paired_fidelity_ratios.png", dpi=130)
print("ok")
