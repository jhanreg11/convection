[Notebook](../notebook.md) › Phase 1

[Contents](../notebook.md#contents)

# Phase 1 — Hillclimb: a 4096-wide grid at 60 FPS

*Status: In progress*

| ID | Experiment | Outcome | Date |
|---|---|---|---|
| [1.1](#e1.1) | Baseline and frozen evaluator | 4.80 FPS at 4096×2048; temperature has no variance below 64-cell wavelengths | 2026-12-21 |

This phase runs a time-boxed hillclimb (4 hours, from 12:24). Every experiment branches from the incumbent, is measured with the frozen evaluator `analysis/evaluate.py` on seeds 1–3, and is compared with the fidelity reference from 1.1. The plan, the intake answers and the candidate queue are in [plans/hillclimb/plan.md](../plans/hillclimb/plan.md). The leaderboard is [results/hillclimb_leaderboard.csv](../results/hillclimb_leaderboard.csv).

<a id="e1.1"></a>

## 1.1 · Baseline and frozen evaluator

*2026-12-21 12:24–13:02 · commit b286d8f (code), 4d91f72 (results)*

### Motivation

The hillclimb needs a measurement that a script can repeat, and a fidelity reference to compare candidates against. The baseline is the solver as it was at the start: FFT along x and a tridiagonal solve along y (parallel cyclic reduction) for temperature diffusion, velocity diffusion and pressure, all on the 4096×2048 grid, with 7 steps per frame (step size 3 cells of free-fall motion).

### Method

- The evaluator starts a private headless Chrome with WebGPU on the NVIDIA GPU, and opens the page with `?width=4096&seed=S&instant&offscreen`.
- `instant` skips the 3-second intro animation, so every run starts from the same state for a given seed.
- `offscreen` renders into a texture instead of the canvas. Headless Chrome cannot present a WebGPU canvas on this GPU: the page loses its device with `VK_ERROR_OUT_OF_DEVICE_MEMORY` (compute-only pages work). The page then keeps at most 2 frames in flight, like a swapchain, so the frame rate follows the GPU.
- Frame rate: from the simulation's own frame completion stamps over tank time [2, 8). A first version counted the browser's animation ticks and reported 60 FPS; the simulation advanced only 0.00082 tank time per tick, which exposed the error.
- Fidelity: 21 samples of the temperature field from tank time 10 to 20. Nusselt number = mean temperature gradient at the two plates × (H − 1). Plume wavenumber = power-weighted mean wavenumber (k ≤ 64) of the mid-height row. Fine-band share = share of row variance at k in [16, 64), over 32 rows from 10% to 90% height.
- `analysis/test_evaluate_math.py` checks that the spectrum code puts all the power of a pure sine at its wavenumber.

### Expected result

About 5–7 FPS, from a linear scale-up of 2048×1024 timings.

### Observed

The baseline runs at **4.80 ± 0.02 FPS** (209.7 ms 90th-percentile frame time), 12.5× below the 60 FPS target. All correctness guardrails pass.

![Temperature variance by wavelength octave](../results/figures/1.1.1_temperature_variance_by_wavelength_octave.png)

**Fig 1.1.1.** Share of temperature-row variance in each x-wavenumber octave, for seeds 1–3, averaged over 21 samples. 95% of the variance is at wavelengths longer than 256 cells. Variance falls by six orders of magnitude between the 128-cell and the 32-cell octaves. Below 32 cells only float rounding remains (about 1e-12).

Fig 1.1.1 changed the plan. The original fine-scale guardrail (variance at wavelengths shorter than 16 cells) measured only rounding noise. The physical reason: thermal diffusivity is κ = 1/√(Ra·Pr) = 1e-4, so a 32-cell wavelength (0.016 tank heights) decays at a rate of κ(2π/λ)² ≈ 16 per tank time unit, faster than the flow can create it. At these parameters the flow is resolved with a grid about 4× coarser than 4096. The guardrail now checks the finest band that has real variance: k in [16, 64), within 25% of the reference.

![Baseline metrics per seed](../results/figures/1.1.2_baseline_metrics_per_seed.png)

**Fig 1.1.2.** Baseline metrics for seeds 1–3. Frame rate varies by 0.5%. The Nusselt number varies by 4%. The plume wavenumber (5.15, 2.23, 5.36) and the fine-band share (0.044, 0.026, 0.047) vary by about 30–40%, because the flow is chaotic and the window is only 10 tank time units long.

| Metric (mean of seeds 1–3) | Value | Spread (standard deviation) |
|---|---|---|
| Frames per second | 4.80 | 0.02 |
| Nusselt number | 17.34 | 0.68 |
| Plume wavenumber | 4.25 | 1.75 |
| Fine-band variance share | 0.0393 | 0.011 |
| Simulated tank time per frame | 0.01026 | 0 |

### Failures and outliers

Seed 2 is the outlier for the plume statistics: its mid-height row has a wavenumber of 2.23 against about 5.2 for seeds 1 and 3. The seed-to-seed spread of the plume wavenumber (41%) and the fine-band share (28%) is larger than their tolerances (10% and 25%). A candidate can therefore fail these two guardrails from seed noise alone. Paired comparisons (same seed against the same seed) are more informative than the means.

### Reproduce

1. Run `python3 analysis/evaluate.py --width 4096 --seeds 1,2,3 --write-reference --out results/1.1/metrics.json` (about 21 minutes).
2. Run `python3 analysis/test_evaluate_math.py`.
3. Run `python3 plotting-and-reporting/plot_baseline_1_1.py`.

[Contents](../notebook.md#contents)
