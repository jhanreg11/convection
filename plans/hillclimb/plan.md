# Hillclimb: 4096-wide grid at 60 FPS with the same physical parameters

Phase: 1. Started: 2026-12-21 12:24. Deadline: 2026-12-21 16:24. Budget: 4 h. Reserve: 36 min (from 15:48).

The user does not want this project published anywhere. Publishing is off (`experimentalist.json`). Do not push, do not create a remote, do not upload artifacts. Local commits and worktrees are allowed.

## Problem

A WebGPU 2D Rayleigh–Bénard convection simulation (Boussinesq, periodic in x, no-slip fixed-temperature plates in y) runs in Chrome.
The physics is in tank units (height 1, free-fall time 1). Each frame advances `speed` = 0.01 tank time units.
Each step: semi-Lagrangian advection (`advect`), implicit diffusion of temperature and velocity, and a pressure projection.
All implicit solves are direct: FFT along x, tridiagonal solve along y by parallel cyclic reduction, inverse FFT.
The step size is CFL = 3 cells, so the number of steps per frame is `round(speed * (H - 1) / 3)`.
At 4096×2048 that is 7 steps per frame.

Hardware: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB, 35 W power limit, memory-bandwidth bound kernels), Intel i7 (20 threads), 62 GB RAM. Chrome 157 with WebGPU on Vulkan.
Measured before the hillclimb: 2048×1024 costs about 5 ms of GPU time per step. A linear estimate for 4096×2048 is about 21 ms per step, so about 150 ms per frame (about 7 FPS).

## Intake
- Primary metric: average frames per second at a 4096×2048 temperature grid, Ra = 10^6.5, Pr = 10^1.5, speed = 0.01 tank time per frame. Higher is better. Target: 60 FPS. Companion: 90th-percentile frame time at or below 16.7 ms.
- Guardrails:
  - Fidelity against a reference run (the incumbent baseline solver at CFL 3, same seeds, same start state):
    - Nusselt number (heat flux through the plates) averaged over the measurement window: within 10% of reference.
    - Plume wavenumber (power-weighted mean x-wavenumber of mid-height temperature, k ≤ 64): within 10% of reference.
    - Fine-band temperature variance share (share of temperature-row variance at x-wavenumbers k in [16, 64), wavelengths of 64–256 cells at 4096): within 25% of reference.
      Changed at 12:41 from "variance at wavelengths shorter than 16 cells". The 4096 reference has about 1e-12 of its variance there (float rounding): thermal diffusion at these parameters erases detail below about 64 cells. See the 1.1 notebook entry.
    - The temperature field must be stored and evolved on the 4096×2048 grid (the evaluator checks the grid size; the analysis agent checks the code).
  - Correctness: mean |divergence| after projection at most 1e-3 of the maximum speed (on the grid where velocity lives); temperature in [0, 1]; no NaN.
  - Simulation speed: simulated tank time per frame stays 0.01 (no gain from slowing the simulation).
- Climb set: seeds 1, 2, 3 at the default parameters. Held-out set: seeds 4, 5, 6, plus Ra = 10^5.5 and Ra = 10^7.5 (seed 4).
- Measurement: `python3 analysis/evaluate.py` (frozen; see below), 3 seeds per measurement. Noise floor: set by the baseline repeats.
- Documentation: standard local lab notebook and report, one entry per experiment, plus a leaderboard table. Check-ins about every 30 minutes.
- Parallel slots: 3 implementation subagents. Timing runs share one GPU, so they run one at a time (a lock file serializes them).
- Cost cap: none. Plateau rule: 5 analyses.

## Frozen paths
- `analysis/evaluate.py`
- `analysis/headless_chrome.py`
- `results/reference_fidelity.json` (written by 1.1)
- The benchmark interface in `src/main.js`: URL parameters `width`, `seed`, `instant`, `offscreen`, `rayleigh`, `prandtl`, `speed`; `window.__sim` with `W`, `H`, `simTime`, `frameStamps`, `readFields()`; the offscreen frames-in-flight cap of 2. Candidates may change everything else, but must keep these semantics.

## Measurement notes
- The evaluator renders offscreen in headless Chrome: presenting a WebGPU canvas in headless Chrome on this GPU fails with VK_ERROR_OUT_OF_DEVICE_MEMORY. Frames in flight are capped at 2, like a swapchain, and the browser animation loop is capped at 60 Hz. The real tab also copies each frame to the Intel display GPU, so the final incumbent is confirmed in the real tab.
- FPS comes from the simulation's own frame completion stamps.

## Budget ledger
| Item | Planned | Actual |
|---|---|---|
| Research and baseline (evaluator, 1.1) | 12:24–13:05 | |
| Experiments | 13:05–15:48 | |
| Reserve: held-out confirmation and write-up | 15:48–16:24 | |

## Candidate queue
| Rank | Candidate | Source | Hypothesis | Expected gain | Probability | Time | Status |
|---|---|---|---|---|---|---|---|
| 1 | One step per frame (dt = speed, CFL = speed·cells ≈ 20.5) | first principles L1 | Real speeds are 0.1–0.3 of free-fall, so 1 step per frame is accurate; cost falls 7× | 4.8 → about 30 FPS | 0.75 | 0.3 h | done as 1.3 (33.1 FPS, provisional incumbent) |
| 2 | Two steps per frame (CFL ≈ 10.2) | first principles L1 | Same, with more accuracy margin | 4.8 → about 15 FPS | 0.8 | 0.3 h | done as 1.2 (16.6 FPS, kept) |
| 3 | Dual resolution: velocity and pressure on W/4 (1024×512), temperature on 4096 | first principles L2; literature (Ostilla-Mónico 2015) | Velocity is over-resolved about 4×; 78% of step traffic is velocity and pressure | per step 21 → about 6 ms | 0.7 | 3–5 h | running as 1.4 (from 1.1; combine with 1.3 when done) |
| 4 | Column-solve and FFT kernel rewrite: coalesced columns, serial Thomas-style sweep, no twiddle array | first principles L4 | Kernels run about 3× above their bandwidth floor | 1.5–2.5× per solve | 0.8 | 2–5 h | running as 1.5 |
| 5 | Explicit fine-grid temperature diffusion (RKL super-time-stepping) fused with temperature advection | first principles L3 | Replaces the 4096 temperature FFT solve (4–6 ms) with about 0.6 ms | 1.5–2.5× on top of 1 + 3 | 0.7 | 2 h | running as 1.6 (less promising at 1 step: needs about 6 stages) |
| 6 | 1.3 + dual resolution (1.4) | analysis of 1.3 | Velocity and pressure fall to about 1/16 of their cost; expected 9–11 ms per frame | 33 → 60 FPS | 0.6 | 1 h | queued (needs 1.4) |
| 6b | 1.3 + kernel rewrite (1.5) | analysis of 1.3 | Single-grid hedge | 33 → 50–80 FPS | 0.5 | 0.5 h | queued (needs 1.5) |
| 6c | 1.3 with a second-order back-trace, plus the velocity-units fix for the speed slider | analysis of 1.3 | Part of the fine-band rise is O(dt) error | fine band +10–18%, FPS −3–6% | 0.4 | 0.5 h | queued |
| 7 | f16 storage for temperature and advection velocity | literature | Bandwidth-bound kernels | 1.1–1.3× | 0.5 | 3 h | queued |
