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
    - Fine-scale temperature variance fraction (share of temperature variance at x-wavelengths shorter than 16 cells of the 4096 grid): at least 80% of reference. This guardrail makes sure that the temperature field really has 4096-grid detail, and is not an upsampled coarse field.
  - Correctness: mean |divergence| after projection at most 1e-3 of the maximum speed (on the grid where velocity lives); temperature in [0, 1]; no NaN.
  - Simulation speed: simulated tank time per frame stays 0.01 (no gain from slowing the simulation).
- Climb set: seeds 1, 2, 3 at the default parameters. Held-out set: seeds 4, 5, 6, plus Ra = 10^5.5 and Ra = 10^7.5 (seed 4).
- Measurement: `python3 analysis/evaluate.py` (frozen; see below), 3 seeds per measurement. Noise floor: set by the baseline repeats.
- Documentation: standard local lab notebook and report, one entry per experiment, plus a leaderboard table. Check-ins about every 30 minutes.
- Parallel slots: 3 implementation subagents. Timing runs share one GPU, so they run one at a time (a lock file serializes them).
- Cost cap: none. Plateau rule: 5 analyses.
