# 2D convection in WebGPU — lab notebook

*convection (local repository) · updated 2026-12-21 · [Report](report.md)*

<a id="objective"></a>

## Objective

Find a method that runs the WebGPU Rayleigh–Bénard convection simulation on a 4096-wide grid at 60 frames per second, with the same physical parameters as the default (Rayleigh number 10^6.5, Prandtl number 10^1.5, 0.01 free-fall times per frame), on this laptop's RTX 3050 Ti. The current solver reaches about 50 FPS at 2048×1024, so the goal needs about a 12× gain per cell.

<a id="key-findings"></a>

## Key Findings

Not yet answered. The baseline runs at 4.80 FPS at 4096×2048. One physics step per frame gives 33.1 FPS (provisional incumbent, 1.3).

1. **At these parameters, temperature has no variance at wavelengths shorter than about 64 cells of the 4096 grid.** Evidence: [1.1](lab-notebook/phase-01.md#e1.1).
2. **Frame time is about 30 ms per physics step at 4096×2048, and one step per frame is enough: 33.1 FPS, Nusselt number +3.5%.** The plumes get slightly sharper (fine band +25.8%). Evidence: [1.2](lab-notebook/phase-01.md#e1.2) · [1.3](lab-notebook/phase-01.md#e1.3).

<a id="contents"></a>

## Contents

| Phase | Title | Experiments | Status |
|---|---|---|---|
| [Phase 1](lab-notebook/phase-01.md) | Hillclimb: a 4096-wide grid at 60 FPS | [1.1](lab-notebook/phase-01.md#e1.1) · [1.2](lab-notebook/phase-01.md#e1.2) · [1.3](lab-notebook/phase-01.md#e1.3) | In progress |
