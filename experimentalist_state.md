# Experimentalist state

## Structure
- Phase 1: Hillclimb — 4096-wide grid at 60 FPS, same physical parameters (Ra 10^6.5, Pr 10^1.5, speed 0.01).
- IDs: 1.1 baseline + frozen evaluator; 1.2 two steps/frame; 1.3 one step/frame; 1.4 dual resolution; 1.5 solver kernel rewrite; 1.6 explicit temperature diffusion.

## Hillclimb
- Started 2026-12-21 12:24. Deadline 16:24. Reserve from 15:48.
- Incumbent: 1.1 (commit b286d8f), being measured.
- Worktrees: ../convection-worktrees/<id>, branches hillclimb/<id>.
- Publishing off (user: keep everything local). Local commits and worktrees allowed.

## History
- 2026-12-21 1.1 — evaluator built; probe: baseline 4096 ≈ 4.8 FPS; temperature variance below 64-cell wavelengths is ≈ 0, so the fine-scale guardrail was redefined as the k in [16, 64) band.

## Todo
1. Finish 1.1 baseline (3 seeds) and reference fidelity.
2. Measure 1.2, 1.3 (queued on GPU lock).
3. Collect 1.4, 1.5, 1.6 from subagents; analyze each; combine winners.
4. Held-out check (seeds 4–6, Ra 10^5.5 and 10^7.5) and real-tab confirmation; notebook, report.

## Environment
- NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB, 35 W cap (memory-bandwidth bound); Intel Iris Xe drives the display.
- 20 CPU threads, 62 GB RAM. Chrome 157, WebGPU on Vulkan. Headless Chrome cannot present a WebGPU canvas on this GPU: evaluator renders offscreen.
