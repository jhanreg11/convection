# Experimentalist state

## Structure
- Phase 1: Hillclimb — 4096-wide grid at 60 FPS, same physical parameters (Ra 10^6.5, Pr 10^1.5, speed 0.01).
- IDs: 1.1 baseline + frozen evaluator; 1.2 two steps/frame; 1.3 one step/frame; 1.4 dual resolution; 1.5 solver kernel rewrite; 1.6 explicit temperature diffusion.

## Hillclimb
- Started 2026-12-21 12:24. Deadline 16:24. Reserve from 15:48.
- STOPPED by the user at 13:45. App code restored to the 1.1 baseline (b286d8f). Experiment code kept on branches hillclimb/1.2–1.6 (1.3 also in main history).
- Worktrees: ../convection-worktrees/<id>, branches hillclimb/<id>.
- Publishing off (user: keep everything local). Local commits and worktrees allowed.

## History
- 2026-12-21 1.1 — evaluator built; probe: baseline 4096 ≈ 4.8 FPS; temperature variance below 64-cell wavelengths is ≈ 0, so the fine-scale guardrail was redefined as the k in [16, 64) band.

- 2026-12-21 1.1 — baseline 4.80 ± 0.02 FPS; reference Nu 17.34, k 4.25, fine band 0.0393.
- 2026-12-21 1.2 — 2 steps/frame: 16.61 FPS, all guardrails pass. Kept.
- 2026-12-21 1.3 — 1 step/frame: 33.10 FPS, fine band +25.8% (fails two-sided 25% by 0.8 points). Provisional incumbent.

## Todo
- None. Hillclimb stopped by the user. Last measured: 1.5 kernel rewrite 8.79 FPS at 7 steps (1.83×), 1.6 explicit temperature diffusion 5.63 FPS (1.17×), 1.4 dual resolution not measured.
4. Held-out check (seeds 4–6, Ra 10^5.5 and 10^7.5) and real-tab confirmation; notebook, report.

## Environment
- NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB, 35 W cap (memory-bandwidth bound); Intel Iris Xe drives the display.
- 20 CPU threads, 62 GB RAM. Chrome 157, WebGPU on Vulkan. Headless Chrome cannot present a WebGPU canvas on this GPU: evaluator renders offscreen.
