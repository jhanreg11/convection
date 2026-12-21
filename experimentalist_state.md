# Experimentalist state

## Structure
- Phase 1: Hillclimb — 4096-wide grid at 60 FPS, same physical parameters (Ra 10^6.5, Pr 10^1.5, speed 0.01).
- IDs: 1.1 baseline + frozen evaluator; 1.2 two steps/frame; 1.3 one step/frame; 1.4 dual resolution; 1.5 solver kernel rewrite; 1.6 explicit temperature diffusion.

## Hillclimb
- Started 2026-12-21 12:24. Deadline 16:24. Reserve from 15:48.
- Incumbent: 1.3 (1 step per frame), 33.1 FPS, PROVISIONAL: fine band +25.8% vs ±25% (one-sided intake rule passes). User to rule. Fallback 1.2 (16.6 FPS, all pass).
- Worktrees: ../convection-worktrees/<id>, branches hillclimb/<id>.
- Publishing off (user: keep everything local). Local commits and worktrees allowed.

## History
- 2026-12-21 1.1 — evaluator built; probe: baseline 4096 ≈ 4.8 FPS; temperature variance below 64-cell wavelengths is ≈ 0, so the fine-scale guardrail was redefined as the k in [16, 64) band.

- 2026-12-21 1.1 — baseline 4.80 ± 0.02 FPS; reference Nu 17.34, k 4.25, fine band 0.0393.
- 2026-12-21 1.2 — 2 steps/frame: 16.61 FPS, all guardrails pass. Kept.
- 2026-12-21 1.3 — 1 step/frame: 33.10 FPS, fine band +25.8% (fails two-sided 25% by 0.8 points). Provisional incumbent.

## Todo
1. Ask user: one-sided or two-sided fine-band rule (decides 1.3 vs 1.2 as base).
2. Collect 1.4, 1.5, 1.6 from subagents; analyze each; combine with 1.3 (queue rows 6, 6b).
3. Before shipping: fix speed-slider velocity units (store velocity in free-fall units or ceil steps).
4. Held-out check (seeds 4–6, Ra 10^5.5 and 10^7.5) and real-tab confirmation; notebook, report.

## Environment
- NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB, 35 W cap (memory-bandwidth bound); Intel Iris Xe drives the display.
- 20 CPU threads, 62 GB RAM. Chrome 157, WebGPU on Vulkan. Headless Chrome cannot present a WebGPU canvas on this GPU: evaluator renders offscreen.
