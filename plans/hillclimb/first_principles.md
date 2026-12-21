# First-principles study: 4096×2048 at 60 FPS

Written 2026-12-21 as the Phase 1 bottleneck study for the hillclimb. Line numbers refer to the working tree at the time of writing: `src/main.js` already has the benchmark hooks (URL parameters, `window.__sim`), and `src/sim.wgsl` already runs PCR with 8 rows per thread. Nothing here is measured at 4096 unless it says so. Numbers marked "est." are estimates.

## Summary

- **The cost is 7 steps × ~21 ms.** Both factors are far above what the physics needs.
- **Step count.** The step size is set for free-fall velocity (CFL 3 at |u| = 1). At Pr = 31.6 the real velocities are about 0.1–0.3 of free-fall, and semi-Lagrangian advection is unconditionally stable. One step per frame (dt = 0.01) moves fluid about 2–10 fine cells and keeps strain·dt ≲ 0.03. That alone is **up to 7×**.
- **Velocity resolution.** The Kolmogorov scale is about 0.07 tank heights, roughly 150 cells of the 4096 grid. The Batchelor scale is about 27 cells, and the thermal boundary layer is about 80 cells thick. Velocity and pressure are therefore about 4× over-resolved in each direction on the 4096 grid, while the guardrail requires temperature to stay at 4096. Velocity and pressure are about 78% of per-step traffic, so a dual-resolution scheme gives **about 4× per step**.
- **Kernel efficiency.** The kernels run at about 3× their own bandwidth floor: strided column access, O(n log n) PCR with 22 barriers, and 48 KB of workgroup memory per FFT workgroup, which allows only 2 workgroups per SM.
- **Two of the three factors reach the target.** Steps × dual resolution gives about 28× (about 5 ms per frame). Steps × kernel work gives about 14× (about 11 ms, borderline). Dual resolution × kernel work at 7 steps gives about 8× (about 19 ms, not enough), unless temperature diffusion also goes explicit (see L3).

## 1. Model of the system

### 1.1 Cost per frame

`frame cost = steps/frame × cost/step + render + present`.

- **steps/frame** = `round(speed·(H−1)/CFL)` (main.js:200). With `CFL = 3` (main.js:189) and H = 2048 this is round(6.82) = 7. Each step advances 3/2047 = 1.466e-3 tank time, so the reference actually advances **0.01026** per frame, not 0.01. The evaluator floor is `SIM_TIME_PER_FRAME_MINIMUM = 0.0095`.
- **cost/step** = advect + diffusion solve (temperature and velocity, `kinds = 2`) + pressure solve. Each solve is fftRows → solveColumns → ifftRows (main.js:270–287). Every kernel is a full-grid pass, so cost/step scales with N = W·H. The FFT adds a log W factor and PCR a log H factor.
- **render**: one fullscreen triangle reading `temp` (render.wgsl:16–21) into a 4096×2048 canvas, which the compositor then scales to the 3600-px display.

### 1.2 Bandwidth floor of one step at 4096×2048 (current algorithm)

One f32 field is N·4 = 33.5 MB. The table assumes ideal caching of stencil neighbours.

| Kernel (per step) | Reads | Writes | MB |
|---|---|---|---|
| advect (sim.wgsl:64–83) | velX, velY, temp | rhsX, rhsY, rhsT | 201 |
| fftRows, T + V (162–203) | rhsT, rhsX, rhsY | spec: T half (W/2+1), V full | 201 |
| solveColumns, T + V (212–298) | spec | spec | 201 |
| ifftRows, T + V (301–346) | spec | temp, velX, velY | 201 |
| fftRows, pressure (divergence on load, :173) | velX, velY | spec half | 100 |
| solveColumns, pressure | spec half | spec **full** (k and W−k, :293–296) | 100 |
| ifftRows, pressure (read-modify-write vel, :337–338) | spec full, velX, velY | velX, velY | 201 |
| **Total** | | | **≈1.21 GB** |

At about 170 GB/s achievable (192 GB/s peak), the floor is **7.1 ms per step and 50 ms per frame at 7 steps (≈20 FPS)**. The estimated real cost is 21 ms per step, about **3× off its own floor**. That matches 2048: 300 MB per step gives a 1.8 ms floor against about 5 ms measured. **The current algorithm cannot reach 60 FPS at 7 steps even with perfect kernels.**

Share of per-step traffic by field: temperature about 22% (advect 2 of 6 fields, plus the T half-spectrum solve); velocity diffusion plus pressure about **78%**.

### 1.3 Physical scales at Ra = 10^6.5, Pr = 10^1.5 (tank units: height 1, free-fall time 1)

- ν = √(Pr/Ra) = 3.16e-3 and κ = 1/√(Ra·Pr) = **1.0e-4**.
- **Nu** ≈ 10–13. Grossmann–Lohse-type fits give 0.124·Ra^0.309 = 12.6 and 0.138·Ra^0.285 = 9.8; 2D at Pr > 1 is similar. The evaluator measures Nu from the one-cell wall difference (evaluate.py:104–108).
- **Thermal boundary layer** δ_T = 1/(2Nu) ≈ 0.04–0.05, which is **80–100 cells at 4096**, 20–25 cells at 1024×512, and 10–13 at 512×256.
- **Dissipation** ε = (Nu−1)·κ ≈ 1.1e-3 (exact RB relation in these units).
- **Kolmogorov scale** η = (ν³/ε)^¼ ≈ **0.072**, which is **≈150 cells at 4096** and ≈37 cells at 1024×512. The viscous boundary layer is thicker than δ_T (Pr > 1). **Velocity is smooth on a 1024×512 grid, and probably on 512×256 as well.**
- **Batchelor scale** η_B = η/√Pr ≈ **0.013**, which is **≈27 cells at 4096**.
- **Velocity** u_rms ≈ √(ε·ℓ²/ν) ≈ 0.15–0.3 for ℓ = 0.25–0.5. This gives Re ≈ 50–100, a viscous flow.
- **Time scales**:
  - mean strain √(ε/ν) ≈ 0.6, local maxima perhaps 3–5;
  - roll turnover ℓ/U ≈ 1–3;
  - viscous relaxation over a plume width, ℓ²/ν ≈ 0.5–3;
  - thermal boundary-layer diffusion δ_T²/κ ≈ 16.

  Per frame (dt = 0.01): strain·dt ≲ 0.03, fluid moves 2–10 fine cells, and trajectory-curvature error is ½dt²·U²/R ≈ 0.04 fine cells. **One step per frame is accurate in time.** Velocity could even be updated less often than temperature.
- **Diffusion numbers**:
  - κ·dt/h² is 0.61 per current step and **4.19 per frame**.
  - ν·dt/h² is 19.4 per current step, so velocity diffusion must stay implicit, or be done on a coarse grid where it is 8.3 per frame at 1024×512 and still needs to be implicit.
  - **κ is not "tiny" in grid units at 4096**: explicit FTCS needs r ≤ 0.25, so plain explicit diffusion needs 3 substeps per current step or 17 per frame. Super-time-stepping (RKC/RKL) needs about **6 stages per frame** (8r ≤ s² + s) or 2 per current step.
- **Numerical diffusion in the reference.** Bilinear semi-Lagrangian advection adds about α(1−α)h²/(2dt) per direction. In the reference (α ≈ 0.3–0.9 cells per step) that is about 1.7e-5 in the bulk, roughly 15% of κ, and it falls toward 0 near the plates, where velocity vanishes. At 1 step per frame it falls to about h²/(12dt) ≈ 2e-6. So fewer steps make the scheme **less** diffusive than the reference. The bulk effective κ changes by about 15%, and since Nu depends weakly on effective Ra (about Ra^0.3), that is **a Nu shift of a few percent, inside the 10% tolerance**. It still has to be measured.
- **Damping of 16-cell-wavelength x-modes per frame**:

  | Scheme | Damping per frame |
  |---|---|
  | Reference (7 implicit steps) | 0.535 |
  | Exact | 0.528 |
  | 1 implicit step | **0.61** |
  | 4-cell modes, reference | 0.004 |
  | 4-cell modes, 1 step | 0.11 |

  Bigger steps damp fine scales **less**, so the fine-scale guardrail moves the safe way.

### 1.4 What the fine-scale guardrail actually measures (important)

The fine-scale fraction is the power at k > W/16 (wavelength under 16 cells) over the total, on 32 bulk rows (evaluate.py:90, 111–116). Physically, temperature has essentially **no** content there. The Batchelor cutoff is about 27 cells, and a plume edge of width about η_B gives |F|² ~ e^(−πkw) ≈ e^(−30) at a 16-cell wavelength. The reference's fraction is therefore probably **tiny (est. 1e-5…1e-9) and set by numerics**, such as the variable-α interpolation modulation, the clamp, and f32 round-off.

- **Increase it** (safe for the guardrail): fewer steps, sharper interpolation, f16 or quantisation noise, weaker grid-scale damping (RKC), bilinear velocity kinks every 4 fine cells.
- **Decrease it**: more diffusion, more interpolations, exact spectral diffusion, filtering, and anything that upsamples a coarse temperature field.

The guardrail still does its job: it rules out a coarse temperature field. It is just not a physics constraint at these parameters. **Measure the reference spectrum's shape early** (§5).

### 1.5 Distance from the limit

| Scenario | ms/frame | FPS |
|---|---|---|
| Baseline (est.) | ~150 (7 × 21) | ~7 |
| Current algorithm, perfect kernels, 7 steps | 50 | 20 |
| Current algorithm, 1 step, current kernels | 21–28 (est.) | 35–45 |
| Physics floor: T advect + diffuse on 4096 fused (67 MB), render (67 MB), velocity on 1024×512 (~60 MB), all at 1 step/frame | ≈1.2 (≈200 MB) | — |
| Target with margin for vsync jitter and present | ≤ 12–13 GPU | 60 |

**The baseline is about 100× from the physics floor; the target needs about 12×.**

## 2. One frame, traced (what controls cost)

1. **main.js:197–236**: uniforms.
   - **main.js:200** `steps`: the step count, the single biggest cost multiplier.
   - **main.js:223** `buoyancy = CFL²/cells`: velocity is stored in **cells per step**, so any dt change must go through CFL consistently.
   - **main.js:227–231** operator coefficients `CFL·cells·κ` and `CFL·cells·ν`: these set the implicit diffusion strength per step.
2. **main.js:238–255**: timestamps. Every 30th frame is split into one pass per phase; there is a readback only when idle. This is minor overhead.
3. **main.js:270–287**: the step loop. Each step is advect (W/16 × H/16 workgroups), then two solves × 3 dispatches.
   - The diffusion solve runs `kinds = 2` (main.js:281–285): T and V share the dispatches, with H rows × 2, then W columns for V and W/2+1 for T.
   - The pressure solve follows.
   - In total: 7 dispatches per step and **49 per frame**.
4. **sim.wgsl:64–83 `advect`**: bilinear semi-Lagrangian for u, v and T. The backtrace is first order and uses velocity at the arrival point. Buoyancy uses the old T. It writes 3 RHS fields. It is cheap per byte but moves 6 fields.
5. **sim.wgsl:161–203 `fftRows`**: one 256-thread workgroup per row, radix-2 with log₂W = 12 barrier stages, and twiddles recomputed with cos/sin in every workgroup (:180–183).
   - **Workgroup memory = 12·LINE bytes = 48 KB at 4096, exactly the adapter limit** (`fftLine` 32 KB + `twiddle` 16 KB, :157–158).
   - That allows 2 workgroups per SM, at most 512 of 1536 threads resident, so latency hiding is poor.
   - The pressure divergence is fused into the load (:173).
6. **sim.wgsl:211–298 `solveColumns`**: one workgroup per x-frequency, PCR along y.
   - Shared memory is `pa/pb/pc` (3 × 8 KB) + `pd` (16 KB) = **40 KB at H = 2048**, so 2 workgroups per SM.
   - log₂2048 = 11 levels × 2 barriers × **8 rows per thread** (:247, :268; it was 4, which silently skipped rows ≥ 1024 at 4096).
   - The work is O(n log n) and compute/barrier-heavy.
   - Column access `spec[j·W + k]` (:228, :280, :293, :295) has a stride of W·8 = 32 KB. Each 32 B sector carries 8 useful bytes unless neighbouring-k workgroups hit in L2 (2 MB). That is measured: transposing saved 0.55 ms at 2048.
   - Pressure writes both k and W−k (:293–296), so it writes the full spectrum.
7. **sim.wgsl:300–346 `ifftRows`**: same structure as fftRows. Pressure does a read-modify-write of velX/velY (:337–338).
8. **render.wgsl:16–21 + main.js:289–296**: reads 33.5 MB and writes a 4096×2048 swapchain texture (33.5 MB). The compositor then scales it to 3600 px. Est. 0.5–1 ms total.

**4096-specific constraints**

- `maxW` cap (main.js:31): lifted only with `?width`.
- FFT workgroup memory: 48 KB = limit. Any extra workgroup array in fftRows fails to compile at 4096. Dropping `twiddle` frees 16 KB and gives 3 workgroups per SM.
- PCR workgroup memory: 40 KB, with 8 rows per thread at 256 threads. 512 threads would need `maxComputeInvocationsPerWorkgroup` raised.
- `spec` = N·16 = 134,217,728 B, **exactly** the default `maxStorageBufferBindingSize` (128 MiB). main.js:23–30 now requests up to 256 MiB. Any extra spectrum (for example, a separate T spectrum) needs that raised limit.
- Dispatch counts (4096 columns, 2048 rows) are far below 65535. VRAM use is about 335 MB, fine on a 4 GB card.
- f32 FFT of length 4096: round-off of about 1e-6 relative, fine.
- `LINE` is a pipeline override (main.js:92), so a coarse grid needs its own pipelines with a different `LINE`. That is supported directly.
- Velocity is in cells per step, so a coarse velocity grid must convert units when it drives fine T advection: ×(W/Wc) in x and ×(H−1)/(Hc−1) in y, the latter 2047/511 = 4.006, not 4.
- The evaluator reads velocity from `window.__sim.readFields()`, with `velocityWidth/Height` reported (main.js:317–341). A coarse velocity grid is already supported by the metric (evaluate.py:118–127).

**Evaluator facts that matter**

- FPS is measured over sim time [2, 8), which is 600 frames at 0.01 per frame.
- Fidelity is sampled every 0.5 over [10, 20].
- p90 frame time is a companion metric, so periodic spike frames (for example, a velocity solve every 4th frame) hurt it.

## 3. Bottlenecks and their share of the gap

The gap is about 150 → 12 ms, about 12.5× (ln 12.5 = 2.53). Shares below are log-shares, so they overlap and can sum past 100%.

| # | Bottleneck | Where | Factor | Share of gap |
|---|---|---|---|---|
| B1 | **7 steps per frame**, a free-fall CFL bound about 3–10× tighter than the real velocity needs | main.js:189, 200 | 7× | ~77% |
| B2 | **Velocity and pressure solved on the 4096 grid**, where η ≈ 150 cells; 78% of per-step traffic, plus most PCR compute (3073 of 5122 column systems per step are velocity or pressure) | main.js:270–287 | ~4× | ~55% |
| B3 | **Kernel inefficiency, about 3× off roofline**: strided columns, PCR O(n log n) with 22 barriers, 48 KB / 40 KB workgroups (occupancy 1/3), radix-2 with 12 barriers, cos/sin twiddles per workgroup | sim.wgsl:161–298 | ~2–3× achievable | ~30–45% |
| B4 | Implicit FFT solve for temperature on the fine grid (~200 MB per solve); needed only because κ·dt/h² > 0.25 | main.js:52–55 | ~1.5× once B1 and B2 are fixed | ~15% then |
| B5 | Redundant passes: rhs fields round-trip through DRAM between advect and fftRows; pressure writes the mirrored full spectrum | sim.wgsl:80–82, 293–296 | 1.2–1.4× | ~10% |
| B6 | Render and present at 4096×2048 plus compositor scaling; vsync quantisation (a 17 ms frame drops toward 30–40 FPS) | render.wgsl, rAF | 0.5–1.5 ms fixed | small, but sets the margin |
| B7 | 35 W power cap: SM clock about 1250 MHz under load; less work may raise clocks | hardware | unknown | — |

## 4. Levers, ranked

Gain is the frame-time factor at 4096. P is the probability that it works and keeps the guardrails.

| Rank | Lever | Expected gain | P | Hours | Guardrail risk |
|---|---|---|---|---|---|
| **L1** | **Fewer steps per frame: 1 or 2, with dt = speed/steps** (set `CFL = speed·cells/steps` so buoyancy, operators and velocity units stay consistent). Optionally add an RK2 midpoint backtrace, which is cheap. | **7× (1 step) / 3.5× (2 steps)**; alone about 22–28 ms → 35–45 FPS | 0.75 | 0.5 | Nu: low–medium (numerical κ drops about 15% in the bulk, so Nu moves a few %). k: medium (chaotic transient over [10, 20]). Fine-scale: rises. Speed: 0.01 exactly (≥ 0.0095). |
| **L2** | **Dual resolution**: u, v and p on 1024×512 (fallback 2048×1024) with the existing kernels (`LINE = Wc` pipelines); T on 4096. Restrict T to coarse by box or tent average for buoyancy. Advect T on the fine grid with coarse velocity interpolated: bilinear is OK, and is exact for the near-wall linear shear; Catmull-Rom or B-spline avoids derivative kinks every 4 cells. Keep the T implicit solve on the fine grid at first, using the T half of the existing kernels. | Per step 21 → about 6 ms (fine T FFT solve) or about 2 ms (with L3). With L1: **about 8 ms per frame**, about 4 ms with L3 | 0.7 | 3–5 | Nu and k: low to medium (velocity resolved by more than 30 coarse cells per η; this is the established multiple-resolution approach for Pr > 1, Ostilla-Mónico et al. 2015). Fine-scale: neutral to up. Divergence: measured on the coarse grid, exact projection kept. |
| **L3** | **Explicit fine-grid T diffusion by super-time-stepping** (RKL1/RKC: about 6 stages per frame at r = 4.19, or 2 per step at r = 0.61), fused with T advection in one tiled kernel (for example 64×32 tile with a 6-cell halo, ~1.6× L2 read amplification, 27–40 KB shared). Replaces the fine T FFT solve (est. 4–6 ms → 0.5–0.8 ms). | 1.5–2.5× on top of L1+L2. Also makes **dual resolution at the reference's 7 steps** feasible: 7 × (~0.7 + ~0.7) ≈ 10 ms, the zero-time-step-risk route. | 0.7 | 2 | T in [0, 1]: RKC is not monotone, so clamp. Weaker grid-scale damping raises fine-scale variance. Boundary-layer diffusion is accurate (80-cell scale). |
| **L4** | **Solver kernel work** (needed if the 4096 grid keeps any FFT solve, and for the single-grid route): coalesced columns (transposed write in fftRows or several k per workgroup); replace PCR by a constant-coefficient Thomas/recursive-filter sweep, one thread per k with coalesced rows and O(n) work without barriers (c′ depends only on (k, j) and converges geometrically); drop the `twiddle` array (48 → 32 KB, 3 workgroups per SM); radix-4/8 Stockham (12 → 4–6 barriers); pack two real rows into one complex FFT for T and p; skip the mirrored pressure write. | 1.5–2.5× per solve | 0.8 | 2–5 | None (same algebra to round-off) |
| **L5** | **Fusion**: run the semi-Lagrangian advection inside `fftRows` (the row workgroup gathers T at backtraced points), which saves the rhs write and read (67 MB per step at 4096 for T); fuse T restriction into the T write; at coarse scale, fuse the pressure-gradient subtraction into the next advect. | 1.1–1.3× | 0.7 | 1–2 | None |
| **L6** | **16-bit storage**: T as `pack2x16unorm` (1.5e-5 resolution), not f16 (2.4e-4 near 1). This applies to T and rhsT; keep spectra f32. | 1.1–1.3× once T passes dominate | 0.6 | 1 | Quantisation noise inflates fine-scale variance (passes, but is cosmetic). Possible slight Nu bias from the wall difference; check. |
| L7 | **Velocity update less often than T** (multi-rate: velocity every 2–4 frames). It is physically fine (velocity time scale ≥ 0.5). | On the single grid, average cost about 2× lower | 0.4 | 1–2 | **p90 spikes** unless the solve is spread over frames; dual resolution makes this unnecessary |
| L8 | **Better advection** (MacCormack/BFECC, cubic T interpolation) | Speed: none or negative (+1 T pass ≈ 0.4 ms) | — | 1–2 | Only if fine-scale or Nu fails after L1. At 1 step per frame, bilinear numerical κ ≈ 2e-6 ≪ κ, so it is not needed for accuracy. |
| L9 | **Skip or approximate pressure** (a projection every N steps, or reuse the last pressure) | Small after L1+L2 (coarse pressure ≈ 0.3 ms) | 0.3 | 1 | Divergence guardrail (1e-3); not worth it |
| L10 | **Render/present**: canvas at display size, or a 16-bit swapchain | 0.2–0.5 ms | 0.5 | 0.5 | None; check that the evaluator does not read the canvas |

**Recommended order**

1. **L1** on the current solver: one line, measure Nu, k and fine-scale against the reference. It also answers whether 1 or 2 steps is safe.
2. **L2** with the fine T FFT solve: biggest structural win, reuses the kernels.
3. **L3** for headroom and a good p90.
4. **L4/L5/L6** only if the margin is thin.

Parallel slots:
- (a) L1 sweep, steps = 1, 2, 3;
- (b) L2 dual resolution;
- (c) L4 column-solver rewrite, a hedge for the single-grid route (L1 + L4 ≈ 11–14 ms est., P(60 FPS and p90) ≈ 0.4).

Single-grid route vs dual resolution: the single grid keeps the fidelity closest to the reference but has thin margin. Dual resolution has large margin and slightly more physics risk, which is small at Pr = 31.6.

## 5. Unknowns and the quickest experiment for each

| Unknown | Why it matters | Quickest experiment |
|---|---|---|
| Real per-kernel cost at 4096 (8-row PCR, 48 KB FFT occupancy) | Calibrates every estimate here (the 21 ms per step is an extrapolation) | Open `?width=4096&seed=1&instant` and read the per-phase "GPU ms/frame" line. ~5 min. |
| Actual velocity (max \|u\| in cells per step, so the real CFL) | Confirms U ≈ 0.1–0.3 and that 1 step per frame moves at most about 10 cells | `__sim.readFields()` at t ≈ 10; max speed ÷ 3 = free-fall units. ~5 min. |
| Reference Nu and the noise floor across seeds | Is 10% easy or tight? Is the [10, 20] window still transient? | Baseline repeats (seeds 1–3) from the reference run; per-seed spread. |
| Shape of the reference fine-scale spectrum (physical tail or numerical floor) and its size | Determines which changes can break the 80% guardrail | Dump `rowPower` for the 32 rows at t = 15; plot log power against k. A flat floor at high k means numerics. Run at 2048 first for speed. ~15 min. |
| Sensitivity of Nu and k to steps (1, 2, 7) | Decides L1 | Evaluator at `--width 2048` with a 2048 reference written to a scratch path, CFL 3 vs 1 and 2 steps per frame. ~30 min of GPU. |
| Sensitivity of Nu and k to velocity resolution | Decides the coarse grid (1024 vs 2048) for L2 | A conservative proxy using existing code: full solver at width 1024 and 2048 vs 4096 (temperature is coarse too, so this bounds the error). ~30 min. |
| Headless-Chrome frame pacing (rAF capped at 60? vsync jitter?) and present cost of a 4096×2048 canvas | Sets the real budget (16.7 ms vs ~13 ms) and whether FPS can exceed 60 | Run `?width=4096` paused, or with steps forced to 0: FPS and p90 with only render and present. ~10 min. |
| GPU clock under lighter load (35 W cap) | Kernels may speed up more than linearly once traffic drops | `nvidia-smi dmon` during the L1 run. |
| Whether a coarse→fine bilinear velocity imprints a 4-cell pattern on T | Cosmetic, and inflates fine-scale variance artificially | After L2, look at the T spectrum at k = W/4 for a spike; switch to cubic if present. |
