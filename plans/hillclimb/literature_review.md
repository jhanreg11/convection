# Literature review (time-boxed, about 20 min): scalar transport and real-time cost at 4096x2048

Caveat: sources were read through search excerpts only. Full texts were not opened. No numbers below are invented. Where a source gave no figure, that is stated. Check the original before relying on any detail.

## 1. Dual-resolution / multiple-resolution scalar transport (most useful)

### 1a. Ostilla-Monico et al., "A multiple-resolution strategy for DNS of scalar turbulence" (JCP 301, 2015)
- Link: https://arxiv.org/abs/1502.01874 (PDF https://arxiv.org/pdf/1502.01874)
- Change: momentum solved on a base mesh. Temperature is advected and diffused on a refined mesh. Applied mainly to Rayleigh-Benard.
- Physical reasoning: at Pr > 1 the scalar develops sharper gradients than the velocity (Batchelor scale smaller than Kolmogorov scale).
- Reported (search excerpt): a temperature refinement factor of 2 gave Nusselt numbers that converged to the reference value in one tested case. The base mesh must still resolve momentum or the method fails. A multiple-resolution approach in time is also used because finer space affects stability. The excerpt did not give a speedup figure; read the paper for it.
- Match: very good. It is RB convection with a fine scalar grid and a coarse velocity grid. Our Pr = 10^1.5 is in the regime it targets. The paper is finite-volume with a different solver. Our guardrail (fine-scale T variance at least 80% of reference) fits its goal directly.
- Estimate: 6-10 h. Needs a velocity grid (for example 2048x1024) with its own solves, bilinear or cubic upsampling of velocity to the T grid in the advect kernel, and a T-only implicit solve at 4096. Most of the cost saving comes from the velocity solves (3 solves plus projection) running 4x cheaper.

### 1b. Chong, Ding, Xia, "Multiple-resolution scheme in finite-volume code for active or passive scalar turbulence" (2018)
- Link: https://arxiv.org/abs/1805.03426 (PDF https://arxiv.org/pdf/1805.03426)
- Change: extends 1a to an active scalar (Boussinesq RB, buoyancy feeds back on velocity) in a finite-volume code (CUPS).
- Reported: excerpt gave no numbers. The abstract is what to read first for the cost savings and Nusselt accuracy.
- Match: good, because the scalar is active (ours is too). It is the closest reference for how to couple fine T back to coarse velocity (restrict the buoyancy term to the coarse grid).
- Estimate: 1 h to read, then use together with 1a.

### 1c. Dual-grid GPU / hybrid solvers for high-Schmidt scalars (Gotoh, Yeung, Clay, Buaria)
- Links: Clay, Buaria, Gotoh, Yeung, Comput. Phys. Commun. 2017, DOI 10.1016/j.cpc.2017.06.009 (algorithm). APS abstract on a GPU version with velocity on a coarse grid and scalar on a fine grid: https://archive.aps.org/dfd/2025/c12/12. Hybrid spectral velocity plus compact-FD scalar: https://www.jspf.or.jp/PFR/PDF/pfr2014_09-3401019.pdf
- Change: velocity pseudo-spectral on a coarse grid, scalar on a finer grid, coarse velocity passed to the fine grid.
- Reported: the hybrid code matches full spectral computation well. A production case at Sc = 512 uses an 8192^3 scalar grid. No speedup number was available from the excerpts.
- Match: moderate. It is isotropic turbulence, not wall-bounded RB, and the numerics are high-order. Useful for the justification that the scalar needs the finer grid and the velocity does not.
- Estimate: reading only.

Notes for our case: Pr = 31.6 means the Batchelor scale is about 1/sqrt(Pr) = 0.18 of the Kolmogorov scale. The scalar grid could be about 5.6x finer in each direction in theory. The temperature boundary layer also matters. A factor of 2 per direction (velocity at 2048x1024) is the conservative first try, and it matches what 1a validated.

## 2. Large-step / reduced-step advection

### 2a. Selle, Fedkiw, Kim, Liu, Rossignac, "An Unconditionally Stable MacCormack Method" (J. Sci. Comput. 35, 2008)
- Links: https://yingjie.math.gatech.edu/publications/SFKLR.pdf, https://research.adobe.com/publication/an-unconditionally-stable-maccormack-method
- Change: second-order semi-Lagrangian made from forward and backward semi-Lagrangian steps plus a min-max limiter. This is BFECC-like.
- Reported: second-order accuracy for about 3x the work of a first-order step (from the abstract).
- Match: indirect. Cost is 3x the advect kernel on T, but the advect kernel is a small share of a step next to the implicit solves. It reduces numerical diffusion in T, which helps the fine-scale variance guardrail. It does not allow fewer steps by itself. Note that limiter clamping preserves the [0,1] bound.
- Estimate: 2-3 h. Only worth it if a larger step (CFL above 3) is tried with it, to cut steps per frame. Stability at large CFL is the "unconditionally stable" claim, but the accuracy at CFL 6 or more is not quantified in the excerpts.

### 2b. Flow-map / characteristic mapping methods
- Links: https://arxiv.org/abs/2312.14635 (Deng et al., "Fluid Simulation on Neural Flow Maps", TOG 2023). https://arxiv.org/pdf/2511.05103v3 and https://arxiv.org/pdf/2610.12395 surfaced as characteristic-mapping papers but their content was not verified here.
- Change: long-time flow maps so the advected field is not re-interpolated every step, which cuts numerical diffusion.
- Reported: low dissipation and vortical structures kept; the excerpts gave no FPS or cost numbers.
- Match: poor for us. They target inviscid or smoke-like flow on a different goal (accuracy, not cost). Buoyancy-driven RB at Pr = 31 is diffusion dominated at small scales.
- Estimate: more than 12 h. Not recommended in this time box.

Steps per frame: I did not find a source reporting steps per frame for real-time solvers that I could verify, so no number is given. Our own count (7 steps at CFL 3) is the number to cut. Going to CFL 6 gives 4 steps, which is a 1.75x gain if the accuracy guardrails hold. This is our estimate, not a sourced figure.

## 3. GPU techniques that apply to WebGPU

### 3a. shader-f16 and low-precision storage
- Links: https://developer.chrome.com/blog/new-in-webgpu-120, https://developer.chrome.com/blog/io24-webassembly-webgpu-2, https://intel.com/content/www/us/en/developer/articles/community/revving-up-webgpu-applications-with-power-of-f16.html
- Change: f16 type in WGSL (`enable f16;`, request the `shader-f16` feature). Storage in f16 halves bytes moved.
- Reported: Chrome's post says half the memory "can often mean shaders run twice as fast" for memory-bound work. Chrome also notes you can store in a low-precision format and expand to f32 in the shader. The Intel article cites up to 25% for ALU-bound and 50% for memory-bound tasks, attributing that to Google's Intent to Ship. These are vendor numbers on ML workloads (a Hugging Face embedding benchmark, 3x on an Apple M1 Max).
- Match: moderate. Our kernels are bandwidth bound. But f16 has about 3 decimal digits. The FFT and tridiagonal solves and the pressure projection will likely lose too much accuracy, which could break the divergence guardrail. The T field in [0,1] and the velocity used only for advection are safer candidates (store f16, compute f32). Check that the RTX 3050 Ti in Chrome exposes the feature.
- Estimate: 3-5 h for T and velocity storage in the advect pass only. 8 h or more for the full pipeline, with real accuracy risk.

### 3b. Kernel fusion, texture sampling, subgroups
- No new source with verified numbers was found in this time box. The earlier report (reports/GPU convection solver optimizations.md) covers the solver side. For bilinear advection, hardware texture sampling with `textureSampleLevel` on an `rgba16float` or `r32float` filterable texture would replace 4 manual loads, but I have no sourced gain. Treat it as untested and measure it. Estimate 2 h.

## 4. Open-source repositories

I did not find any GitHub repository with a WebGPU or CUDA real-time Rayleigh-Benard solver or a dual-grid scalar transport implementation. The closest hits are generic WebGPU fluid demos built on Stam's stable fluids. None is a buoyancy-driven RB solver, and none is useful beyond the idiom for compute pipelines:
- https://github.com/indiana-dev/WebGPU-Fluid-Simulation
- https://github.com/kishimisu/WebGPU-Fluid-Simulation
- https://github.com/isjackwild/stable-fluids-in-webgpu
- https://rreusser.github.io/notebooks/stable-fluids (a notebook with Rayleigh-Taylor-like buoyancy, not a repo)
License and maintenance were not checked for these. Do not count on them.

## Ranking for this project
1. Dual-resolution (1a, 1b): the biggest structural lever. Velocity solves cost about 4x less at half resolution per direction, and T keeps 4096 detail.
2. Fewer steps via larger CFL with MacCormack/BFECC (2a): the cost is a factor 3 on a cheap kernel, the gain is fewer implicit solves per frame. Accuracy at large CFL must be measured.
3. f16 storage for T and the advection velocity only (3a): a cheap bandwidth cut. Keep the direct solves in f32.
4. Texture sampling for advection (3b): small, unsourced.
Skip flow maps (2b).
