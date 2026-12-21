# 2D Convection (WebGPU)

Rayleigh–Bénard convection in a 2D box: a heated plate on the bottom, a cooled plate on the top, periodic side walls. The fluid is simulated on the GPU with WebGPU compute shaders and the temperature field is rendered in grayscale (hot = black, cold = white).

## Run

No build step. Serve the folder over HTTP and open it in a WebGPU-capable browser (Chrome/Edge 113+, or Firefox/Safari with WebGPU enabled):

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Model

Incompressible Navier–Stokes with the Boussinesq approximation, on a grid sized to the canvas's device-pixel width, capped at 1024 (rounded so it halves evenly for multigrid), height = width / 2.

The physics is in tank units (height 1, free-fall time 1), so the same settings look the same at any resolution:

- **Rayleigh** `Ra` and **Prandtl** `Pr` set viscosity `√(Pr/Ra)` and thermal diffusivity `1/√(Ra·Pr)`. Lower `Ra` gives larger plumes.
- **Speed** is simulated time per frame; each step advances `3 / (H − 1)` of it (up to 3 cells of motion per step), so finer grids take more steps per frame.

Each step:

- `advect`: semi-Lagrangian advection of velocity and temperature plus buoyancy `T − 0.5`, reading velocity projected on the fly (stored velocity minus the last pressure gradient).
- Implicit diffusion of temperature, then of velocity (x and y solved together), then the pressure Poisson solve. When diffusion per step is mild (≤ 4 cell²) it uses a few fine-grid Gauss-Seidel sweeps; otherwise, and always for pressure, a geometric multigrid V-cycle.
- The smoother (`smoothTile`) loads a 16×16 tile plus a 5-cell halo into workgroup memory and runs 2 red-black sweeps per dispatch; the same dispatch also initialises from the right-hand side, computes the divergence, applies the coarse-grid correction, or computes and restricts the residual. The coarsest level (≤ 512 cells) is solved with SOR in one workgroup.
- Plates are fixed values (T = 1 bottom, T = 0 top, no-slip), pressure is Neumann at the plates, and the side walls are periodic. Everything runs in one compute pass per frame.

Files: `src/sim.wgsl` (compute kernels), `src/render.wgsl` (display), `src/main.js` (WebGPU setup and frame loop).
