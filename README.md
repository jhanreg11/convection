# 2D Convection (WebGPU)

Rayleigh–Bénard convection in a 2D box: a heated plate on the bottom, a cooled plate on the top, periodic side walls. The fluid is simulated on the GPU with WebGPU compute shaders and the temperature field is rendered with an inferno colormap.

## Run

No build step. Serve the folder over HTTP and open it in a WebGPU-capable browser (Chrome/Edge 113+, or Firefox/Safari with WebGPU enabled):

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Model

Incompressible Navier–Stokes with the Boussinesq approximation on a 512×256 grid:

- `advect`: semi-Lagrangian advection of velocity and temperature, viscosity and thermal diffusion, buoyancy `b·(T − 0.5)`, plate boundary conditions (T=1 bottom, T=0 top, no-slip).
- `divergence` + `relaxRed`/`relaxBlack`: pressure Poisson solve with red-black SOR.
- `project`: subtract the pressure gradient to keep the flow divergence-free.

Files: `src/sim.wgsl` (compute kernels), `src/render.wgsl` (display), `src/main.js` (WebGPU setup and frame loop).
