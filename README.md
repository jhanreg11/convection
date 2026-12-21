# 2D Convection (WebGPU)

Rayleigh–Bénard convection in a 2D box: a heated plate on the bottom, a cooled plate on the top, periodic side walls. The fluid is simulated on the GPU with WebGPU compute shaders and the temperature field is rendered in grayscale (hot = black, cold = white).

## Run

No build step. Serve the folder over HTTP and open it in a WebGPU-capable browser (Chrome/Edge 113+, or Firefox/Safari with WebGPU enabled):

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Model

Incompressible Navier–Stokes with the Boussinesq approximation, on a grid sized to the canvas's device-pixel width, rounded down to a power of two (for the FFT) and capped at 2048 (1024 if the GPU offers less than 24 KB of workgroup memory), height = width / 2.

The physics is in tank units (height 1, free-fall time 1), so the same settings look the same at any resolution:

- **Rayleigh** `Ra` and **Prandtl** `Pr` set viscosity `√(Pr/Ra)` and thermal diffusivity `1/√(Ra·Pr)`. Lower `Ra` gives larger plumes.
- **Speed** is simulated time per frame; each step advances `3 / (H − 1)` of it (up to 3 cells of motion per step), so finer grids take more steps per frame.

Each step:

- `advect`: semi-Lagrangian advection of velocity and temperature plus buoyancy `T − 0.5`. Stored velocity is already projected.
- Implicit diffusion of temperature and velocity (x and y as one complex field u + iv) in the same passes, one dispatch row each, then the pressure Poisson solve. All three are solved exactly (to rounding) by a direct transform solver:
  - `fftRows`: radix-2 FFT along the periodic x axis, one workgroup per row in workgroup memory (the pressure solve computes the divergence while loading).
  - `solveColumns`: per x-frequency the 2D operator becomes a tridiagonal system along y, solved by parallel cyclic reduction, one workgroup per frequency.
  - `ifftRows`: inverse FFT back to the grid. For pressure, `solveColumns` turns the solution into its gradient (spectral in x, central difference in y), so `ifftRows` subtracts it straight from velocity.
  - Temperature and pressure are real fields, so only frequencies 0…W/2 are stored and solved; the rest is the conjugate mirror.
- Plates are fixed values (T = 1 bottom, T = 0 top, no-slip), pressure is Neumann at the plates, and the side walls are periodic. Everything runs in one compute pass per frame, except every 30th frame, which is split into one timestamped pass per phase to show the GPU time breakdown under the title (when the browser supports `timestamp-query`). All pipelines are dispatched once at startup so the driver compiles them before the intro.

Files: `src/sim.wgsl` (compute kernels), `src/render.wgsl` (display), `src/main.js` (WebGPU setup and frame loop).
