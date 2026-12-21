# How the convection simulator works (and the physics behind it)

This explains what the simulation on the page is doing, the physics it is based on, and how a GPU turns that physics into a moving picture 60 times a second. It assumes you've seen some intro physics and calculus, but nothing beyond that.

---

## 1. What you're looking at

Picture a thin, wide tank of liquid, seen from the side. The bottom plate is kept hot and the top plate is kept cold. On screen, **black is hot and white is cold**.

Liquid near the bottom plate warms up. Warm liquid expands a tiny bit, so it's slightly less dense than the liquid above it, and it wants to rise. Liquid near the top plate cools, gets denser, and wants to sink. But it can't all move at once. Liquid can't just vanish from one place and appear in another; whatever rises has to be replaced by something sinking. So the motion organizes itself into **plumes**: mushroom-shaped columns of hot liquid shooting up, cold ones falling down, and loops of flow (convection cells) in between.

![The setup: hot plate below, cold plate above. Hot plumes rise, cold plumes sink, and the flow between them turns in rolls. The left and right edges wrap around.](writeup-figures/tank_schematic.svg)

*The setup: hot plate below, cold plate above. Hot plumes rise, cold plumes sink, and the flow between them turns in rolls. The left and right edges wrap around.*

This is **Rayleigh–Bénard convection**. It's the same thing that happens in a pot of water on the stove, in the Earth's mantle, in the outer layer of the Sun, and in the air above a hot road.

The simulation starts with a hot pool sitting under a cold pool, with a gently wavy boundary between them. That's unstable, like holding a glass of water upside down, and it breaks into plumes within a few seconds.

![A real frame from the simulator (1024 × 512, seed 1, about 12 free-fall times in). Red arrows show where the liquid is moving. Notice the thin dark layer on the hot plate and the light layer under the cold plate.](writeup-figures/snapshot_with_flow.png)

*A real frame from the simulator (1024 × 512, seed 1, about 12 free-fall times in). Red arrows show where the liquid is moving. Notice the thin dark layer on the hot plate and the light layer under the cold plate.*

---

## 2. The physics

### 2.1 Three things the liquid "cares about"

At every point in the tank the simulation tracks three things:

- **Temperature** `T`: from 0 (as cold as the top plate) to 1 (as hot as the bottom plate).
- **Velocity** `(u, v)`: how fast the liquid moves sideways and up/down.
- **Pressure** `p`: needed to keep the liquid from compressing (more on this in 2.4).

### 2.2 Four effects drive everything

Each moment, the liquid feels four effects. The equations of fluid motion (the **Navier–Stokes equations**) are just these four effects written in calculus.

1. **Being carried along (advection).** Heat and momentum ride along with the moving liquid. If a blob of hot liquid moves up, its temperature moves up with it.
2. **Buoyancy.** Hot liquid gets an upward push and cold liquid a downward push, proportional to how far its temperature is from the average.
3. **Spreading out (diffusion).**
   - Heat leaks from hot regions into cold ones. That's **thermal diffusion**, with a strength called the thermal diffusivity κ ("kappa").
   - Velocity also smears out: fast-moving liquid drags its slower neighbors along. That's **viscosity**, ν ("nu"). Honey has high viscosity and water low.
4. **Incompressibility.** Liquid can't be squeezed. Any amount flowing into a region must flow out. Pressure is what enforces this.

### 2.3 The Boussinesq trick

Real liquids change density by only a fraction of a percent when heated. The **Boussinesq approximation** says: ignore that tiny density change everywhere except in the one place it matters, which is buoyancy. So the liquid is treated as perfectly incompressible, but hot parcels still feel an upward force. This is accurate for almost all lab and everyday convection, and it makes the math much simpler.

### 2.4 Why pressure is weird

In a gas, pressure comes from how squeezed the gas is. In an incompressible liquid nothing gets squeezed, so pressure plays a different role. It's whatever force field is needed, at each instant, to make the flow obey "what goes in must come out".

Mathematically, "nothing piles up anywhere" means the velocity field has zero **divergence**. To enforce it, the simulation solves a **Poisson equation** for the pressure every step. Then it subtracts the pressure's slope (gradient) from the velocity. This step is called **projection**. It's also the most expensive part of most fluid simulations, because what happens at one point affects every other point instantly: the equation is global.

### 2.5 The two numbers that describe the whole tank

You could describe the tank with a dozen quantities: plate temperatures, tank height, gravity, how much the liquid expands, its viscosity, its heat diffusivity. It turns out the behavior depends only on two combinations of them, both without units.

**The Rayleigh number, Ra:**

```
       (buoyancy pushing things to move)         g · α · ΔT · H³
Ra  =  ──────────────────────────────────  =  ───────────────────
        (viscosity and diffusion resisting)          ν · κ
```

Here g is gravity, α is how much the liquid expands per degree, ΔT is the temperature difference between the plates, and H is the tank height. Ra is a tug-of-war:

| Ra | What happens |
|---|---|
| below about 1,700 | Heat just conducts through the still liquid. Nothing moves. |
| a few thousand | Steady rolling cells |
| about 10⁵–10⁶ | Plumes that wobble, merge and split |
| 10⁸ and up | Turbulence |

**The default here is Ra = 10^6.5 ≈ 3.2 million**: lively plumes, but not full turbulence. The Rayleigh slider changes it. Lower Ra means bigger, slower, calmer plumes.

**The Prandtl number, Pr = ν / κ:** how fast momentum spreads compared with heat.

| Liquid | Pr |
|---|---|
| Air | about 0.7 |
| Water | about 7 |
| Oils | hundreds to thousands |

**The default is Pr = 10^1.5 ≈ 32**, a liquid more sluggish than water. With a high Prandtl number, the velocity field is smooth and lazy, while temperature can form thin, sharp sheets and filaments, because heat diffuses much more slowly than momentum. That's why the plumes have crisp edges.

![What the tank does at each Rayleigh number. The default setting sits in the wobbly-plume range, well below full turbulence. The boundaries between regimes are approximate.](writeup-figures/rayleigh_regimes.png)

*What the tank does at each Rayleigh number. The default setting sits in the wobbly-plume range, well below full turbulence. The boundaries between regimes are approximate.*

### 2.6 How much heat gets through: the Nusselt number

If the liquid sat still, heat would just conduct from bottom to top. Convection carries extra heat by physically moving hot liquid up. The **Nusselt number, Nu**, is the ratio:

```
Nu = (heat actually carried) / (heat carried by conduction alone)
```

In the simulation at the default settings, **Nu ≈ 17**: the moving liquid carries about 17 times more heat than still liquid would. Nu is the standard "did you get the physics right?" check for convection simulations. It grows roughly like Ra^0.3.

### 2.7 Boundary layers: where the action is

Right next to each plate there's a thin layer where the liquid barely moves and heat crosses mostly by conduction. Its thickness is roughly H / (2·Nu), about 3% of the tank height here. Plumes peel off these layers like drops falling from a faucet. Resolving these thin layers is the main reason a simulation needs a fine grid.

![Temperature averaged across the width, from the frame above. Without flow it would be the dotted straight line. With convection the middle is well mixed, and almost the whole temperature drop happens in thin layers at the plates. (This one frame gives Nu ≈ 15; the long-run average is about 17.)](writeup-figures/mean_temperature_profile.png)

*Temperature averaged across the width, from the frame above. Without flow it would be the dotted straight line. With convection the middle is well mixed, and almost the whole temperature drop happens in thin layers at the plates. (This one frame gives Nu ≈ 15; the long-run average is about 17.)*

### 2.8 Why it never settles down: chaos

At this Rayleigh number the flow is **chaotic**. Two runs that start almost identically end up looking completely different after a while: a plume that leans left in one run leans right in the other. You can't predict exactly where the plumes will be. But averages, like the Nusselt number or the typical spacing between plumes, are reliable. That's why speed and accuracy were judged on averages over time and over several random starts.

---

## 3. How the computer simulates it

### 3.1 Chopping space and time into pieces

A computer can't handle a continuous liquid, so the tank is divided into a **grid** of little cells, 2048 × 1024 by default (about 2 million cells). Each cell stores one temperature, one velocity and one pressure.

Time is chopped into **steps**. Each step moves the simulation forward by a small amount of time, `dt`.

### 3.2 Tank units

The simulation measures everything in "tank units":

- **Distance:** the tank height is 1.
- **Time:** one **free-fall time**, the time a hot blob would take to cross the tank if buoyancy alone accelerated it.

In these units, the viscosity is just √(Pr/Ra) ≈ 0.003 and the heat diffusivity is 1/√(Ra·Pr) ≈ 0.0001. Because the physics is defined in tank units rather than per cell, the same slider settings give the same-looking flow at any grid resolution. A finer grid just shows it more sharply.

The **speed** slider sets how much simulated time passes per frame: 0.01 free-fall times by default.

### 3.3 One step, in four moves

Every step does the four effects from section 2.2, in order.

![One simulation step. Steps 1 to 3 repeat several times per frame; drawing happens once per frame.](writeup-figures/step_pipeline.svg)

*One simulation step. Steps 1 to 3 repeat several times per frame; drawing happens once per frame.*

**1. Advect: "where did this liquid come from?"** For each cell, the simulation looks at the local velocity and traces *backwards* in time to find where that bit of liquid was one step ago. It reads the temperature and velocity there, blending the four nearest cells, and copies them into the cell. This is called **semi-Lagrangian advection**. The backward trick makes it stable no matter how big the step is; the forward version blows up if the liquid moves more than a cell per step. It also adds the buoyancy kick: hot cells get pushed up and cold ones down.

![Semi-Lagrangian advection. To update the blue cell, follow the flow backwards for one step, then read the value there by blending the four closest cells.](writeup-figures/semi_lagrangian_backtrace.svg)

*Semi-Lagrangian advection. To update the blue cell, follow the flow backwards for one step, then read the value there by blending the four closest cells.*

**2. Diffuse heat and velocity.** Heat spreads and momentum smears. The obvious way is "each cell averages a bit with its neighbors", but that becomes unstable if the step is too long. Instead the simulation uses an **implicit** method. It solves "what field, after spreading, gives the field I have now?" That's stable for any step size, but it means solving a big system of equations with one unknown per cell.

**3. Project: enforce "what goes in must come out".** Compute how much each cell is gaining or losing liquid (the divergence), solve the Poisson equation for pressure, and subtract the pressure gradient from the velocity. Now the flow is incompressible again.

**4. Draw.** Turn each cell's temperature into a shade of gray and put it on the screen.

### 3.4 The fast solver: waves sideways, a chain vertically

Steps 2 and 3 both mean solving one big linear system with millions of unknowns, every step, several times per frame. The simulator does this with a trick that uses the shape of the tank.

**Sideways: waves (Fourier transform).** The tank wraps around sideways: liquid leaving the right edge comes back on the left. On a loop like that, any pattern can be written as a sum of sine waves (a **Fourier series**). Spreading and pressure act on each wave independently: a wave with wavelength λ just gets damped by an amount that depends on λ. The **Fast Fourier Transform (FFT)** converts each row of cells into its sine waves in about n·log(n) operations, instead of n².

**Vertically: a chain.** After the sideways FFT, each wave is its own separate problem in the vertical direction. In that direction each cell only talks to the cell directly above and below it, so each wave's equations form a simple chain, called a **tridiagonal system**. Chains have fast exact solutions. The GPU version, **parallel cyclic reduction**, has many threads repeatedly eliminate every other link of the chain until it's solved.

**Then back.** An inverse FFT turns the waves back into rows of cells.

![The fast solver. The FFT turns each row into waves. Each wave then becomes a separate vertical chain, which is solved exactly. An inverse FFT turns the waves back into cells.](writeup-figures/fft_chain_solver.svg)

*The fast solver. The FFT turns each row into waves. Each wave then becomes a separate vertical chain, which is solved exactly. An inverse FFT turns the waves back into cells.*

The result is an exact answer (to rounding), not an approximation that gets refined over many passes. The earlier version of this project used **multigrid**, an iterative method that improves a guess by working on coarser and coarser copies of the grid. That's faster to write but only approximate. The FFT solver cut the leftover divergence about 10× and made the whole frame about 25% faster (4.6 ms down to 3.4 ms of GPU time at 1024 × 512).

### 3.5 Why a GPU, and why it's fast

Every cell does the same small calculation, independently of the others, within each move. A graphics card is built for exactly that: thousands of tiny processors running the same instructions on different data at once. **WebGPU** is the browser's way to run such programs, called **compute shaders**, written here in a language called WGSL.

The surprise when optimizing: the GPU's arithmetic is rarely the bottleneck. **Memory is.** Reading and writing millions of numbers per pass dominates the time, so most speed-ups come from touching memory fewer times, or in a friendlier order.

### 3.6 Step size and the "CFL number"

How long can one time step be? A classic rule (the **CFL condition**, after Courant, Friedrichs and Lewy) limits how many cells the liquid may move per step. This simulator uses up to 3 cells per step, measured at free-fall speed. At 2048 wide that means 3 steps per frame; at 4096 wide, 7. A finer grid has smaller cells, so the liquid crosses more of them in the same time, and you need more steps.

That's the brutal part of resolution. Doubling the width gives 4× the cells, and also about 2× the steps: roughly 8× the work per frame.

![Why high resolution is expensive. Steps per frame are rounded to whole numbers, so the jumps are uneven (3× then 9×), but on average each doubling of width costs about 8×.](writeup-figures/resolution_cost.png)

*Why high resolution is expensive. Steps per frame are rounded to whole numbers, so the jumps are uneven (3× then 9×), but on average each doubling of width costs about 8×.*

---

## 4. Performance today

| Grid | Steps per frame | Frames per second (this laptop, RTX 3050 Ti) |
|---|---|---|
| 1024 × 512 | 2 | 60 (with lots of headroom) |
| 2048 × 1024 (the default on your screen) | 3 | about 50–60 |
| 4096 × 2048 | 7 | about 5 |

---

## 5. What the 4096-wide experiment found

The goal was 60 FPS at 4096 × 2048 with the same physics. It was stopped before reaching it, but it taught a few real things.

**1. At these settings, 4096 wide is more detail than the physics contains.**
The simulation measured how much of the temperature pattern lives at each size scale. Almost everything is in features wider than about 64 cells of the 4096 grid (1.5% of the tank width). Below about 32 cells there's literally nothing but computer rounding error.

The reason is heat diffusion. Small temperature wiggles smooth out very fast: the smoothing rate goes like 1/size². A wiggle 32 cells wide is erased in a small fraction of a free-fall time, faster than the flow can create it. So at Ra = 3 million and Pr = 32, a 4096 grid would look the same as a 2048 grid. The extra cells only start to matter at much higher Rayleigh numbers.

![How much of the temperature pattern lives at each size, on the 4096-wide grid. Almost nothing is smaller than about 64 cells; below 32 cells there is only rounding error.](results/figures/1.1.1_temperature_variance_by_wavelength_octave.png)

*How much of the temperature pattern lives at each size, on the 4096-wide grid. Almost nothing is smaller than about 64 cells; below 32 cells there is only rounding error.*

**2. The step-size rule was far too cautious.**
The 3-cells-per-step limit assumed liquid moving at free-fall speed. The real flow moves at only a fraction of that, and the backward-tracing advection is stable anyway. Taking **1 step per frame instead of 7** gave **33 FPS instead of 4.8** (6.9×). Heat transport changed by only 3.5%. The plumes came out slightly sharper, because each step adds a little numerical blur, and fewer steps means less of it.

![Frame time at 4096 wide against steps per frame. Time grows in direct proportion to the step count, so fewer steps is the biggest lever. The dashed line is the 60 FPS goal.](results/figures/1.3.1_frame_time_by_steps_per_frame.png)

*Frame time at 4096 wide against steps per frame. Time grows in direct proportion to the step count, so fewer steps is the biggest lever. The dashed line is the 60 FPS goal.*

**3. The solver itself had about 2× of headroom.**
A rewrite of the FFT and chain-solver kernels made each step 1.83× faster with identical results. The main changes:
- reading memory in order instead of jumping around;
- swapping the parallel chain solver for a simpler sequential one per column (the Thomas algorithm);
- an FFT that combines four values at a time instead of two, so it makes half as many passes over each row.

**4. The idea that would probably have finished the job: two grids.**
Since velocity is smooth at Pr = 32 (section 2.5), velocity and pressure could live on a grid 4× coarser in each direction, with only temperature on the fine grid. Velocity and pressure are about 78% of the work, so they would get about 16× cheaper. Research codes do this for high-Prandtl-number convection. It was being built when the experiment was stopped. Steps 2 + 3 + 4 together were projected to reach 60 FPS.

The app was put back to the baseline version. The experimental code is saved on local git branches (`hillclimb/1.2` to `hillclimb/1.6`), and the measurements are in `notebook.md` and `results/`.

---

## Glossary

| Term | Meaning |
|---|---|
| Advection | Stuff (heat, momentum) being carried along by the flow |
| Boussinesq approximation | Treat the liquid as incompressible, except that hot liquid is buoyant |
| CFL number | How many grid cells the liquid moves per time step |
| Diffusion | Spreading out: heat leaking to cold areas, or velocity smearing (viscosity) |
| Divergence | How much liquid a small region is gaining or losing; zero for an incompressible liquid |
| FFT | Fast Fourier Transform: rewrites a row of numbers as a sum of sine waves, quickly |
| Free-fall time | Time for a hot blob to cross the tank under buoyancy alone; the simulation's time unit |
| Implicit method | Solving for the future state as a system of equations; stable for big steps |
| Nusselt number (Nu) | How many times more heat convection carries than conduction would; about 17 here |
| Plume | A rising column of hot liquid (or a sinking column of cold liquid) |
| Prandtl number (Pr) | Viscosity ÷ heat diffusivity: how sluggish momentum is compared with heat; 32 here |
| Projection | The step that removes divergence from the velocity using pressure |
| Rayleigh number (Ra) | Buoyancy ÷ (viscosity × diffusion): how hard the liquid is driven; 3.2 million here |
| Semi-Lagrangian | Advection by tracing each cell backward to where its liquid came from |
| Tridiagonal system | Equations where each unknown only connects to its two neighbors, like a chain |
| WebGPU / compute shader | The browser's way to run many small parallel programs on the graphics card |
