const canvas = document.querySelector('canvas');
// W = (even coarse width <= 32) * 2^k, so every multigrid level halves evenly down to <= 512 cells.
const targetW = Math.min(1024, canvas.clientWidth * devicePixelRatio);
const levelCount = Math.max(0, Math.ceil(Math.log2(targetW / 32)));
const W = 2 * Math.max(1, Math.floor(targetW / 2 ** levelCount / 2)) * 2 ** levelCount;
const H = W / 2;
const N = W * H;
const status = document.querySelector('#status');
canvas.width = W;
canvas.height = H;

if (!window.isSecureContext) {
  status.textContent = 'WebGPU needs a secure context: open via http://localhost, not file:// or a LAN IP.';
  throw new Error('Insecure context');
}
if (!navigator.gpu) {
  status.textContent = 'WebGPU is disabled in this browser. In Chrome on Linux enable chrome://flags/#enable-unsafe-webgpu and #enable-vulkan, then restart.';
  throw new Error('WebGPU unavailable');
}
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) {
  status.textContent = 'WebGPU is enabled but no GPU adapter was found. Check chrome://gpu for the WebGPU status.';
  throw new Error('No adapter');
}
const device = await adapter.requestDevice();
const ctx = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
ctx.configure({ device, format });

const [simCode, renderCode] = await Promise.all([
  fetch(new URL('./sim.wgsl', import.meta.url)).then((r) => r.text()),
  fetch(new URL('./render.wgsl', import.meta.url)).then((r) => r.text()),
]);


const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const paramBuf = device.createBuffer({ size: 64, usage: UNIFORM });
const [velX, velY, temp, pres, rhsX, rhsY, rhsT, div] = [...Array(8)].map(() => device.createBuffer({ size: N * 4, usage: STORAGE }));
const unused = [...Array(6)].map(() => device.createBuffer({ size: 4, usage: STORAGE }));

const levels = [];
for (let w = W, h = H; ; w /= 2, h /= 2) {
  levels.push({
    w,
    h,
    scratch: levels.length ? [...Array(4)].map(() => device.createBuffer({ size: w * h * 4, usage: STORAGE })) : null,
    uniforms: [0, 1, 2].map(() => device.createBuffer({ size: 32, usage: UNIFORM })),
  });
  // coarseSolve runs the coarsest level in workgroup memory sized for 512 cells.
  if (w * h <= 512) break;
}

// Solve kinds index levels[l].uniforms: 0 = pressure, 1 = temperature diffusion, 2 = viscosity.
// Level 0 buffers per solve: [p, f, p2, f2]. Velocity solves x and y together; pressure reads velX/velY as p2/f2.
const solves = [
  { kind: 1, top: [temp, rhsT, unused[0], unused[1]] },
  { kind: 2, top: [velX, rhsX, velY, rhsY] },
  { kind: 0, top: [pres, div, velX, velY] },
];

const storageEntry = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } });
const uniformEntry = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } });
const advectLayout = device.createBindGroupLayout({ entries: [uniformEntry(0), ...[1, 2, 3, 4, 5, 6, 7].map(storageEntry)] });
const solveLayout = device.createBindGroupLayout({ entries: [uniformEntry(10), ...[11, 12, 13, 14, 15, 16, 17, 18].map(storageEntry)] });

const advectGroup = device.createBindGroup({
  layout: advectLayout,
  entries: [paramBuf, velX, velY, temp, pres, rhsX, rhsY, rhsT].map((buffer, binding) => ({ binding, resource: { buffer } })),
});
for (const s of solves) {
  s.groups = levels.map((lv, l) =>
    device.createBindGroup({
      layout: solveLayout,
      entries: [
        [10, lv.uniforms[s.kind]],
        [11, (l === 0 ? s.top : lv.scratch)[0]],
        [12, (l === 0 ? s.top : lv.scratch)[1]],
        [13, levels[l + 1]?.scratch[0] ?? unused[2]],
        [14, levels[l + 1]?.scratch[1] ?? unused[3]],
        [15, (l === 0 ? s.top : lv.scratch)[2]],
        [16, (l === 0 ? s.top : lv.scratch)[3]],
        [17, levels[l + 1]?.scratch[2] ?? unused[4]],
        [18, levels[l + 1]?.scratch[3] ?? unused[5]],
      ].map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    }),
  );
}

const simModule = device.createShaderModule({ code: simCode });
const [advect, introFill, noiseBlurX, noiseBlurY] = ['advect', 'introFill', 'noiseBlurX', 'noiseBlurY'].map((entryPoint) =>
  device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [advectLayout] }),
    compute: { module: simModule, entryPoint },
  }),
);
const solveLayoutPipeline = device.createPipelineLayout({ bindGroupLayouts: [solveLayout] });
const [smoothOnly, smoothOnlyInit, smoothDown, smoothDownInit, smoothDownDivergence, smoothUp, coarseSolve] = [
  'smoothOnly',
  'smoothOnlyInit',
  'smoothDown',
  'smoothDownInit',
  'smoothDownDivergence',
  'smoothUp',
  'coarseSolve',
].map((entryPoint) => device.createComputePipeline({ layout: solveLayoutPipeline, compute: { module: simModule, entryPoint } }));

const renderModule = device.createShaderModule({ code: renderCode });
const renderPipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex: { module: renderModule, entryPoint: 'vs' },
  fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format }] },
});
const renderGroup = device.createBindGroup({
  layout: renderPipeline.getBindGroupLayout(0),
  entries: [
    { binding: 0, resource: { buffer: paramBuf } },
    { binding: 1, resource: { buffer: temp } },
  ],
});

const INTRO_MS = 3000;
const BLUR_SIGMA = 0.01 * H;
let phases = [];
let introStart = 0;
let introDone = false;
let introFrames = 0;
let noiseSeed = 0;
let noisePending = true;

function reset() {
  phases = [...Array(5)].map(() => Math.random() * 2 * Math.PI);
  noiseSeed = Math.floor(Math.random() * 1e6);
  noisePending = true;
  introStart = performance.now();
  introDone = false;
  introFrames = 0;
  device.queue.writeBuffer(velX, 0, new Float32Array(N));
  device.queue.writeBuffer(velY, 0, new Float32Array(N));
  device.queue.writeBuffer(pres, 0, new Float32Array(N));
}
reset();

const controls = Object.fromEntries(
  [...document.querySelectorAll('input[type=range]')].map((el) => {
    const out = document.querySelector(`output[for=${el.id}]`);
    const show = () => (out.textContent = 'log' in el.dataset ? (10 ** el.value).toPrecision(2) : el.value);
    el.addEventListener('input', show);
    show();
    return [el.id, el];
  }),
);

let paused = false;
const pauseBtn = document.querySelector('#pause');
pauseBtn.addEventListener('click', () => {
  paused = !paused;
  pauseBtn.textContent = paused ? 'Resume' : 'Pause';
});
document.querySelector('#reset').addEventListener('click', reset);

// Physics is in tank units (height 1, free-fall time 1); each step advances CFL / (H - 1) of that time.
const CFL = 3;
const cells = H - 1;
const params = new ArrayBuffer(64);
const levelParams = new ArrayBuffer(32);
const levelU32 = new Uint32Array(levelParams);
const levelF32 = new Float32Array(levelParams);
const fpsEl = document.querySelector('#fps');
let fpsFrames = 0;
let fpsStart = performance.now();

function frame(now) {
  const ra = 10 ** controls.rayleigh.value;
  const pr = 10 ** controls.prandtl.value;
  const steps = Math.max(1, Math.round((controls.speed.value * cells) / CFL));

  fpsFrames++;
  if (now - fpsStart >= 500) {
    fpsEl.textContent = `${((fpsFrames * 1000) / (now - fpsStart)).toFixed(0)} FPS · ${W}×${H} · ${steps} steps/frame`;
    fpsFrames = 0;
    fpsStart = now;
  }

  const intro = Math.min(1, Math.max(0, (now - introStart) / INTRO_MS));
  if (!introDone) introFrames++;
  const msPerFrame = introFrames ? (now - introStart) / introFrames : 1000 / 60;

  new Uint32Array(params, 0, 2).set([W, H]);
  // Ease in only (ramp = t^2), so the boundary is still moving at the end and the physics carries that motion on.
  new Float32Array(params).set(
    [(CFL * CFL) / cells, intro * intro, (2 * intro * msPerFrame) / INTRO_MS / steps, BLUR_SIGMA, 0.015 * H, noiseSeed, ...phases],
    2,
  );
  device.queue.writeBuffer(paramBuf, 0, params);
  const operators = [
    [0, -1],
    [1, (CFL * cells) / Math.sqrt(ra * pr)],
    [1, CFL * cells * Math.sqrt(pr / ra)],
  ];
  levels.forEach((lv, l) => {
    operators.forEach(([c0, c1], kind) => {
      levelU32.set([lv.w, lv.h]);
      levelF32.set([4 ** l, c0, c1], 2);
      levelU32[5] = kind !== 0 && l === 0 ? 1 : 0;
      levelU32[6] = kind === 2 ? 1 : 0;
      device.queue.writeBuffer(lv.uniforms[kind], 0, levelParams);
    });
  });

  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  if (!introDone) {
    pass.setBindGroup(0, advectGroup);
    if (noisePending) {
      pass.setPipeline(noiseBlurX);
      pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));
      pass.setPipeline(noiseBlurY);
      pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));
      noisePending = false;
    }
    pass.setPipeline(introFill);
    pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));
    introDone = intro >= 1;
  }
  const last = levels.length - 1;
  for (let step = 0; !paused && introDone && step < steps; step++) {
    pass.setBindGroup(0, advectGroup);
    pass.setPipeline(advect);
    pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));

    for (const s of solves) {
      const alpha = operators[s.kind][1];
      // Mild diffusion is solved by a few fine-grid sweeps (2 per dispatch); otherwise use multigrid V-cycles.
      if (s.kind !== 0 && alpha <= 4) {
        pass.setBindGroup(0, s.groups[0]);
        for (let d = 0; d < Math.ceil((2 + 2 * alpha) / 2); d++) {
          pass.setPipeline(d === 0 ? smoothOnlyInit : smoothOnly);
          pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));
        }
        continue;
      }
      for (let c = 0; c < +controls.cycles.value; c++) {
        for (let l = 0; l < last; l++) {
          pass.setBindGroup(0, s.groups[l]);
          pass.setPipeline(l > 0 || c > 0 ? smoothDown : s.kind === 0 ? smoothDownDivergence : smoothDownInit);
          pass.dispatchWorkgroups(Math.ceil(levels[l].w / 16), Math.ceil(levels[l].h / 16));
        }
        pass.setBindGroup(0, s.groups[last]);
        pass.setPipeline(coarseSolve);
        pass.dispatchWorkgroups(1);
        for (let l = last - 1; l >= 0; l--) {
          pass.setBindGroup(0, s.groups[l]);
          pass.setPipeline(smoothUp);
          pass.dispatchWorkgroups(Math.ceil(levels[l].w / 16), Math.ceil(levels[l].h / 16));
        }
      }
    }
  }
  pass.end();

  const rpass = enc.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
  });
  rpass.setPipeline(renderPipeline);
  rpass.setBindGroup(0, renderGroup);
  rpass.draw(3);
  rpass.end();
  device.queue.submit([enc.finish()]);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
