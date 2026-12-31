const canvas = document.querySelector('canvas');
// Benchmark hooks: ?width=4096&seed=1&instant&rayleigh=6.5&prandtl=1.5&speed=0.01
const urlParams = new URLSearchParams(location.search);
const status = document.querySelector('#status');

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
const canTime = adapter.features.has('timestamp-query');
const workgroupBytes = adapter.limits.maxComputeWorkgroupStorageSize;
const device = await adapter.requestDevice({
  requiredFeatures: canTime ? ['timestamp-query'] : [],
  requiredLimits: {
    maxComputeWorkgroupStorageSize: workgroupBytes,
    // The spectrum buffer is 16 bytes per cell: 128 MiB at 4096x2048.
    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 2 ** 20),
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 2 ** 20),
  },
});
// The FFT needs a power-of-two width, and a whole row (8 * W bytes) must fit in workgroup memory.
const maxW = Math.min(urlParams.has('width') ? 4096 : 2048, 2 ** Math.floor(Math.log2(workgroupBytes / 8)));
const W = 2 ** Math.max(6, Math.floor(Math.log2(Math.min(maxW, +urlParams.get('width') || Math.max(canvas.clientWidth, 2 * canvas.clientHeight) * devicePixelRatio))));
const H = W / 2;
const N = W * H;
// Presenting pixels beyond the grid adds no detail and is slow when another GPU drives the display.
canvas.width = Math.min(W, device.limits.maxTextureDimension2D, Math.round(Math.max(canvas.clientWidth, 2 * canvas.clientHeight) * devicePixelRatio));
canvas.height = Math.round(canvas.width / 2);
const ctx = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
// Headless Chrome cannot present a WebGPU canvas on this GPU, so ?offscreen renders to a texture and caps frames in flight like a swapchain.
const offscreen = urlParams.has('offscreen');
if (!offscreen) ctx.configure({ device, format });
const offscreenTarget = offscreen ? device.createTexture({ size: [canvas.width, canvas.height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT }) : null;
const framesInFlight = [];
const frameStamps = [];

const [simCode, renderCode] = await Promise.all([
  fetch(new URL('./sim.wgsl', import.meta.url), { cache: 'no-cache' }).then((r) => r.text()),
  fetch(new URL('./render.wgsl', import.meta.url), { cache: 'no-cache' }).then((r) => r.text()),
]);


const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const paramBuf = device.createBuffer({ size: 64, usage: UNIFORM });
const [velX, velY, temp, rhsX, rhsY, rhsT] = [...Array(6)].map(() => device.createBuffer({ size: N * 4, usage: STORAGE }));
// Spectra: temperature or pressure in the first half, velocity in the second.
const spec = device.createBuffer({ size: N * 16, usage: STORAGE });
// FFT twiddle factors exp(2 pi i e / W) for e < W / 2.
const twiddleTable = device.createBuffer({ size: W * 4, usage: STORAGE, mappedAtCreation: true });
new Float32Array(twiddleTable.getMappedRange()).set(Array.from({ length: W / 2 }, (_, e) => [Math.cos((2 * Math.PI * e) / W), Math.sin((2 * Math.PI * e) / W)]).flat());
twiddleTable.unmap();

const storageEntry = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } });
const uniformEntry = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } });
const simLayout = device.createBindGroupLayout({
  entries: [uniformEntry(0), uniformEntry(20), ...[1, 2, 3, 5, 6, 7, 25].map(storageEntry), { binding: 26, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }],
});

// Physics is in tank units (height 1, free-fall time 1); each step advances CFL / (H - 1) of that time.
const MAX_CFL = 12;
const cells = H - 1;
const ra = 10 ** (urlParams.get('rayleigh') ?? 10);
const pr = 10 ** (urlParams.get('prandtl') ?? 3);
const cellsPerFrame = (urlParams.get('speed') ?? 0.01) * cells;
const steps = Math.max(1, Math.ceil(cellsPerFrame / MAX_CFL));
const CFL = cellsPerFrame / steps;
const heatDiffusion = (CFL * cells) / Math.sqrt(ra * pr);
// Weak heat diffusion is stable as a stencil in advect; otherwise temperature (kind 1) is solved with velocity (kind 2).
const explicitHeat = heatDiffusion < 0.1;
const solves = [
  { name: 'diffusion', baseKind: explicitHeat ? 2 : 1, kinds: explicitHeat ? 1 : 2 },
  { name: 'pressure', baseKind: 0, kinds: 1 },
];
for (const s of solves) {
  s.uniform = device.createBuffer({ size: 64, usage: UNIFORM });
  s.group = device.createBindGroup({
    layout: simLayout,
    entries: [
      [0, paramBuf],
      [1, velX],
      [2, velY],
      [3, temp],
      [5, rhsX],
      [6, rhsY],
      [7, rhsT],
      [20, s.uniform],
      [25, spec],
      [26, twiddleTable],
    ].map(([binding, buffer]) => ({ binding, resource: { buffer } })),
  });
}
const advectGroup = solves[0].group;

const simModule = device.createShaderModule({ code: simCode });
const simPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [simLayout] });
const [advect, introFill, noiseBlurX, noiseBlurY, fftRows, solveColumns, ifftRows] = [
  'advect',
  'introFill',
  'noiseBlurX',
  'noiseBlurY',
  'fftRows',
  'solveColumns',
  'ifftRows',
].map((entryPoint) => device.createComputePipeline({ layout: simPipelineLayout, compute: { module: simModule, entryPoint, constants: { LINE: W } } }));

const renderModule = device.createShaderModule({ code: renderCode });
const renderPipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex: { module: renderModule, entryPoint: 'vs' },
  fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format }], constants: { SCALE: W / canvas.width } },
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

// Run every pipeline once before the first frame so drivers finish compiling them up front; reset() then clears the state.
{
  const warmEnc = device.createCommandEncoder();
  const warmPass = warmEnc.beginComputePass();
  warmPass.setBindGroup(0, advectGroup);
  for (const pipeline of [advect, introFill, noiseBlurX, noiseBlurY]) {
    warmPass.setPipeline(pipeline);
    warmPass.dispatchWorkgroups(1);
  }
  warmPass.setBindGroup(0, solves[1].group);
  for (const pipeline of [fftRows, solveColumns, ifftRows]) {
    warmPass.setPipeline(pipeline);
    warmPass.dispatchWorkgroups(1);
  }
  warmPass.end();
  device.queue.submit([warmEnc.finish()]);
  await device.queue.onSubmittedWorkDone();
}

const MAX_QUERIES = 256;
const querySet = canTime ? device.createQuerySet({ type: 'timestamp', count: MAX_QUERIES }) : null;
const resolveBuf = canTime ? device.createBuffer({ size: MAX_QUERIES * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
const readBuf = canTime ? device.createBuffer({ size: MAX_QUERIES * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
const gpuTotals = {};
let gpuFrames = 0;
let timingBusy = false;
let frameCount = 0;

let seedState = +urlParams.get('seed') || 0;
let simTime = 0;
function reset() {
  // Mulberry32 when a seed is given, so benchmark runs start from the same state.
  const random = () => {
    if (!seedState) return Math.random();
    seedState = (seedState + 0x6d2b79f5) | 0;
    let t = Math.imul(seedState ^ (seedState >>> 15), 1 | seedState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  phases = [...Array(5)].map(() => random() * 2 * Math.PI);
  noiseSeed = Math.floor(random() * 1e6);
  noisePending = true;
  simTime = 0;
  introStart = performance.now() - (urlParams.has('instant') ? INTRO_MS : 0);
  introDone = false;
  introFrames = 0;
  device.queue.writeBuffer(velX, 0, new Float32Array(N));
  device.queue.writeBuffer(velY, 0, new Float32Array(N));
}
reset();

const params = new ArrayBuffer(64);
const solveParams = new ArrayBuffer(64);
const fpsEl = document.querySelector('#fps');
let fpsFrames = 0;
let fpsStart = performance.now();

async function frame(now) {
  fpsFrames++;
  if (now - fpsStart >= 500) {
    fpsEl.textContent = `${((fpsFrames * 1000) / (now - fpsStart)).toFixed(0)} FPS`;
    fpsFrames = 0;
    fpsStart = now;
    if (gpuFrames) {
      const parts = Object.entries(gpuTotals).map(([name, ms]) => `${name} ${(ms / gpuFrames).toFixed(2)}`);
      const total = Object.values(gpuTotals).reduce((a, b) => a + b, 0) / gpuFrames;
      fpsEl.title = `${W}×${H} · ${steps} steps/frame · GPU ms/frame: ${parts.join(' · ')} · total ${total.toFixed(2)}`;
      for (const name in gpuTotals) delete gpuTotals[name];
      gpuFrames = 0;
    }
  }

  const intro = Math.min(1, Math.max(0, (now - introStart) / INTRO_MS));
  if (!introDone) introFrames++;
  const msPerFrame = introFrames && !urlParams.has('instant') ? (now - introStart) / introFrames : 1000 / 60;

  new Uint32Array(params, 0, 2).set([W, H]);
  // Ease in only (ramp = t^2), so the boundary is still moving at the end and the physics carries that motion on.
  new Float32Array(params).set(
    [(CFL * CFL) / cells, intro * intro, (2 * intro * msPerFrame) / INTRO_MS / steps, BLUR_SIGMA, 0.01 * H, noiseSeed, ...phases],
    2,
  );
  device.queue.writeBuffer(paramBuf, 0, params);
  const operators = [
    [0, -1],
    [1, heatDiffusion],
    [1, CFL * cells * Math.sqrt(pr / ra)],
  ];
  for (const s of solves) {
    new Uint32Array(solveParams).set([W, H, s.baseKind]);
    operators.forEach((op, kind) => new Float32Array(solveParams).set(op, 4 + 4 * kind));
    device.queue.writeBuffer(s.uniform, 0, solveParams);
  }

  let enc = device.createCommandEncoder();
  // Every 30th frame is split into one timestamped pass per phase; other frames use a single pass, which runs faster.
  const timed = canTime && !timingBusy && frameCount++ % 30 === 0;
  const passNames = [];
  const timestampWrites = (name) => {
    if (!timed || passNames.length * 2 + 2 > MAX_QUERIES) return undefined;
    passNames.push(name);
    return { querySet, beginningOfPassWriteIndex: passNames.length * 2 - 2, endOfPassWriteIndex: passNames.length * 2 - 1 };
  };
  const rpass = enc.beginRenderPass({
    colorAttachments: [{ view: (offscreen ? offscreenTarget : ctx.getCurrentTexture()).createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    timestampWrites: timestampWrites('render'),
  });
  rpass.setPipeline(renderPipeline);
  rpass.setBindGroup(0, renderGroup);
  rpass.draw(3);
  rpass.end();
  device.queue.submit([enc.finish()]);
  // Simulating only after the draw finishes keeps the solver from delaying the browser's compositing.
  await device.queue.onSubmittedWorkDone();
  enc = device.createCommandEncoder();
  let openPass = null;
  const computePass = (name) => {
    if (timed || !openPass) {
      openPass?.end();
      openPass = enc.beginComputePass({ timestampWrites: timestampWrites(name) });
    }
    return openPass;
  };

  if (!introDone) {
    const pass = computePass('intro');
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
  for (let step = 0; introDone && step < steps; step++) {
    simTime += CFL / cells;
    const advectPass = computePass('advect');
    advectPass.setBindGroup(0, advectGroup);
    advectPass.setPipeline(advect);
    advectPass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));

    for (const s of solves) {
      const pass = computePass(s.name);
      pass.setBindGroup(0, s.group);
      pass.setPipeline(fftRows);
      pass.dispatchWorkgroups(H, s.kinds);
      pass.setPipeline(solveColumns);
      pass.dispatchWorkgroups(Math.ceil((s.baseKind ? W : W / 2 + 1) / 64), s.kinds);
      pass.setPipeline(ifftRows);
      pass.dispatchWorkgroups(H, s.kinds);
    }
  }
  openPass?.end();

  if (passNames.length) {
    enc.resolveQuerySet(querySet, 0, passNames.length * 2, resolveBuf, 0);
    enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, passNames.length * 16);
  }
  device.queue.submit([enc.finish()]);
  if (offscreen) {
    framesInFlight.push(device.queue.onSubmittedWorkDone());
    if (framesInFlight.length > 2) await framesInFlight.shift();
  }
  frameStamps.push(performance.now());
  if (passNames.length) {
    timingBusy = true;
    readBuf.mapAsync(GPUMapMode.READ, 0, passNames.length * 16).then(() => {
      const times = new BigInt64Array(readBuf.getMappedRange(0, passNames.length * 16));
      passNames.forEach((name, k) => (gpuTotals[name] = (gpuTotals[name] ?? 0) + Number(times[2 * k + 1] - times[2 * k]) / 1e6));
      gpuFrames++;
      readBuf.unmap();
      timingBusy = false;
    });
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// Read-only interface for analysis/evaluate.py; velocity is reported on the grid where it lives.
window.__sim = {
  W,
  H,
  get simTime() {
    return simTime;
  },
  // Time at which each frame finished submitting (after waiting for the GPU in offscreen mode).
  frameStamps,
  async readFields() {
    const staging = [temp, velX, velY].map((source) => {
      const copy = device.createBuffer({ size: source.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(source, 0, copy, 0, source.size);
      device.queue.submit([enc.finish()]);
      return copy;
    });
    const [temperature, velocityX, velocityY] = await Promise.all(
      staging.map(async (copy) => {
        await copy.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(copy.getMappedRange().slice(0));
        copy.destroy();
        return values;
      }),
    );
    return { temperature, velocityX, velocityY, velocityWidth: W, velocityHeight: H };
  },
};
