const W = 512;
const H = 256;
const N = W * H;

const canvas = document.querySelector('canvas');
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
const adapter = await navigator.gpu.requestAdapter();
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
const paramBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
const velBuf = device.createBuffer({ size: N * 8, usage: STORAGE });
const velOutBuf = device.createBuffer({ size: N * 8, usage: STORAGE });
const tempBuf = device.createBuffer({ size: N * 4, usage: STORAGE });
const tempOutBuf = device.createBuffer({ size: N * 4, usage: STORAGE });
const presBuf = device.createBuffer({ size: N * 4, usage: STORAGE });
const divBuf = device.createBuffer({ size: N * 4, usage: STORAGE });
const simBuffers = [paramBuf, velBuf, velOutBuf, tempBuf, tempOutBuf, presBuf, divBuf];

const simLayout = device.createBindGroupLayout({
  entries: simBuffers.map((_, i) => ({
    binding: i,
    visibility: GPUShaderStage.COMPUTE,
    buffer: { type: i === 0 ? 'uniform' : 'storage' },
  })),
});
const simBindGroup = device.createBindGroup({
  layout: simLayout,
  entries: simBuffers.map((buffer, i) => ({ binding: i, resource: { buffer } })),
});
const simModule = device.createShaderModule({ code: simCode });
const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [simLayout] });
const [advect, divergence, relaxRed, relaxBlack, project] = ['advect', 'divergence', 'relaxRed', 'relaxBlack', 'project'].map(
  (entryPoint) => device.createComputePipeline({ layout: pipelineLayout, compute: { module: simModule, entryPoint } }),
);

const renderModule = device.createShaderModule({ code: renderCode });
const renderPipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex: { module: renderModule, entryPoint: 'vs' },
  fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format }] },
});
const renderBindGroup = device.createBindGroup({
  layout: renderPipeline.getBindGroupLayout(0),
  entries: [
    { binding: 0, resource: { buffer: paramBuf } },
    { binding: 1, resource: { buffer: tempBuf } },
  ],
});

function reset() {
  const temp = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      temp[y * W + x] = 1 - y / (H - 1) + (Math.random() - 0.5) * 0.02;
    }
  }
  device.queue.writeBuffer(tempBuf, 0, temp);
  device.queue.writeBuffer(velBuf, 0, new Float32Array(N * 2));
  device.queue.writeBuffer(presBuf, 0, new Float32Array(N));
}
reset();

const controls = Object.fromEntries(
  [...document.querySelectorAll('input[type=range]')].map((el) => {
    const out = document.querySelector(`output[for=${el.id}]`);
    const show = () => (out.textContent = el.value);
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

const mouse = { x: -1e6, y: -1e6, heat: 0 };
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointermove', (e) => {
  mouse.x = (e.offsetX / canvas.clientWidth) * W;
  mouse.y = (1 - e.offsetY / canvas.clientHeight) * H;
});
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  mouse.heat = e.button === 2 || e.shiftKey ? -0.05 : 0.05;
});
canvas.addEventListener('pointerup', () => (mouse.heat = 0));

const params = new ArrayBuffer(48);
const paramsU32 = new Uint32Array(params);
const paramsF32 = new Float32Array(params);
const groupsX = Math.ceil(W / 16);
const groupsY = Math.ceil(H / 16);

function frame() {
  paramsU32[0] = W;
  paramsU32[1] = H;
  paramsF32.set(
    [1.0, +controls.buoyancy.value, +controls.viscosity.value, +controls.diffusivity.value, mouse.x, mouse.y, mouse.heat, 8],
    2,
  );
  device.queue.writeBuffer(paramBuf, 0, params);

  const enc = device.createCommandEncoder();
  for (let s = 0; !paused && s < +controls.substeps.value; s++) {
    let pass = enc.beginComputePass();
    pass.setBindGroup(0, simBindGroup);
    pass.setPipeline(advect);
    pass.dispatchWorkgroups(groupsX, groupsY);
    pass.end();
    enc.copyBufferToBuffer(velOutBuf, 0, velBuf, 0, N * 8);
    enc.copyBufferToBuffer(tempOutBuf, 0, tempBuf, 0, N * 4);

    pass = enc.beginComputePass();
    pass.setBindGroup(0, simBindGroup);
    pass.setPipeline(divergence);
    pass.dispatchWorkgroups(groupsX, groupsY);
    for (let k = 0; k < +controls.iterations.value; k++) {
      pass.setPipeline(relaxRed);
      pass.dispatchWorkgroups(groupsX, groupsY);
      pass.setPipeline(relaxBlack);
      pass.dispatchWorkgroups(groupsX, groupsY);
    }
    pass.setPipeline(project);
    pass.dispatchWorkgroups(groupsX, groupsY);
    pass.end();
  }

  const rpass = enc.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
  });
  rpass.setPipeline(renderPipeline);
  rpass.setBindGroup(0, renderBindGroup);
  rpass.draw(3);
  rpass.end();
  device.queue.submit([enc.finish()]);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
