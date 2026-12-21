struct Params {
  w: u32,
  h: u32,
  dt: f32,
  buoyancy: f32,
  viscosity: f32,
  diffusivity: f32,
  mouseX: f32,
  mouseY: f32,
  mouseHeat: f32,
  mouseRadius: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> vel: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> velOut: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> temp: array<f32>;
@group(0) @binding(4) var<storage, read_write> tempOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> pres: array<f32>;
@group(0) @binding(6) var<storage, read_write> div: array<f32>;

// Periodic in x, clamped in y (walls at y = 0 and y = h - 1).
fn id(x: i32, y: i32) -> u32 {
  let w = i32(P.w);
  return u32(((x % w) + w) % w + clamp(y, 0, i32(P.h) - 1) * w);
}

fn sampleVel(p: vec2f) -> vec2f {
  let f = floor(p);
  let t = p - f;
  let x = i32(f.x);
  let y = i32(f.y);
  let a = mix(vel[id(x, y)], vel[id(x + 1, y)], t.x);
  let b = mix(vel[id(x, y + 1)], vel[id(x + 1, y + 1)], t.x);
  return mix(a, b, t.y);
}

fn sampleTemp(p: vec2f) -> f32 {
  let f = floor(p);
  let t = p - f;
  let x = i32(f.x);
  let y = i32(f.y);
  let a = mix(temp[id(x, y)], temp[id(x + 1, y)], t.x);
  let b = mix(temp[id(x, y + 1)], temp[id(x + 1, y + 1)], t.x);
  return mix(a, b, t.y);
}

@compute @workgroup_size(16, 16)
fn advect(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let i = id(x, y);

  if (y == 0 || y == i32(P.h) - 1) {
    velOut[i] = vec2f(0.0);
    tempOut[i] = select(0.0, 1.0, y == 0);
    return;
  }

  let v = vel[i];
  let T = temp[i];
  let back = vec2f(f32(x), f32(y)) - P.dt * v;
  let lapV = vel[id(x + 1, y)] + vel[id(x - 1, y)] + vel[id(x, y + 1)] + vel[id(x, y - 1)] - 4.0 * v;
  let lapT = temp[id(x + 1, y)] + temp[id(x - 1, y)] + temp[id(x, y + 1)] + temp[id(x, y - 1)] - 4.0 * T;

  let nv = sampleVel(back) + P.dt * (P.viscosity * lapV + vec2f(0.0, P.buoyancy * (T - 0.5)));
  let d = vec2f(f32(x), f32(y)) - vec2f(P.mouseX, P.mouseY);
  let brush = P.mouseHeat * P.dt * exp(-dot(d, d) / (P.mouseRadius * P.mouseRadius));
  let nt = sampleTemp(back) + P.dt * P.diffusivity * lapT + brush;

  velOut[i] = nv;
  tempOut[i] = clamp(nt, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn divergence(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  div[id(x, y)] = 0.5 * (vel[id(x + 1, y)].x - vel[id(x - 1, y)].x + vel[id(x, y + 1)].y - vel[id(x, y - 1)].y);
}

fn relax(g: vec3u, parity: i32) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let h = i32(P.h);
  if (y == 0 || y == h - 1 || ((x + y) & 1) != parity) { return; }
  let i = id(x, y);
  var s = pres[id(x + 1, y)] + pres[id(x - 1, y)];
  var n = 2.0;
  if (y > 1) { s += pres[id(x, y - 1)]; n += 1.0; }
  if (y < h - 2) { s += pres[id(x, y + 1)]; n += 1.0; }
  pres[i] = mix(pres[i], (s - div[i]) / n, 1.9);
}

@compute @workgroup_size(16, 16)
fn relaxRed(@builtin(global_invocation_id) g: vec3u) { relax(g, 0); }

@compute @workgroup_size(16, 16)
fn relaxBlack(@builtin(global_invocation_id) g: vec3u) { relax(g, 1); }

@compute @workgroup_size(16, 16)
fn project(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let h = i32(P.h);
  let i = id(x, y);
  if (y == 0 || y == h - 1) {
    vel[i] = vec2f(0.0);
    return;
  }
  let pd = select(pres[i], pres[id(x, y - 1)], y > 1);
  let pu = select(pres[i], pres[id(x, y + 1)], y < h - 2);
  vel[i] -= 0.5 * vec2f(pres[id(x + 1, y)] - pres[id(x - 1, y)], pu - pd);
}
