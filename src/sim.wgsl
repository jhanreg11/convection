struct Params {
  w: u32,
  h: u32,
  buoyancy: f32,
  ramp: f32,
  rampRate: f32,
  sigma: f32,
  amplitude: f32,
  noiseSeed: f32,
  phases: array<vec4f, 2>,
};

// Solves c0 * p - c1 * laplacian(p) = f on one multigrid level.
struct Level {
  w: u32,
  h: u32,
  h2: f32,
  c0: f32,
  c1: f32,
  fixedEdges: u32,
  pair: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> velX: array<f32>;
@group(0) @binding(2) var<storage, read_write> velY: array<f32>;
@group(0) @binding(3) var<storage, read_write> temp: array<f32>;
@group(0) @binding(4) var<storage, read_write> pres: array<f32>;
@group(0) @binding(5) var<storage, read_write> rhsX: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhsY: array<f32>;
@group(0) @binding(7) var<storage, read_write> rhsT: array<f32>;

@group(0) @binding(10) var<uniform> L: Level;
@group(0) @binding(11) var<storage, read_write> p: array<f32>;
@group(0) @binding(12) var<storage, read_write> f: array<f32>;
@group(0) @binding(13) var<storage, read_write> pc: array<f32>;
@group(0) @binding(14) var<storage, read_write> fc: array<f32>;
// Second component for the paired velocity solve; the pressure solve binds velX and velY here for the divergence.
@group(0) @binding(15) var<storage, read_write> p2: array<f32>;
@group(0) @binding(16) var<storage, read_write> f2: array<f32>;
@group(0) @binding(17) var<storage, read_write> pc2: array<f32>;
@group(0) @binding(18) var<storage, read_write> fc2: array<f32>;

fn at(x: i32, y: i32, w: u32, h: u32) -> u32 {
  let wi = i32(w);
  return u32(((x % wi) + wi) % wi + clamp(y, 0, i32(h) - 1) * wi);
}

// Velocity is stored unprojected; the pressure gradient from the last solve is subtracted on read.
fn velAt(x: i32, y: i32) -> vec2f {
  if (y <= 0 || y >= i32(P.h) - 1) { return vec2f(0.0); }
  let grad = vec2f(
    pres[at(x + 1, y, P.w, P.h)] - pres[at(x - 1, y, P.w, P.h)],
    pres[at(x, y + 1, P.w, P.h)] - pres[at(x, y - 1, P.w, P.h)],
  );
  let i = at(x, y, P.w, P.h);
  return vec2f(velX[i], velY[i]) - 0.5 * grad;
}

fn sampleVel(q: vec2f) -> vec2f {
  let b = floor(q);
  let t = q - b;
  let x = i32(b.x);
  let y = i32(b.y);
  let a0 = mix(velAt(x, y), velAt(x + 1, y), t.x);
  let a1 = mix(velAt(x, y + 1), velAt(x + 1, y + 1), t.x);
  return mix(a0, a1, t.y);
}

fn sampleTemp(q: vec2f) -> f32 {
  let b = floor(q);
  let t = q - b;
  let x = i32(b.x);
  let y = i32(b.y);
  let a0 = mix(temp[at(x, y, P.w, P.h)], temp[at(x + 1, y, P.w, P.h)], t.x);
  let a1 = mix(temp[at(x, y + 1, P.w, P.h)], temp[at(x + 1, y + 1, P.w, P.h)], t.x);
  return mix(a0, a1, t.y);
}

@compute @workgroup_size(16, 16)
fn advect(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let i = at(x, y, P.w, P.h);

  if (y == 0 || y == i32(P.h) - 1) {
    rhsX[i] = 0.0;
    rhsY[i] = 0.0;
    rhsT[i] = select(0.0, 1.0, y == 0);
    return;
  }

  let back = vec2f(f32(x), f32(y)) - velAt(x, y);
  let u = sampleVel(back) + vec2f(0.0, P.buoyancy * (temp[i] - 0.5));
  rhsX[i] = u.x;
  rhsY[i] = u.y;
  rhsT[i] = clamp(sampleTemp(back), 0.0, 1.0);
}

fn whiteNoise(x: i32, y: i32) -> f32 {
  var h = at(x, y, P.w, P.h) * 747796405u + u32(P.noiseSeed) * 2891336453u + 1u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  return f32(h) / 4294967295.0 - 0.5;
}

fn gaussian(d: i32) -> f32 {
  let u = f32(d) / P.sigma;
  return exp(-0.5 * u * u);
}

// Start noise: +-1% white noise, Gaussian blurred (x pass into rhsX, y pass into rhsT), rescaled to keep its strength.
@compute @workgroup_size(16, 16)
fn noiseBlurX(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let r = i32(ceil(3.0 * P.sigma));
  var v = 0.0;
  var total = 0.0;
  for (var d = -r; d <= r; d++) {
    v += gaussian(d) * whiteNoise(i32(g.x) + d, i32(g.y));
    total += gaussian(d);
  }
  rhsX[g.y * P.w + g.x] = 0.02 * 2.0 * P.sigma * sqrt(3.14159265) * v / total;
}

@compute @workgroup_size(16, 16)
fn noiseBlurY(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let r = i32(ceil(3.0 * P.sigma));
  var v = 0.0;
  var total = 0.0;
  for (var d = -r; d <= r; d++) {
    v += gaussian(d) * rhsX[at(i32(g.x), i32(g.y) + d, P.w, P.h)];
    total += gaussian(d);
  }
  rhsT[g.y * P.w + g.x] = v / total;
}

// Intro: wavy hot/cold boundary grown by ramp, plus a divergence-free flow moving it at rampRate per step.
// rhsT holds the blurred start noise until the physics begins.
@compute @workgroup_size(16, 16)
fn introFill(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.w || g.y >= P.h) { return; }
  let x = f32(g.x);
  let y = f32(g.y);
  let i = g.y * P.w + g.x;
  let pi = 3.14159265;
  var wave = 0.0;
  var flowX = 0.0;
  for (var j = 0u; j < 5u; j++) {
    let k = 2.0 * pi * f32(j + 2u) / f32(P.w);
    let a = k * x + P.phases[j / 4u][j % 4u];
    wave += sin(a);
    flowX += cos(a) / k;
  }
  let z = clamp((0.5 * f32(P.h) + P.ramp * P.amplitude * wave - y) / P.sigma, -8.0, 8.0);
  temp[i] = 0.5 * (1.0 + tanh(0.7978845608 * (z + 0.044715 * z * z * z))) + rhsT[i];

  let wall = g.y == 0u || g.y == P.h - 1u;
  let speed = P.rampRate * P.amplitude;
  let s = pi / f32(P.h - 1u);
  velX[i] = select(speed * s * cos(s * y) * flowX, 0.0, wall);
  velY[i] = select(speed * sin(s * y) * wave, 0.0, wall);
}

fn isFixed(y: i32) -> bool {
  return L.fixedEdges != 0u && (y == 0 || y == i32(L.h) - 1);
}

const TILE = 16;
const HALO = 5;
const SPAN = 26;
const CELLS = 676u;
var<workgroup> tp: array<f32, 676>;
var<workgroup> tq: array<f32, 676>;
var<workgroup> tf: array<f32, 676>;
var<workgroup> tg: array<f32, 676>;

const MODE_PLAIN = 0u;
const MODE_INIT = 1u;
const MODE_DIVERGENCE = 2u;
const MODE_PROLONG = 3u;

// Loads a 16x16 tile plus a 5-cell halo, runs 2 red-black Gauss-Seidel sweeps in workgroup memory
// (4 half-sweeps, so the tile itself comes out exactly as a global sweep would), then writes it back.
fn smoothTile(wid: vec3u, li: u32, mode: u32, restrictAfter: bool) {
  let ox = i32(wid.x) * TILE - HALO;
  let oy = i32(wid.y) * TILE - HALO;
  let h = i32(L.h);
  let pair = L.pair != 0u;
  let cw = L.w / 2u;
  let ch = L.h / 2u;

  for (var c = li; c < CELLS; c += 256u) {
    let gx = ox + i32(c % u32(SPAN));
    let gy = oy + i32(c / u32(SPAN));
    if (gy < 0 || gy >= h) { continue; }
    let gi = at(gx, gy, L.w, L.h);
    var fv = f[gi];
    var gv = 0.0;
    var pv = p[gi];
    var qv = 0.0;
    if (mode == MODE_DIVERGENCE) {
      fv = 0.5 * (p2[at(gx + 1, gy, L.w, L.h)] - p2[at(gx - 1, gy, L.w, L.h)] + f2[at(gx, gy + 1, L.w, L.h)] - f2[at(gx, gy - 1, L.w, L.h)]);
    }
    if (pair) {
      gv = f2[gi];
      qv = p2[gi];
    }
    if (mode == MODE_INIT) {
      pv = fv;
      qv = gv;
    }
    if (mode == MODE_PROLONG && !isFixed(gy)) {
      let cpos = (vec2f(f32(gx), f32(gy)) + 0.5) * 0.5 - 0.5;
      let b = floor(cpos);
      let t = cpos - b;
      let x0 = i32(b.x);
      let y0 = i32(b.y);
      let i00 = at(x0, y0, cw, ch);
      let i10 = at(x0 + 1, y0, cw, ch);
      let i01 = at(x0, y0 + 1, cw, ch);
      let i11 = at(x0 + 1, y0 + 1, cw, ch);
      pv += mix(mix(pc[i00], pc[i10], t.x), mix(pc[i01], pc[i11], t.x), t.y);
      if (pair) { qv += mix(mix(pc2[i00], pc2[i10], t.x), mix(pc2[i01], pc2[i11], t.x), t.y); }
    }
    tp[c] = pv;
    tq[c] = qv;
    tf[c] = fv;
    tg[c] = gv;
  }
  workgroupBarrier();

  for (var sweep = 0; sweep < 4; sweep++) {
    for (var c = li; c < CELLS; c += 256u) {
      let lx = i32(c % u32(SPAN));
      let ly = i32(c / u32(SPAN));
      let gx = ox + lx;
      let gy = oy + ly;
      if (lx == 0 || lx == SPAN - 1 || ly == 0 || ly == SPAN - 1) { continue; }
      if (gy < 0 || gy >= h || isFixed(gy) || ((gx + gy) & 1) != (sweep & 1)) { continue; }
      var sp = tp[c - 1u] + tp[c + 1u];
      var sq = tq[c - 1u] + tq[c + 1u];
      var n = 2.0;
      if (gy > 0) { sp += tp[c - u32(SPAN)]; sq += tq[c - u32(SPAN)]; n += 1.0; }
      if (gy < h - 1) { sp += tp[c + u32(SPAN)]; sq += tq[c + u32(SPAN)]; n += 1.0; }
      let denom = L.c0 + L.c1 * n / L.h2;
      tp[c] = (tf[c] + L.c1 * sp / L.h2) / denom;
      tq[c] = (tg[c] + L.c1 * sq / L.h2) / denom;
    }
    workgroupBarrier();
  }

  for (var c = li; c < CELLS; c += 256u) {
    let lx = i32(c % u32(SPAN));
    let ly = i32(c / u32(SPAN));
    let gx = ox + lx;
    let gy = oy + ly;
    if (lx < HALO || lx >= HALO + TILE || ly < HALO || ly >= HALO + TILE || gx >= i32(L.w) || gy >= h) { continue; }
    let gi = at(gx, gy, L.w, L.h);
    p[gi] = tp[c];
    if (mode == MODE_DIVERGENCE) { f[gi] = tf[c]; }
    if (pair) { p2[gi] = tq[c]; }
  }

  if (restrictAfter && li < 64u) {
    let ccx = wid.x * 8u + li % 8u;
    let ccy = wid.y * 8u + li / 8u;
    if (ccx < cw && ccy < ch) {
      var r = 0.0;
      var r2 = 0.0;
      for (var k = 0u; k < 4u; k++) {
        let lx = HALO + 2 * i32(li % 8u) + i32(k & 1u);
        let ly = HALO + 2 * i32(li / 8u) + i32(k >> 1u);
        let gy = oy + ly;
        if (isFixed(gy)) { continue; }
        let c = u32(ly * SPAN + lx);
        var sp = tp[c - 1u] + tp[c + 1u];
        var sq = tq[c - 1u] + tq[c + 1u];
        var n = 2.0;
        if (gy > 0) { sp += tp[c - u32(SPAN)]; sq += tq[c - u32(SPAN)]; n += 1.0; }
        if (gy < h - 1) { sp += tp[c + u32(SPAN)]; sq += tq[c + u32(SPAN)]; n += 1.0; }
        r += tf[c] - (L.c0 * tp[c] - L.c1 * (sp - n * tp[c]) / L.h2);
        r2 += tg[c] - (L.c0 * tq[c] - L.c1 * (sq - n * tq[c]) / L.h2);
      }
      let ci = ccy * cw + ccx;
      fc[ci] = 0.25 * r;
      pc[ci] = 0.0;
      if (pair) {
        fc2[ci] = 0.25 * r2;
        pc2[ci] = 0.0;
      }
    }
  }
}

@compute @workgroup_size(256)
fn smoothOnly(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) { smoothTile(wid, li, MODE_PLAIN, false); }

@compute @workgroup_size(256)
fn smoothOnlyInit(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) { smoothTile(wid, li, MODE_INIT, false); }

@compute @workgroup_size(256)
fn smoothDown(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) { smoothTile(wid, li, MODE_PLAIN, true); }

@compute @workgroup_size(256)
fn smoothDownInit(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) { smoothTile(wid, li, MODE_INIT, true); }

@compute @workgroup_size(256)
fn smoothDownDivergence(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) { smoothTile(wid, li, MODE_DIVERGENCE, true); }

@compute @workgroup_size(256)
fn smoothUp(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) { smoothTile(wid, li, MODE_PROLONG, false); }

var<workgroup> cp: array<f32, 512>;
var<workgroup> cq: array<f32, 512>;
var<workgroup> cf: array<f32, 512>;
var<workgroup> cg: array<f32, 512>;

// The coarsest level (<= 512 cells) is solved with SOR in workgroup memory in a single dispatch.
@compute @workgroup_size(256)
fn coarseSolve(@builtin(local_invocation_index) li: u32) {
  let n = L.w * L.h;
  let pair = L.pair != 0u;
  for (var c = li; c < n; c += 256u) {
    cp[c] = p[c];
    cf[c] = f[c];
    if (pair) {
      cq[c] = p2[c];
      cg[c] = f2[c];
    }
  }
  workgroupBarrier();
  for (var k = 0u; k < 160u; k++) {
    for (var c = li; c < n; c += 256u) {
      let x = c % L.w;
      let y = c / L.w;
      if (((x + y + k) & 1u) != 0u || isFixed(i32(y))) { continue; }
      let left = y * L.w + (x + L.w - 1u) % L.w;
      let right = y * L.w + (x + 1u) % L.w;
      var sp = cp[left] + cp[right];
      var sq = cq[left] + cq[right];
      var m = 2.0;
      if (y > 0u) { sp += cp[c - L.w]; sq += cq[c - L.w]; m += 1.0; }
      if (y < L.h - 1u) { sp += cp[c + L.w]; sq += cq[c + L.w]; m += 1.0; }
      let denom = L.c0 + L.c1 * m / L.h2;
      cp[c] = mix(cp[c], (cf[c] + L.c1 * sp / L.h2) / denom, 1.6);
      if (pair) { cq[c] = mix(cq[c], (cg[c] + L.c1 * sq / L.h2) / denom, 1.6); }
    }
    workgroupBarrier();
  }
  for (var c = li; c < n; c += 256u) {
    p[c] = cp[c];
    if (pair) { p2[c] = cq[c]; }
  }
}
