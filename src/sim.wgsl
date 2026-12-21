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

// Solves c0 * p - c1 * laplacian(p) = f with (c0, c1) = coef[kind]; kind 0 = pressure, 1 = temperature, 2 = velocity.
// One dispatch row per kind, starting at baseKind, so temperature and velocity share their passes.
struct Solve {
  w: u32,
  h: u32,
  baseKind: u32,
  coef: array<vec4f, 3>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> velX: array<f32>;
@group(0) @binding(2) var<storage, read_write> velY: array<f32>;
@group(0) @binding(3) var<storage, read_write> temp: array<f32>;
@group(0) @binding(5) var<storage, read_write> rhsX: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhsY: array<f32>;
@group(0) @binding(7) var<storage, read_write> rhsT: array<f32>;

@group(0) @binding(20) var<uniform> S: Solve;
@group(0) @binding(25) var<storage, read_write> spec: array<vec2f>;

fn at(x: i32, y: i32, w: u32, h: u32) -> u32 {
  let wi = i32(w);
  return u32(((x % wi) + wi) % wi + clamp(y, 0, i32(h) - 1) * wi);
}

fn velAt(x: i32, y: i32) -> vec2f {
  if (y <= 0 || y >= i32(P.h) - 1) { return vec2f(0.0); }
  let i = at(x, y, P.w, P.h);
  return vec2f(velX[i], velY[i]);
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

const KIND_PRESSURE = 0u;
const KIND_TEMPERATURE = 1u;
const KIND_VELOCITY = 2u;

// Grid width, set at pipeline creation; workgroup memory is 12 * LINE bytes for the FFT and 10 * LINE for the column solve.
override LINE: u32 = 1024u;
var<workgroup> fftLine: array<vec2f, LINE>;
var<workgroup> twiddle: array<vec2f, LINE / 2u>;

// One workgroup per row: radix-2 FFT along x in workgroup memory. Velocity goes through as one complex field u + iv.
@compute @workgroup_size(256)
fn fftRows(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let kind = S.baseKind + wid.y;
  let n = S.w;
  let row = wid.x * n;
  let y = i32(wid.x);
  let shift = countLeadingZeros(n) + 1u;
  for (var e = li; e < n; e += 256u) {
    let x = i32(e);
    let i = row + e;
    var v = vec2f(0.0);
    if (kind == KIND_PRESSURE) {
      v.x = 0.5 * (velX[at(x + 1, y, S.w, S.h)] - velX[at(x - 1, y, S.w, S.h)] + velY[at(x, y + 1, S.w, S.h)] - velY[at(x, y - 1, S.w, S.h)]);
    } else if (kind == KIND_TEMPERATURE) {
      v.x = rhsT[i];
    } else {
      v = vec2f(rhsX[i], rhsY[i]);
    }
    fftLine[reverseBits(e) >> shift] = v;
    if (e < n / 2u) {
      let a = -6.28318531 * f32(e) / f32(n);
      twiddle[e] = vec2f(cos(a), sin(a));
    }
  }
  workgroupBarrier();
  for (var len = 2u; len <= n; len *= 2u) {
    let span = len / 2u;
    for (var b = li; b < n / 2u; b += 256u) {
      let i0 = (b / span) * len + b % span;
      let t = twiddle[(b % span) * (n / len)];
      let q = fftLine[i0 + span];
      let v = vec2f(q.x * t.x - q.y * t.y, q.x * t.y + q.y * t.x);
      let u = fftLine[i0];
      fftLine[i0] = u + v;
      fftLine[i0 + span] = u - v;
    }
    workgroupBarrier();
  }
  let base = select(0u, S.w * S.h, kind == KIND_VELOCITY);
  for (var e = li; e < n; e += 256u) {
    if (kind == KIND_VELOCITY || e <= n / 2u) { spec[base + row + e] = fftLine[e]; }
  }
}

var<workgroup> pa: array<f32, LINE / 2u>;
var<workgroup> pb: array<f32, LINE / 2u>;
var<workgroup> pc: array<f32, LINE / 2u>;
var<workgroup> pd: array<vec2f, LINE / 2u>;

// One workgroup per x-frequency: exact tridiagonal solve along y by parallel cyclic reduction (up to 4 rows per thread).
@compute @workgroup_size(256)
fn solveColumns(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let kind = S.baseKind + wid.y;
  let k = wid.x;
  // Real fields only need k <= W/2; the rest of the spectrum is the conjugate mirror.
  if (kind != KIND_VELOCITY && k > S.w / 2u) { return; }
  let n = S.h;
  let c0 = S.coef[kind].x;
  let c1 = S.coef[kind].y;
  let base = select(0u, S.w * S.h, kind == KIND_VELOCITY);
  let s = sin(3.14159265 * f32(k) / f32(S.w));
  let eig = -4.0 * s * s;
  for (var j = li; j < n; j += 256u) {
    let edge = j == 0u || j == n - 1u;
    var a = select(0.0, -c1, j > 0u);
    var c = select(0.0, -c1, j < n - 1u);
    var b = c0 - c1 * eig + c1 * select(2.0, 1.0, edge);
    var d = spec[base + j * S.w + k];
    // Plates are fixed-value rows; pressure is Neumann everywhere, so its mean (k = 0) is pinned at row 0.
    if ((edge && kind != KIND_PRESSURE) || (kind == KIND_PRESSURE && k == 0u && j == 0u)) {
      a = 0.0;
      b = 1.0;
      c = 0.0;
      if (kind == KIND_PRESSURE) { d = vec2f(0.0); }
    }
    pa[j] = a;
    pb[j] = b;
    pc[j] = c;
    pd[j] = d;
  }
  workgroupBarrier();
  for (var dist = 1u; dist < n; dist *= 2u) {
    var na: array<f32, 4>;
    var nb: array<f32, 4>;
    var nc: array<f32, 4>;
    var nd: array<vec2f, 4>;
    for (var r = 0u; r < 4u; r++) {
      let j = li + r * 256u;
      if (j >= n) { break; }
      na[r] = 0.0;
      nb[r] = pb[j];
      nc[r] = 0.0;
      nd[r] = pd[j];
      if (j >= dist) {
        let k1 = pa[j] / pb[j - dist];
        na[r] = -pa[j - dist] * k1;
        nb[r] -= pc[j - dist] * k1;
        nd[r] -= pd[j - dist] * k1;
      }
      if (j + dist < n) {
        let k2 = pc[j] / pb[j + dist];
        nc[r] = -pc[j + dist] * k2;
        nb[r] -= pa[j + dist] * k2;
        nd[r] -= pd[j + dist] * k2;
      }
    }
    workgroupBarrier();
    for (var r = 0u; r < 4u; r++) {
      let j = li + r * 256u;
      if (j >= n) { break; }
      pa[j] = na[r];
      pb[j] = nb[r];
      pc[j] = nc[r];
      pd[j] = nd[r];
    }
    workgroupBarrier();
  }
  if (kind != KIND_PRESSURE) {
    for (var j = li; j < n; j += 256u) {
      spec[base + j * S.w + k] = pd[j] / pb[j];
    }
    return;
  }
  for (var j = li; j < n; j += 256u) {
    pd[j] /= pb[j];
  }
  workgroupBarrier();
  // Pressure writes its gradient instead, packed as gx + i*gy (both real fields), at k and its mirror W - k.
  let sx = sin(6.28318531 * f32(k) / f32(S.w));
  for (var j = li; j < n; j += 256u) {
    let gx = vec2f(-sx * pd[j].y, sx * pd[j].x);
    let gy = 0.5 * (pd[min(j + 1u, n - 1u)] - pd[max(j, 1u) - 1u]);
    spec[j * S.w + k] = vec2f(gx.x - gy.y, gx.y + gy.x);
    if (k > 0u && k < S.w / 2u) {
      spec[j * S.w + S.w - k] = vec2f(gx.x + gy.y, gy.x - gx.y);
    }
  }
}

@compute @workgroup_size(256)
fn ifftRows(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let kind = S.baseKind + wid.y;
  let n = S.w;
  if (kind == KIND_PRESSURE && (wid.x == 0u || wid.x == S.h - 1u)) { return; }
  let row = wid.x * n;
  let base = select(0u, S.w * S.h, kind == KIND_VELOCITY);
  let shift = countLeadingZeros(n) + 1u;
  for (var e = li; e < n; e += 256u) {
    var v = spec[base + row + e];
    if (kind == KIND_TEMPERATURE && e > n / 2u) {
      v = spec[row + n - e] * vec2f(1.0, -1.0);
    }
    fftLine[reverseBits(e) >> shift] = v;
    if (e < n / 2u) {
      let a = 6.28318531 * f32(e) / f32(n);
      twiddle[e] = vec2f(cos(a), sin(a));
    }
  }
  workgroupBarrier();
  for (var len = 2u; len <= n; len *= 2u) {
    let span = len / 2u;
    for (var b = li; b < n / 2u; b += 256u) {
      let i0 = (b / span) * len + b % span;
      let t = twiddle[(b % span) * (n / len)];
      let q = fftLine[i0 + span];
      let v = vec2f(q.x * t.x - q.y * t.y, q.x * t.y + q.y * t.x);
      let u = fftLine[i0];
      fftLine[i0] = u + v;
      fftLine[i0 + span] = u - v;
    }
    workgroupBarrier();
  }
  for (var e = li; e < n; e += 256u) {
    let i = row + e;
    let v = fftLine[e] / f32(n);
    if (kind == KIND_PRESSURE) {
      velX[i] -= v.x;
      velY[i] -= v.y;
    } else if (kind == KIND_TEMPERATURE) {
      temp[i] = v.x;
    } else {
      velX[i] = v.x;
      velY[i] = v.y;
    }
  }
}
