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
@group(0) @binding(26) var<storage, read> twiddleTable: array<vec2f>;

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

// Catmull-Rom: bilinear sampling here would smear thin plumes a little on every step.
fn sampleTemp(q: vec2f) -> f32 {
  let b = floor(q);
  let t = q - b;
  let wx = array<f32, 4>(t.x * (-0.5 + t.x * (1.0 - 0.5 * t.x)), 1.0 + t.x * t.x * (1.5 * t.x - 2.5), t.x * (0.5 + t.x * (2.0 - 1.5 * t.x)), t.x * t.x * (0.5 * t.x - 0.5));
  let wy = array<f32, 4>(t.y * (-0.5 + t.y * (1.0 - 0.5 * t.y)), 1.0 + t.y * t.y * (1.5 * t.y - 2.5), t.y * (0.5 + t.y * (2.0 - 1.5 * t.y)), t.y * t.y * (0.5 * t.y - 0.5));
  var sum = 0.0;
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      sum += wx[i] * wy[j] * temp[at(i32(b.x) + i - 1, i32(b.y) + j - 1, P.w, P.h)];
    }
  }
  return sum;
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
  var t = sampleTemp(back);
  if (S.baseKind == KIND_VELOCITY) {
    t += S.coef[KIND_TEMPERATURE].y * (temp[at(x - 1, y, P.w, P.h)] + temp[at(x + 1, y, P.w, P.h)] + temp[at(x, y - 1, P.w, P.h)] + temp[at(x, y + 1, P.w, P.h)] - 4.0 * temp[i]);
  }
  rhsT[i] = clamp(t, 0.0, 1.0);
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
    let k = 2.0 * pi * f32(4u * j + 9u) / f32(P.w);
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

// Grid width, set at pipeline creation; workgroup memory is 8 * LINE bytes for the FFT.
override LINE: u32 = 1024u;
var<workgroup> fftLine: array<vec2f, LINE>;

// One workgroup per row: radix-4 FFT along x in workgroup memory (one radix-2 stage first when log2 W is odd). Velocity goes through as one complex field u + iv.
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
  }
  workgroupBarrier();
  var span = 1u;
  if ((countTrailingZeros(n) & 1u) == 1u) {
    for (var b = li; b < n / 2u; b += 256u) {
      let u = fftLine[2u * b];
      let q = fftLine[2u * b + 1u];
      fftLine[2u * b] = u + q;
      fftLine[2u * b + 1u] = u - q;
    }
    workgroupBarrier();
    span = 2u;
  }
  for (; span * 4u <= n; span *= 4u) {
    for (var b = li; b < n / 4u; b += 256u) {
      let i = b % span;
      let i0 = (b / span) * span * 4u + i;
      let ta = twiddleTable[i * (n / (2u * span))];
      let tb = twiddleTable[i * (n / (4u * span))];
      let wa = vec2f(ta.x, -ta.y);
      let wb = vec2f(tb.x, -tb.y);
      let wc = vec2f(wb.y, -wb.x);
      let p1 = fftLine[i0 + span];
      let p3 = fftLine[i0 + 3u * span];
      let q1 = vec2f(p1.x * wa.x - p1.y * wa.y, p1.x * wa.y + p1.y * wa.x);
      let q3 = vec2f(p3.x * wa.x - p3.y * wa.y, p3.x * wa.y + p3.y * wa.x);
      let p0 = fftLine[i0];
      let p2 = fftLine[i0 + 2u * span];
      let a0 = p0 + q1;
      let a1 = p0 - q1;
      let a2 = p2 + q3;
      let a3 = p2 - q3;
      let r2 = vec2f(a2.x * wb.x - a2.y * wb.y, a2.x * wb.y + a2.y * wb.x);
      let r3 = vec2f(a3.x * wc.x - a3.y * wc.y, a3.x * wc.y + a3.y * wc.x);
      fftLine[i0] = a0 + r2;
      fftLine[i0 + 2u * span] = a0 - r2;
      fftLine[i0 + span] = a1 + r3;
      fftLine[i0 + 3u * span] = a1 - r3;
    }
    workgroupBarrier();
  }
  let base = select(0u, S.w * S.h, kind == KIND_VELOCITY);
  for (var e = li; e < n; e += 256u) {
    if (kind == KIND_VELOCITY || e <= n / 2u) { spec[base + row + e] = fftLine[e]; }
  }
}

const ROWS_PER_BLOCK = 8u;

// One thread per x-frequency: exact tridiagonal solve along y by the Thomas algorithm.
// The modified upper diagonal is stored in rhsT (temperature) or rhsX, which are free after fftRows.
@compute @workgroup_size(64)
fn solveColumns(@builtin(global_invocation_id) g: vec3u) {
  let kind = S.baseKind + g.y;
  let k = g.x;
  // Real fields only need k <= W/2; the rest of the spectrum is the conjugate mirror.
  if (k >= S.w || (kind != KIND_VELOCITY && k > S.w / 2u)) { return; }
  let n = S.h;
  let w = S.w;
  let c0 = S.coef[kind].x;
  let c1 = S.coef[kind].y;
  let base = select(0u, w * n, kind == KIND_VELOCITY);
  let s = sin(3.14159265 * f32(k) / f32(w));
  let bulk = c0 - c1 * (-4.0 * s * s) + 2.0 * c1;
  var upper = 0.0;
  var carry = vec2f(0.0);
  for (var j0 = 0u; j0 < n; j0 += ROWS_PER_BLOCK) {
    var rhs: array<vec2f, ROWS_PER_BLOCK>;
    for (var r = 0u; r < ROWS_PER_BLOCK; r++) { rhs[r] = spec[base + (j0 + r) * w + k]; }
    for (var r = 0u; r < ROWS_PER_BLOCK; r++) {
      let j = j0 + r;
      let edge = j == 0u || j == n - 1u;
      var a = select(0.0, -c1, j > 0u);
      var c = select(0.0, -c1, j < n - 1u);
      var b = select(bulk, bulk - c1, edge);
      var d = rhs[r];
      // Plates are fixed-value rows; pressure is Neumann everywhere, so its mean (k = 0) is pinned at row 0.
      if ((edge && kind != KIND_PRESSURE) || (kind == KIND_PRESSURE && k == 0u && j == 0u)) {
        a = 0.0;
        b = 1.0;
        c = 0.0;
        if (kind == KIND_PRESSURE) { d = vec2f(0.0); }
      }
      let inverseDenominator = 1.0 / (b - a * upper);
      upper = c * inverseDenominator;
      carry = (d - a * carry) * inverseDenominator;
      spec[base + j * w + k] = carry;
      if (kind == KIND_TEMPERATURE) { rhsT[j * w + k] = upper; } else { rhsX[j * w + k] = upper; }
    }
  }
  // Back substitution; pressure writes its gradient instead, packed as gx + i*gy (both real fields), at k and its mirror W - k.
  let sx = sin(6.28318531 * f32(k) / f32(w));
  var next = vec2f(0.0);
  var afterNext = vec2f(0.0);
  for (var j1 = n; j1 > 0u; j1 -= ROWS_PER_BLOCK) {
    let j0 = j1 - ROWS_PER_BLOCK;
    var rhs: array<vec2f, ROWS_PER_BLOCK>;
    var coefficient: array<f32, ROWS_PER_BLOCK>;
    for (var r = 0u; r < ROWS_PER_BLOCK; r++) {
      rhs[r] = spec[base + (j0 + r) * w + k];
      if (kind == KIND_TEMPERATURE) { coefficient[r] = rhsT[(j0 + r) * w + k]; } else { coefficient[r] = rhsX[(j0 + r) * w + k]; }
    }
    for (var q = 0u; q < ROWS_PER_BLOCK; q++) {
      let r = ROWS_PER_BLOCK - 1u - q;
      let j = j0 + r;
      let x = rhs[r] - coefficient[r] * next;
      if (kind != KIND_PRESSURE) {
        spec[base + j * w + k] = x;
      } else if (j + 1u < n) {
        // Gradient of row j + 1, now that x at rows j, j + 1 and j + 2 is known.
        let upperNeighbour = select(afterNext, next, j + 2u >= n);
        let gx = vec2f(-sx * next.y, sx * next.x);
        let gy = 0.5 * (upperNeighbour - x);
        spec[(j + 1u) * w + k] = vec2f(gx.x - gy.y, gx.y + gy.x);
        if (k > 0u && k < w / 2u) {
          spec[(j + 1u) * w + w - k] = vec2f(gx.x + gy.y, gy.x - gx.y);
        }
      }
      afterNext = next;
      next = x;
    }
  }
  if (kind == KIND_PRESSURE) {
    let gx = vec2f(-sx * next.y, sx * next.x);
    let gy = 0.5 * (afterNext - next);
    spec[k] = vec2f(gx.x - gy.y, gx.y + gy.x);
    if (k > 0u && k < w / 2u) {
      spec[w - k] = vec2f(gx.x + gy.y, gy.x - gx.y);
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
  }
  workgroupBarrier();
  var span = 1u;
  if ((countTrailingZeros(n) & 1u) == 1u) {
    for (var b = li; b < n / 2u; b += 256u) {
      let u = fftLine[2u * b];
      let q = fftLine[2u * b + 1u];
      fftLine[2u * b] = u + q;
      fftLine[2u * b + 1u] = u - q;
    }
    workgroupBarrier();
    span = 2u;
  }
  for (; span * 4u <= n; span *= 4u) {
    for (var b = li; b < n / 4u; b += 256u) {
      let i = b % span;
      let i0 = (b / span) * span * 4u + i;
      let wa = twiddleTable[i * (n / (2u * span))];
      let wb = twiddleTable[i * (n / (4u * span))];
      let wc = vec2f(-wb.y, wb.x);
      let p1 = fftLine[i0 + span];
      let p3 = fftLine[i0 + 3u * span];
      let q1 = vec2f(p1.x * wa.x - p1.y * wa.y, p1.x * wa.y + p1.y * wa.x);
      let q3 = vec2f(p3.x * wa.x - p3.y * wa.y, p3.x * wa.y + p3.y * wa.x);
      let p0 = fftLine[i0];
      let p2 = fftLine[i0 + 2u * span];
      let a0 = p0 + q1;
      let a1 = p0 - q1;
      let a2 = p2 + q3;
      let a3 = p2 - q3;
      let r2 = vec2f(a2.x * wb.x - a2.y * wb.y, a2.x * wb.y + a2.y * wb.x);
      let r3 = vec2f(a3.x * wc.x - a3.y * wc.y, a3.x * wc.y + a3.y * wc.x);
      fftLine[i0] = a0 + r2;
      fftLine[i0 + 2u * span] = a0 - r2;
      fftLine[i0 + span] = a1 + r3;
      fftLine[i0 + 3u * span] = a1 - r3;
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
      if (S.baseKind == KIND_VELOCITY) { temp[i] = rhsT[i]; }
    }
  }
}
