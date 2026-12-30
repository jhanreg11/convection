struct Params {
  w: u32,
  h: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> temp: array<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

// Grid cells per canvas pixel, set at pipeline creation.
override SCALE: f32 = 1.0;

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = vec2f(f32(P.w), f32(P.h));
  let height = 1.0 - pos.y * SCALE / size.y;
  let qx = pos.x * SCALE - 0.5 + size.x;
  let x0 = u32(qx) % P.w;
  let x1 = (x0 + 1u) % P.w;
  var color = vec3f(0.0);
  // Red, green and blue read slightly different heights, which leaves thin color fringes on the edges.
  for (var c = 0u; c < 3u; c++) {
    let h = height + 0.005 * (1.0 - f32(c));
    let qy = clamp(h * size.y - 0.5, 0.0, size.y - 1.0);
    let y0 = u32(qy);
    let y1 = min(y0 + 1u, P.h - 1u);
    let t = mix(mix(temp[y0 * P.w + x0], temp[y0 * P.w + x1], fract(qx)), mix(temp[y1 * P.w + x0], temp[y1 * P.w + x1], fract(qx)), fract(qy));
    color[c] = 1.0 - t;
  }
  return vec4f(color, 1.0);
}
