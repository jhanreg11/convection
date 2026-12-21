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

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), P.w - 1u);
  let y = P.h - 1u - min(u32(pos.y), P.h - 1u);
  let t = clamp(temp[y * P.w + x], 0.0, 1.0);
  return vec4f(vec3f(1.0 - t), 1.0);
}
