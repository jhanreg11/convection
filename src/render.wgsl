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
@group(0) @binding(1) var<storage, read> temp: array<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

// Polynomial fit of matplotlib's "inferno" colormap.
fn inferno(t: f32) -> vec3f {
  let c0 = vec3f(0.00021894, 0.00165100, -0.01948090);
  let c1 = vec3f(0.10651342, 0.56395644, 3.93271239);
  let c2 = vec3f(11.60249308, -3.97285397, -15.94239411);
  let c3 = vec3f(-41.70399613, 17.43639888, 44.35414520);
  let c4 = vec3f(77.16293570, -33.40235894, -81.80730926);
  let c5 = vec3f(-71.31942824, 32.62606426, 73.20951986);
  let c6 = vec3f(25.13112622, -12.24266895, -23.07032500);
  return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), P.w - 1u);
  let y = P.h - 1u - min(u32(pos.y), P.h - 1u);
  let t = clamp(temp[y * P.w + x], 0.0, 1.0);
  return vec4f(clamp(inferno(t), vec3f(0.0), vec3f(1.0)), 1.0);
}
