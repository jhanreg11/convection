"""Frozen evaluator for the 4096-wide 60 FPS hillclimb.

Runs the simulation in a private headless Chrome (WebGPU on the discrete GPU) once per seed, and writes metrics.json.
Frame rate is measured over tank time [2, 8); fidelity statistics are sampled every 0.5 tank time over [10, 20].
Do not change this file during the hillclimb: it defines the metric.
"""

import argparse
import fcntl
import functools
import http.server
import json
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless_chrome import HeadlessChrome  # noqa: E402

MAIN_PROJECT_ROOT = "/home/jacob-hanson-regalado/Desktop/convection"
GPU_LOCK_PATH = os.path.join(MAIN_PROJECT_ROOT, ".gpu_benchmark.lock")
DEFAULT_REFERENCE_PATH = os.path.join(MAIN_PROJECT_ROOT, "results", "reference_fidelity.json")

# Guardrail tolerances, relative to the reference run (see plans/hillclimb/plan.md).
NUSSELT_TOLERANCE = 0.10
PLUME_WAVENUMBER_TOLERANCE = 0.10
# Share of temperature variance at x-wavenumbers k in [16, 64) (wavelengths of 64-256 cells at 4096), the finest band with real variance here.
FINE_BAND_TOLERANCE = 0.25
DIVERGENCE_RATIO_MAXIMUM = 1e-3
SIM_TIME_PER_FRAME_MINIMUM = 0.0095

MEASUREMENT_SCRIPT = r"""
(async (config) => {
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const loadStart = performance.now();
  while (!window.__sim) {
    if (performance.now() - loadStart > 60000) throw new Error('simulation did not start: ' + (document.querySelector('#status')?.textContent || ''));
    await sleep(100);
  }
  const sim = window.__sim;
  const W = sim.W, H = sim.H, cells = H - 1;

  // Frame rate over tank time [fpsStart, fpsEnd), from the simulation's own frame completion stamps.
  while (sim.simTime < config.fpsStart) await sleep(20);
  const firstFrame = sim.frameStamps.length, simTimeAtStart = sim.simTime;
  while (sim.simTime < config.fpsEnd) await sleep(20);
  const lastFrame = sim.frameStamps.length - 1, simTimeAtEnd = sim.simTime;
  const stamps = sim.frameStamps.slice(firstFrame, lastFrame + 1);
  const frameIntervals = stamps.slice(1).map((stamp, i) => stamp - stamps[i]);
  const wallSeconds = (stamps[stamps.length - 1] - stamps[0]) / 1000;
  const simTimePerFrame = (simTimeAtEnd - simTimeAtStart) / (lastFrame - firstFrame + 1);

  // Radix-2 complex FFT in place (float64), used for the x-spectra of temperature rows.
  const fft = (re, im) => {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const angle = -2 * Math.PI / len, wr = Math.cos(angle), wi = Math.sin(angle);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
        }
      }
    }
  };
  const rowPower = (temperature, y) => {
    const re = new Float64Array(W), im = new Float64Array(W);
    for (let x = 0; x < W; x++) re[x] = temperature[y * W + x];
    fft(re, im);
    const power = new Float64Array(W / 2 + 1);
    for (let k = 1; k <= W / 2; k++) power[k] = re[k] * re[k] + im[k] * im[k];
    return power;
  };

  const fineScaleRows = [...Array(32)].map((_, j) => Math.round(H * (0.1 + (0.8 * j) / 31)));
  const plumeSpectrum = new Float64Array(65);
  const octavePower = new Float64Array(Math.log2(W));
  let fineVariance = 0, totalVariance = 0, nusseltSum = 0, samples = 0;
  let temperatureMin = Infinity, temperatureMax = -Infinity, nanCount = 0, divergenceRatioMax = 0;
  for (let sampleTime = config.sampleStart; sampleTime <= config.sampleEnd + 1e-9; sampleTime += config.sampleEvery) {
    while (sim.simTime < sampleTime) await sleep(10);
    const fields = await sim.readFields();
    const T = fields.temperature;
    for (let i = 0; i < T.length; i++) {
      const value = T[i];
      if (Number.isNaN(value)) nanCount++;
      else { if (value < temperatureMin) temperatureMin = value; if (value > temperatureMax) temperatureMax = value; }
    }
    let bottom = 0, top = 0;
    for (let x = 0; x < W; x++) {
      bottom += T[x] - T[W + x];
      top += T[(H - 2) * W + x] - T[(H - 1) * W + x];
    }
    nusseltSum += (cells * (bottom + top)) / (2 * W);
    const midPower = rowPower(T, H >> 1);
    for (let k = 1; k <= 64; k++) plumeSpectrum[k] += midPower[k];
    for (const y of fineScaleRows) {
      const power = rowPower(T, y);
      for (let k = 1; k <= W / 2; k++) {
        totalVariance += power[k];
        if (k >= 16 && k < 64) fineVariance += power[k];
        octavePower[Math.floor(Math.log2(k))] += power[k];
      }
    }
    const u = fields.velocityX, v = fields.velocityY, vw = fields.velocityWidth, vh = fields.velocityHeight;
    let divergenceSum = 0, divergenceCount = 0, maxSpeed = 0;
    for (let y = 0; y < vh; y++) {
      for (let x = 0; x < vw; x++) {
        const i = y * vw + x;
        maxSpeed = Math.max(maxSpeed, Math.hypot(u[i], v[i]));
        if (y < 2 || y > vh - 3) continue;
        divergenceSum += Math.abs(0.5 * (u[y * vw + ((x + 1) % vw)] - u[y * vw + ((x + vw - 1) % vw)] + v[i + vw] - v[i - vw]));
        divergenceCount++;
      }
    }
    divergenceRatioMax = Math.max(divergenceRatioMax, divergenceSum / divergenceCount / Math.max(maxSpeed, 1e-12));
    samples++;
  }
  let weighted = 0, total = 0;
  for (let k = 1; k <= 64; k++) { weighted += k * plumeSpectrum[k]; total += plumeSpectrum[k]; }
  const sorted = [...frameIntervals].sort((a, b) => a - b);
  return {
    width: W, height: H,
    framesPerSecond: (frameIntervals.length) / wallSeconds,
    frameTimeP90Milliseconds: sorted[Math.floor(0.9 * (sorted.length - 1))],
    frameTimeMaxMilliseconds: sorted[sorted.length - 1],
    measuredFrames: frameIntervals.length,
    simTimePerFrame,
    nusselt: nusseltSum / samples,
    plumeWavenumber: weighted / total,
    fineScaleFraction: fineVariance / totalVariance,
    // Share of temperature variance in x-wavenumber octaves [2^j, 2^(j+1)); wavelength in cells = W / k.
    octaveVarianceShare: [...octavePower].map((p) => p / totalVariance),
    temperatureMin, temperatureMax, nanCount, divergenceRatioMax, samples,
  };
})(CONFIG)
"""


def serve_directory(directory):
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(QuietHandler, directory=directory)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run_seed(port, seed, args):
    query = f"width={args.width}&seed={seed}&instant&offscreen&rayleigh={args.rayleigh_log10}&prandtl={args.prandtl_log10}&speed={args.speed}"
    config = {"fpsStart": 2, "fpsEnd": 8, "sampleStart": 10, "sampleEnd": 20, "sampleEvery": 0.5}
    chrome = HeadlessChrome()
    try:
        chrome.navigate(f"http://127.0.0.1:{port}/index.html?{query}")
        return chrome.evaluate(MEASUREMENT_SCRIPT.replace("CONFIG", json.dumps(config)), timeout_seconds=3600)
    finally:
        chrome.close()


def summarize(per_seed, key):
    values = [run[key] for run in per_seed]
    return {"mean": statistics.mean(values), "spread": statistics.stdev(values) if len(values) > 1 else 0.0, "values": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getcwd(), help="checkout to serve (a worktree)")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--rayleigh-log10", type=float, default=6.5)
    parser.add_argument("--prandtl-log10", type=float, default=1.5)
    parser.add_argument("--speed", type=float, default=0.01)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--write-reference", action="store_true", help="store this run as the fidelity reference")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    server = serve_directory(os.path.abspath(args.root))
    seeds = [int(s) for s in args.seeds.split(",")]
    per_seed = []
    started = time.time()
    with open(GPU_LOCK_PATH, "w") as lock:
        print(f"waiting for GPU lock {GPU_LOCK_PATH}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        for seed in seeds:
            seed_started = time.time()
            result = run_seed(server.server_address[1], seed, args)
            result["seed"] = seed
            result["wallSeconds"] = time.time() - seed_started
            per_seed.append(result)
            print(json.dumps(result), flush=True)
    server.shutdown()

    keys = ["framesPerSecond", "frameTimeP90Milliseconds", "simTimePerFrame", "nusselt", "plumeWavenumber", "fineScaleFraction", "divergenceRatioMax"]
    metrics = {key: summarize(per_seed, key) for key in keys}
    metrics["temperatureMin"] = min(run["temperatureMin"] for run in per_seed)
    metrics["temperatureMax"] = max(run["temperatureMax"] for run in per_seed)
    metrics["nanCount"] = sum(run["nanCount"] for run in per_seed)
    metrics["grid"] = f"{per_seed[0]['width']}x{per_seed[0]['height']}"
    metrics["settings"] = {"seeds": seeds, "rayleigh_log10": args.rayleigh_log10, "prandtl_log10": args.prandtl_log10, "speed": args.speed}
    metrics["perSeed"] = per_seed
    metrics["evaluatorWallSeconds"] = time.time() - started

    guardrails = {
        "temperature_in_unit_range": metrics["temperatureMin"] >= -1e-4 and metrics["temperatureMax"] <= 1 + 1e-4,
        "no_nan": metrics["nanCount"] == 0,
        "divergence_small": metrics["divergenceRatioMax"]["mean"] <= DIVERGENCE_RATIO_MAXIMUM,
        "simulation_speed_kept": metrics["simTimePerFrame"]["mean"] >= SIM_TIME_PER_FRAME_MINIMUM,
        "grid_is_requested_width": per_seed[0]["width"] == args.width,
    }
    if args.write_reference:
        reference = {key: metrics[key]["mean"] for key in ["nusselt", "plumeWavenumber", "fineScaleFraction"]}
        reference["settings"] = metrics["settings"]
        os.makedirs(os.path.dirname(args.reference), exist_ok=True)
        with open(args.reference, "w") as handle:
            json.dump(reference, handle, indent=1)
    if os.path.exists(args.reference):
        with open(args.reference) as handle:
            reference = json.load(handle)
        if reference.get("settings", {}).get("rayleigh_log10") == args.rayleigh_log10 and reference["settings"].get("seeds") == seeds:
            metrics["reference"] = reference
            guardrails["nusselt_within_10_percent"] = abs(metrics["nusselt"]["mean"] / reference["nusselt"] - 1) <= NUSSELT_TOLERANCE
            guardrails["plume_wavenumber_within_10_percent"] = abs(metrics["plumeWavenumber"]["mean"] / reference["plumeWavenumber"] - 1) <= PLUME_WAVENUMBER_TOLERANCE
            guardrails["fine_band_variance_within_25_percent"] = abs(metrics["fineScaleFraction"]["mean"] / reference["fineScaleFraction"] - 1) <= FINE_BAND_TOLERANCE
    metrics["guardrails"] = guardrails
    metrics["guardrailsOk"] = all(guardrails.values())
    metrics["primaryMetric"] = metrics["framesPerSecond"]["mean"]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(metrics, handle, indent=1)
    print(json.dumps({"framesPerSecond": metrics["framesPerSecond"]["mean"], "guardrailsOk": metrics["guardrailsOk"], "guardrails": guardrails}))


if __name__ == "__main__":
    main()
