"""Check the spectrum code inside the frozen evaluator: a pure sine at wavenumber k must put all its power at k."""

import json
import subprocess

from evaluate import MEASUREMENT_SCRIPT

fft_source = MEASUREMENT_SCRIPT.split("const fft = ")[1].split("const rowPower")[0]
node_program = f"""
const fft = {fft_source}
const width = 4096, results = {{}};
for (const k of [3, 7, 300, 1500]) {{
  const re = new Float64Array(width), im = new Float64Array(width);
  for (let x = 0; x < width; x++) re[x] = 0.5 + 0.2 * Math.sin(2 * Math.PI * k * x / width + 0.3);
  fft(re, im);
  let best = 1, total = 0;
  for (let j = 1; j <= width / 2; j++) {{ const p = re[j] ** 2 + im[j] ** 2; total += p; if (p > re[best] ** 2 + im[best] ** 2) best = j; }}
  results[k] = {{ peak: best, peakShare: (re[best] ** 2 + im[best] ** 2) / total }};
}}
console.log(JSON.stringify(results));
"""
results = json.loads(subprocess.run(["node", "-e", node_program], capture_output=True, text=True, check=True).stdout)
for wavenumber, result in results.items():
    assert result["peak"] == int(wavenumber), result
    assert result["peakShare"] > 0.999999, result
print("spectrum test passed:", results)
