"""Capture one temperature and velocity snapshot of the simulation (1024x512, seed 1) for the write-up figures."""

import functools
import http.server
import json
import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless_chrome import HeadlessChrome  # noqa: E402

snapshot_tank_time = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=os.getcwd()))
threading.Thread(target=server.serve_forever, daemon=True).start()
chrome = HeadlessChrome()
try:
    chrome.navigate(f"http://127.0.0.1:{server.server_address[1]}/index.html?width=1024&seed=1&instant&offscreen")
    capture = """(async () => {
      while (!window.__sim) await new Promise((done) => setTimeout(done, 100));
      while (window.__sim.simTime < TIME) await new Promise((done) => setTimeout(done, 20));
      const fields = await window.__sim.readFields();
      return { width: window.__sim.W, height: window.__sim.H, simTime: window.__sim.simTime,
               temperature: Array.from(fields.temperature), velocityX: Array.from(fields.velocityX), velocityY: Array.from(fields.velocityY) };
    })()""".replace("TIME", str(snapshot_tank_time))
    result = chrome.evaluate(capture, timeout_seconds=300)
finally:
    chrome.close()
    server.shutdown()

shape = (result["height"], result["width"])
np.savez_compressed(
    "data/writeup_snapshot_seed1.npz",
    temperature=np.array(result["temperature"], dtype=np.float32).reshape(shape),
    velocity_x_cells_per_step=np.array(result["velocityX"], dtype=np.float32).reshape(shape),
    velocity_y_cells_per_step=np.array(result["velocityY"], dtype=np.float32).reshape(shape),
    sim_time=result["simTime"],
)
print(json.dumps({"width": result["width"], "height": result["height"], "simTime": result["simTime"]}))
