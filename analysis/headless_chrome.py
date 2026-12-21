"""Launch a private headless Chrome with WebGPU on the discrete GPU and evaluate JavaScript through the DevTools protocol."""

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request

import websocket

CHROME_FLAGS = [
    "--headless=new",
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan",
    "--use-angle=vulkan",
    "--enable-webgpu-developer-features",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--window-size=3600,2400",
]


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class HeadlessChrome:
    def __init__(self):
        self.profile_dir = tempfile.mkdtemp(prefix="convection-chrome-")
        self.port = free_port()
        self.process = subprocess.Popen(
            ["google-chrome", f"--user-data-dir={self.profile_dir}", f"--remote-debugging-port={self.port}", *CHROME_FLAGS, "about:blank"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        page_url = None
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json"))
                page_url = next(t["webSocketDebuggerUrl"] for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        if page_url is None:
            self.close()
            raise RuntimeError("Chrome DevTools endpoint did not come up")
        self.socket = websocket.create_connection(page_url, timeout=600, max_size=None)
        self.next_message_id = 0

    def command(self, method, **params):
        self.next_message_id += 1
        message_id = self.next_message_id
        self.socket.send(json.dumps({"id": message_id, "method": method, "params": params}))
        while True:
            reply = json.loads(self.socket.recv())
            if reply.get("id") == message_id:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]

    def evaluate(self, expression, timeout_seconds=600):
        """Evaluate an async JavaScript expression in the page and return its JSON-serializable value."""
        result = self.command("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True, timeout=timeout_seconds * 1000)
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            raise RuntimeError(details.get("exception", {}).get("description") or details.get("text"))
        return result["result"].get("value")

    def navigate(self, url):
        self.command("Page.enable")
        self.command("Page.navigate", url=url)

    def close(self):
        try:
            self.socket.close()
        except Exception:
            pass
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        shutil.rmtree(self.profile_dir, ignore_errors=True)


if __name__ == "__main__":
    chrome = HeadlessChrome()
    try:
        chrome.navigate("about:blank")
        time.sleep(1)
        probe = """(async () => {
          const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
          let frames = 0; const start = performance.now();
          await new Promise((done) => { const tick = () => { frames++; performance.now() - start < 2000 ? requestAnimationFrame(tick) : done(); }; requestAnimationFrame(tick); });
          return { webgpu: !!navigator.gpu, adapter: !!adapter, vendor: adapter?.info.vendor, architecture: adapter?.info.architecture,
                   description: adapter?.info.description, workgroupBytes: adapter?.limits.maxComputeWorkgroupStorageSize,
                   storageBindingBytes: adapter?.limits.maxStorageBufferBindingSize, bufferBytes: adapter?.limits.maxBufferSize,
                   animationFramesPerSecond: frames / 2 };
        })()"""
        print(json.dumps(chrome.evaluate(probe), indent=1))
    finally:
        chrome.close()
