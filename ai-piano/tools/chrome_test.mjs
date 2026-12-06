// Zero-dependency headless Chrome visual & runtime verification for /ai-piano/.
// Usage: node ai-piano/tools/chrome_test.mjs [screenshot_path]

import http from "node:http";
import { readFileSync, writeFileSync, statSync, existsSync, rmSync } from "node:fs";
import { extname, join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const screenshotPath = process.argv[2] || "";
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".bin": "application/octet-stream",
  ".png": "image/png",
};

function startServer(dir) {
  return new Promise((res) => {
    const srv = http.createServer((req, resp) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      const p = join(dir, urlPath === "/" ? "index.html" : urlPath);
      if (!existsSync(p) || statSync(p).isDirectory()) {
        resp.writeHead(404);
        resp.end("Not found");
        return;
      }
      resp.writeHead(200, {
        "Content-Type": MIME[extname(p)] || "application/octet-stream",
        "Cache-Control": "no-store, no-cache, must-revalidate",
      });
      resp.end(readFileSync(p));
    });
    srv.listen(0, "127.0.0.1", () => res({ srv, port: srv.address().port }));
  });
}

async function main() {
  const { srv, port } = await startServer(root);
  const url = `http://127.0.0.1:${port}/`;
  const debugPort = 9422 + Math.floor(Math.random() * 300);
  const userDataDir = `/tmp/chrome-aipiano-test-${debugPort}`;

  const proc = spawn(
    CHROME,
    [
      "--headless=new",
      `--remote-debugging-port=${debugPort}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--autoplay-policy=no-user-gesture-required",
      "--window-size=1360,1180",
      `--user-data-dir=${userDataDir}`,
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] }
  );

  let ws = null;
  try {
    let target = null;
    for (let i = 0; i < 60; i++) {
      try {
        const list = await fetch(`http://127.0.0.1:${debugPort}/json/list`).then((r) => r.json());
        target = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
        if (target) break;
      } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    if (!target) throw new Error("Chrome CDP target did not appear");

    ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((res, rej) => {
      ws.addEventListener("open", res, { once: true });
      ws.addEventListener("error", rej, { once: true });
    });

    let nextId = 1;
    const pending = new Map();
    const errors = [];

    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && pending.has(msg.id)) {
        const { res, rej } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      } else if (msg.method === "Runtime.exceptionThrown") {
        errors.push(`Exception: ${JSON.stringify(msg.params.exceptionDetails)}`);
      } else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
        errors.push(`Console error: ${msg.params.args.map((a) => a.value || a.description).join(" ")}`);
      }
    });

    const send = (method, params = {}) =>
      new Promise((res, rej) => {
        const id = nextId++;
        pending.set(id, { res, rej });
        ws.send(JSON.stringify({ id, method, params }));
      });

    await send("Runtime.enable");
    await send("Page.enable");

    const loadDone = new Promise((res) => {
      const onMsg = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.method === "Page.loadEventFired") {
          ws.removeEventListener("message", onMsg);
          res();
        }
      };
      ws.addEventListener("message", onMsg);
    });
    await send("Page.navigate", { url });
    await loadDone;

    const evalJS = async (expression) => {
      const r = await send("Runtime.evaluate", {
        expression,
        awaitPromise: true,
        returnByValue: true,
      });
      if (r.exceptionDetails) {
        throw new Error(`JS eval error: ${JSON.stringify(r.exceptionDetails)}`);
      }
      return r.result.value;
    };

    // Wait for model + examples + samples
    const ready = await evalJS(`
      new Promise((resolve) => {
        const t0 = performance.now();
        const check = () => {
          const mp = window.magicPiano;
          const exCount = document.querySelectorAll('.example-row').length;
          if (mp && mp.decoder && exCount >= 6 && (mp.audio.loadState === 'ready' || performance.now() - t0 > 12000)) {
            resolve({
              hiddenDim: mp.decoder.H,
              hasVel: mp.decoder.hasVelocityHead,
              audioState: mp.audio.loadState,
              audioSamples: mp.audio.loadedCount,
              excerpts: exCount,
              whiteKeys: document.querySelectorAll('.key-white').length,
              blackKeys: document.querySelectorAll('.key-black').length,
            });
          } else if (performance.now() - t0 > 15000) {
            resolve({ timeout: true });
          } else {
            setTimeout(check, 150);
          }
        };
        check();
      })
    `);
    console.log("Loaded:", ready);
    if (ready.timeout) throw new Error("Timed out waiting for Magic Piano init");

    // Test interactive ascending sweep, simultaneous chord, sustain pedal, and warmed Chrome latency
    const testRes = await evalJS(`
      (async () => {
        const mp = window.magicPiano;
        mp.resetInstrument();
        const tBase = performance.now();
        const sweepPitches = [];
        const held = [];
        for (let b = 0; b < 8; b++) {
          const h = mp.triggerButtonDown(b, tBase + b * 180);
          sweepPitches.push(h.midi);
          held.push(h);
          await new Promise(r => setTimeout(r, 45));
        }
        for (let i = 0; i < 5; i++) mp.triggerButtonUp(held[i]);

        // Simultaneous 3-note chord (0, 5, 10 ms)
        const tc = performance.now();
        const chordPitches = [];
        for (const [b, off] of [[1, 0], [4, 5], [6, 10]]) {
          const h = mp.triggerButtonDown(b, tc + off);
          chordPitches.push(h.midi);
        }
        await new Promise(r => setTimeout(r, 120));

        // Warmed browser p99 benchmark (save & restore state)
        const times = [];
        const d = mp.decoder;
        const h1 = d.h1.slice(), c1 = d.c1.slice(), h2 = d.h2.slice(), c2 = d.c2.slice();
        const pp = d.prevPitch;
        let simT = 100;
        for (let i = 0; i < 100; i++) { simT += 0.2; d.step(i % 8, simT, { temperature: 0.25 }); }
        for (let i = 0; i < 600; i++) {
          simT += 0.2;
          const s0 = performance.now();
          d.step(i % 8, simT, { temperature: 0.25 });
          times.push(performance.now() - s0);
        }
        times.sort((a, b) => a - b);
        d.h1.set(h1); d.c1.set(c1); d.h2.set(h2); d.c2.set(c2); d.prevPitch = pp;

        let sweepViolations = 0;
        for (let i = 1; i < sweepPitches.length; i++) {
          if (sweepPitches[i] < sweepPitches[i - 1]) sweepViolations++;
        }
        const uniqueChord = new Set(chordPitches).size;

        return {
          sweepPitches,
          sweepViolations,
          chordPitches,
          uniqueChord,
          chromeP50Ms: Number(times[Math.floor(times.length * 0.5)].toFixed(3)),
          chromeP99Ms: Number(times[Math.floor(times.length * 0.99)].toFixed(3)),
          particlesVisible: mp.particles.length,
        };
      })()
    `);
    console.log("Interactive test:", testRes);

    if (screenshotPath) {
      const shot = await send("Page.captureScreenshot", { format: "png" });
      writeFileSync(screenshotPath, Buffer.from(shot.data, "base64"));
      console.log("Saved screenshot ->", screenshotPath);
    }

    if (errors.length > 0) {
      console.error("Browser errors:", errors);
      process.exitCode = 1;
    } else if (testRes.sweepViolations > 0 || testRes.uniqueChord < 3 || testRes.chromeP99Ms > 3.0) {
      console.error("Runtime gate failed:", testRes);
      process.exitCode = 1;
    } else {
      console.log("CHROME TEST PASS");
    }
  } finally {
    if (ws) ws.close();
    proc.kill("SIGKILL");
    srv.close();
    try {
      rmSync(userDataDir, { recursive: true, force: true });
    } catch {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
