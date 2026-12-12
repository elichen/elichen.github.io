// Zero-dependency headless Chrome visual & runtime E2E test for /impact/.
import http from 'node:http';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, statSync, existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const outDir = process.argv[2] || '/tmp/impact_shots';
mkdirSync(outDir, { recursive: true });

const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.wasm': 'application/wasm',
};

function startServer(dir) {
  return new Promise((res) => {
    const srv = http.createServer((req, resp) => {
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      const p = join(dir, urlPath === '/' ? 'index.html' : urlPath);
      if (!existsSync(p) || statSync(p).isDirectory()) {
        resp.writeHead(404);
        resp.end('Not found');
        return;
      }
      resp.writeHead(200, {
        'Content-Type': MIME[extname(p)] || 'application/octet-stream',
        'Cache-Control': 'no-store',
      });
      resp.end(readFileSync(p));
    });
    srv.listen(0, '127.0.0.1', () => res({ srv, port: srv.address().port }));
  });
}

async function main() {
  const { srv, port } = await startServer(repoRoot);
  const url = `http://127.0.0.1:${port}/impact/index.html`;
  const debugPort = 9400 + Math.floor(Math.random() * 300);
  const profile = mkdtempSync(join(tmpdir(), 'impact-chrome-'));

  const chrome = spawn(CHROME, [
    '--headless=new',
    '--mute-audio',
    // Impact must boot even when the former runtime CDN cannot resolve.
    '--host-resolver-rules=MAP cdn.jsdelivr.net ~NOTFOUND',
    `--user-data-dir=${profile}`,
    `--remote-debugging-port=${debugPort}`,
    '--window-size=1440,960',
    '--use-gl=angle',
    '--use-angle=metal',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--autoplay-policy=no-user-gesture-required',
    '--no-first-run',
    '--no-default-browser-check',
    url,
  ], { stdio: 'ignore' });

  try {
    await runChecks(debugPort);
  } finally {
    srv.close();
    if (chrome.exitCode === null && chrome.signalCode === null) {
      const exited = new Promise(resolve => chrome.once('exit', resolve));
      chrome.kill();
      await exited;
    }
    rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
  }
}

async function runChecks(debugPort) {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  let wsUrl = null;
  for (let i = 0; i < 40; i++) {
    try {
      const targets = await fetch(`http://127.0.0.1:${debugPort}/json`).then((r) => r.json());
      const page = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) { wsUrl = page.webSocketDebuggerUrl; break; }
    } catch {}
    await wait(250);
  }
  if (!wsUrl) throw new Error('Chrome CDP never became ready');

  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

  let seq = 1;
  const pending = new Map();
  const errors = [];
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { res, rej } = pending.get(m.id);
      pending.delete(m.id);
      if (m.error) rej(new Error(m.error.message));
      else res(m.result);
    } else if (m.method === 'Runtime.exceptionThrown') {
      errors.push(`EXCEPTION: ${m.params.exceptionDetails.text} ${m.params.exceptionDetails.exception?.description || ''}`);
    } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
      errors.push(`CONSOLE.ERROR: ${m.params.args.map((a) => a.value || a.description).join(' ')}`);
    }
  };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const id = seq++;
    pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 960, deviceScaleFactor: 1, mobile: false });

  const evalJs = async (expr) => {
    const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };

  // Surface startup errors immediately, including failures before main.js runs.
  let startup;
  for (let i = 0; i < 120; i++) {
    startup = await evalJs(`({
      ready: window.impact?.state.ready,
      message: document.getElementById('status')?.textContent,
      retry: document.getElementById('retry-load')?.hidden === false,
    })`);
    if (startup.ready || errors.length) break;
    await wait(250);
  }
  assert(startup.ready && !startup.retry, [startup.message, ...errors].join('\n'));

  // Test 1: Resting bench emits zero false strikes over 700 ms!
  const restingCheck = await evalJs(`(async () => {
    await window.impact.acoustic.ensureRunning();
    let count = 0;
    const orig = window.impact.acoustic.strikeObject.bind(window.impact.acoustic);
    window.impact.acoustic.strikeObject = (...a) => { count++; return orig(...a); };
    await new Promise(r => setTimeout(r, 700));
    window.impact.acoustic.strikeObject = orig;
    return { restingStrikes: count, status: document.getElementById('status').textContent };
  })()`);
  console.log('[E2E] Resting bench check:', restingCheck);
  assert.equal(restingCheck.restingStrikes, 0);

  // Screenshot 1: Showcase (Glass, Brass & Oak Bench)
  const s1 = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, '01_showcase.png'), Buffer.from(s1.data, 'base64'));

  // Test 2: Shatter wine glass & verify all 22 shards spawn with finite poses!
  const shatterCheck = await evalJs(`(async () => {
    document.getElementById('btn-shatter').click();
    await new Promise(r => setTimeout(r, 350));
    let activeShards = 0, finite = true;
    for (const [name, rec] of window.impact.physics.bodies) {
      if (rec.isShard && rec.active) {
        activeShards++;
        const p = window.impact.physics.getBodyPose(name);
        if (!p || !p.pos.every(Number.isFinite)) finite = false;
      }
    }
    return { shattered: window.impact.physics.shattered, activeShards, finite, modes: window.impact.acoustic.lastMeter.activeModes };
  })()`);
  console.log('[E2E] Shatter check:', shatterCheck);
  assert(shatterCheck.shattered && shatterCheck.finite && shatterCheck.activeShards === 22);
  const s2 = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, '02_shatter.png'), Buffer.from(s2.data, 'base64'));

  // A physical drop must also fracture and produce a transient below the limiter.
  const drop = await evalJs(`(async () => {
    const { acoustic, physics } = window.impact;
    document.getElementById('btn-reset').click();
    await new Promise(r => setTimeout(r, 300));
    let peak = 0;
    const orig = acoustic.onMeter;
    acoustic.onMeter = m => { peak = Math.max(peak, m.peak); orig(m); };
    document.getElementById('btn-drop-glass').click();
    await new Promise(r => setTimeout(r, 1200));
    acoustic.onMeter = orig;
    return { shattered: physics.shattered, peak };
  })()`);
  console.log('[E2E] Drop check:', drop);
  assert(drop.shattered && drop.peak > 0.05 && drop.peak < 0.85);

  // Test 3: Ceramic Bowl + Pour 12 Marbles!
  const bowlCheck = await evalJs(`(async () => {
    document.querySelector('[data-scene="bowl_pour"]').click();
    await new Promise(r => setTimeout(r, 200));
    document.getElementById('btn-pour').click();
    await new Promise(r => setTimeout(r, 700));
    let activeBalls = 0;
    for (const [name, rec] of window.impact.physics.bodies) {
      if ((rec.objKey === 'steel_ball' || rec.objKey === 'glass_marble') && rec.active) activeBalls++;
    }
    return { activeBalls, modes: window.impact.acoustic.lastMeter.activeModes, spec: document.getElementById('spec-info').textContent };
  })()`);
  console.log('[E2E] Bowl pour check:', bowlCheck);
  assert.equal(bowlCheck.activeBalls, 12);
  const s3 = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, '03_bowl_pour.png'), Buffer.from(s3.data, 'base64'));

  // Test 4: Composites scene + scroll down to RealImpact A/B section screenshot
  await evalJs(`document.querySelector('[data-scene="composites"]').click();`);
  await wait(300);
  const s4 = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, '04_composites.png'), Buffer.from(s4.data, 'base64'));

  await evalJs(`document.getElementById('real-vs-sim').scrollIntoView();`);
  await wait(200);
  const s5 = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, '05_realimpact_ab.png'), Buffer.from(s5.data, 'base64'));

  // Compare the actual final buffers including panning, contact noise and tails.
  const refs = await evalJs(`(async () => {
    const a = window.impact.acoustic;
    const results = [];
    for (let i = 0; i < a.realRefs.refs.length; i++) {
      for (const kind of ['real', 'sim', 'raw']) {
        if (kind === 'real') await a.playRealRef(i);
        else await a.playSimRef(i, kind === 'sim');
        const buf = a._refSource.buffer;
        const x = buf.getChannelData(0);
        const n = buf.sampleRate / 2;
        const rms = Math.sqrt(x.subarray(0, n).reduce((s, v) => s + v * v, 0) / n);
        const peak = Math.max(...x.map(Math.abs));
        const peakCount = x.reduce((count, v) => count + (Math.abs(v) === peak), 0);
        let energy = 0.95 * x.reduce((s, v) => s + v * v, 0);
        let j = 0;
        while (energy > 0 && j < x.length) {
          energy -= x[j] ** 2;
          j++;
        }
        const t95 = j / buf.sampleRate;
        results.push({ i, kind, rms, peak, peakCount, t95, rate: buf.sampleRate, duration: buf.duration });
      }
    }
    return results;
  })()`);
  assert.equal(refs.length, 12);
  for (const r of refs) {
    assert(r.rate === 24000 && r.duration === 0.9 && r.peak < 0.85 && Math.abs(r.rms - 0.03) < 0.0001,
      `Unexpected A/B signal ${JSON.stringify(r)}`);
    if (r.kind === 'real') assert(r.peakCount < 4, `Clipped mic transient for reference ${r.i}`);
    if (r.kind === 'sim') {
      const mic = refs.find(x => x.kind === 'real' && x.i === r.i);
      assert(Math.abs(mic.t95 - r.t95) < 0.03, `Mismatched decay for reference ${r.i}`);
    }
  }
  console.log('[E2E] All 12 microphone, calibrated and raw clips matched');

  ws.close();

  if (errors.length) {
    console.error('[E2E] ERRORS DETECTED:\n' + errors.join('\n'));
    throw new Error('Browser errors detected');
  }
  console.log('[E2E] ZERO CONSOLE ERRORS! Screenshots saved to', outDir);
}

main().catch((e) => { console.error(e); process.exit(1); });
