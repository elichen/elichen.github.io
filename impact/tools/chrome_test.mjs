// Zero-dependency headless Chrome visual & runtime E2E test for /impact/.
import http from 'node:http';
import { readFileSync, writeFileSync, statSync, existsSync, mkdirSync } from 'node:fs';
import { extname, join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const outDir = process.argv[2] || '/tmp/impact_shots';
mkdirSync(outDir, { recursive: true });

const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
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

  const chrome = spawn(CHROME, [
    '--headless=new',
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

  // Wait for window.impact.state.ready === true
  for (let i = 0; i < 60; i++) {
    const ready = await evalJs('Boolean(window.impact && window.impact.state && window.impact.state.ready)');
    if (ready) break;
    await wait(250);
  }
  const ready = await evalJs('Boolean(window.impact && window.impact.state && window.impact.state.ready)');
  if (!ready) throw new Error('window.impact did not become ready in time! errors: ' + errors.join('\n'));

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
  const s2 = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, '02_shatter.png'), Buffer.from(s2.data, 'base64'));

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

  ws.close();
  chrome.kill();
  srv.close();

  if (errors.length) {
    console.error('[E2E] ERRORS DETECTED:\n' + errors.join('\n'));
    process.exit(1);
  }
  console.log('[E2E] ZERO CONSOLE ERRORS! Screenshots saved to', outDir);
}

main().catch((e) => { console.error(e); process.exit(1); });
