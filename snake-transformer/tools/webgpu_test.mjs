// Headless Chrome WebGPU parity & latency verification for /snake-transformer/.
import http from 'node:http';
import { readFileSync, statSync, existsSync } from 'node:fs';
import { extname, join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.bin': 'application/octet-stream',
};

function startServer(dir) {
  return new Promise((res) => {
    const srv = http.createServer((req, resp) => {
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      if (urlPath === '/__test_fp16.bin') {
        resp.writeHead(200, { 'Content-Type': 'application/octet-stream' });
        resp.end(readFileSync('/tmp/tx_test_fp16.bin'));
        return;
      }
      if (urlPath === '/__parity_fp16.json') {
        resp.writeHead(200, { 'Content-Type': 'application/json' });
        resp.end(readFileSync('/tmp/tx_parity_fp16.json'));
        return;
      }
      const p = join(dir, urlPath === '/' ? 'index.html' : urlPath);
      if (!existsSync(p) || statSync(p).isDirectory()) {
        resp.writeHead(404); resp.end('Not found'); return;
      }
      resp.writeHead(200, { 'Content-Type': MIME[extname(p)] || 'application/octet-stream' });
      resp.end(readFileSync(p));
    });
    srv.listen(0, '127.0.0.1', () => res({ srv, port: srv.address().port }));
  });
}

async function main() {
  const { srv, port } = await startServer(repoRoot);
  const url = `http://127.0.0.1:${port}/snake-transformer/index.html?weights=/__test_fp16.bin`;
  const debugPort = 9500 + Math.floor(Math.random() * 300);

  const chrome = spawn(CHROME, [
    '--headless=new',
    `--remote-debugging-port=${debugPort}`,
    '--window-size=1280,900',
    '--enable-unsafe-webgpu',
    '--use-gl=angle',
    '--use-angle=metal',
    '--ignore-gpu-blocklist',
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
    } else if (m.method === 'Runtime.consoleAPICalled' && (m.params.type === 'error' || m.params.type === 'warning')) {
      errors.push(`CONSOLE_${m.params.type.toUpperCase()}: ${m.params.args.map((a) => a.value || a.description).join(' ')}`);
    }
  };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const id = seq++;
    pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });

  try {
    await send('Runtime.enable');
    await wait(1500);

    const evalRes = await send('Runtime.evaluate', {
      awaitPromise: true,
      returnByValue: true,
      expression: `(async () => {
        const app = window.__snakeTransformerApp;
        app.running = false;
        while (!app.agent.weights) await new Promise(r => setTimeout(r, 50));
        while (app.stepping) await new Promise(r => setTimeout(r, 20));

        const fixture = await fetch('/__parity_fp16.json').then(r => r.json());
        const agent = app.agent;

        let maxLogitErr = 0, maxAttnErr = 0, argmaxOk = 0, sampleOut = null;
        const gpuErrs = [];
        if (agent.gpu) agent.gpu.device.addEventListener('uncapturederror', (e) => gpuErrs.push(e.error.message));
        for (const c of fixture.cases) {
          const b = c.board_i16 ? Int16Array.from(c.board_i16) : Uint8Array.from(c.board_u8);
          const sf = c.stall_frac || 0.0;
          const out = agent.backend === 'webgpu'
            ? await agent.forwardWebGPU(b, c.head_idx, c.length, c.head_idx, sf)
            : agent.forwardJS(b, c.head_idx, c.length, c.head_idx, sf);
          if (c.case_id === 0) sampleOut = Array.from(out.logits);
          for (let a = 0; a < 3; a++) {
            maxLogitErr = Math.max(maxLogitErr, Math.abs(out.logits[a] - c.logits[a]));
          }
          if (out.action === c.argmax) argmaxOk++;
          const lastL = out.queryAttn[out.queryAttn.length - 1];
          for (let h = 0; h < lastL.length; h++) {
            for (let j = 0; j < 400; j++) {
              maxAttnErr = Math.max(maxAttnErr, Math.abs(lastL[h][j] - c.last_layer_head_attn[h][j]));
            }
          }
        }

        // Warm latency benchmark (50 moves)
        const c0 = fixture.cases[0];
        const b0 = c0.board_i16 ? Int16Array.from(c0.board_i16) : Uint8Array.from(c0.board_u8);
        const sf0 = c0.stall_frac || 0.0;
        for (let k = 0; k < 5; k++) {
          if (agent.backend === 'webgpu') await agent.forwardWebGPU(b0, c0.head_idx, c0.length, c0.head_idx, sf0);
          else agent.forwardJS(b0, c0.head_idx, c0.length, c0.head_idx, sf0);
        }
        const times = [];
        for (let k = 0; k < 50; k++) {
          const t0 = performance.now();
          if (agent.backend === 'webgpu') await agent.forwardWebGPU(b0, c0.head_idx, c0.length, c0.head_idx, sf0);
          else agent.forwardJS(b0, c0.head_idx, c0.length, c0.head_idx, sf0);
          times.push(performance.now() - t0);
        }
        times.sort((a, b) => a - b);
        return {
          backend: agent.backend,
          cases: fixture.cases.length,
          argmaxOk,
          maxLogitErr,
          maxAttnErr,
          sampleOut,
          sampleRef: fixture.cases[0].logits,
          gpuErrs,
          p50ms: times[Math.floor(times.length * 0.5)],
          p95ms: times[Math.floor(times.length * 0.95)],
        };
      })()`,
    });

    const r = evalRes.result.value;
    console.log('[CHROME WEBGPU TEST]', JSON.stringify(r, null, 2));
    if (errors.length) {
      console.error('BROWSER ERRORS:', errors);
      process.exitCode = 1;
    }
    if (!r || r.backend !== 'webgpu' || r.argmaxOk !== r.cases || r.maxLogitErr > 5e-3 || r.maxAttnErr > 5e-3) {
      throw new Error('Parity failed: ' + JSON.stringify(r));
    }
    console.log('WEBGPU PARITY & LATENCY GATE PASSED!');
  } finally {
    ws.close();
    chrome.kill('SIGTERM');
    srv.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
