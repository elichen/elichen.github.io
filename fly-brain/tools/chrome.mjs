// The page in headless Chrome with the model files on this disk instead of the ones on Hugging Face.
//   CORD=<dir with cord.bin, cord.json> node tools/chrome.mjs <screenshot dir> [seconds]
// Prints errors, the clock and the counters, and saves pictures. Zero dependencies (Chrome's own debugging port).
import http from 'node:http';
import { readFileSync, writeFileSync, existsSync, statSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { extname, join, resolve, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..'), [shots = '.', secs = 25] = process.argv.slice(2), cord = process.env.CORD || join(root, 'model');
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm' };
mkdirSync(shots, { recursive: true });
const srv = http.createServer((q, r) => {
    let p = decodeURIComponent(q.url.split('?')[0]); if (p === '/') p = '/index.html';
    const f = /^\/model\/cord\./.test(p) ? join(cord, p.slice(7)) : join(root, p);
    if (!f.startsWith(root) && !f.startsWith(cord) || !existsSync(f) || statSync(f).isDirectory()) { r.writeHead(404); return r.end(); }
    let b = readFileSync(f);
    if (/^\/(main|worker)\.js$/.test(p)) b = Buffer.from(b.toString().replace(/const MODEL_FILES = '[^']*'/, "const MODEL_FILES = '/'"));
    r.writeHead(200, { 'content-type': MIME[extname(f)] || 'application/octet-stream', 'content-length': b.length, 'cache-control': 'no-store' }); r.end(b);
});
await new Promise(ok => srv.listen(0, '127.0.0.1', ok));
const url = `http://127.0.0.1:${srv.address().port}/`, dir = mkdtempSync(join(tmpdir(), 'fly-chrome-'));
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', '--use-angle=metal', '--remote-debugging-port=0', `--user-data-dir=${dir}`, '--no-first-run', '--window-size=1440,900', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wait = ms => new Promise(ok => setTimeout(ok, ms));
const ws = await new Promise((ok, no) => { let s = ''; chrome.stderr.on('data', b => { s += b; const m = s.match(/DevTools listening on (ws:\S+)/); if (m) ok(m[1]); }); setTimeout(() => no(new Error('Chrome did not start')), 15000); });
const port = new URL(ws).port, page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page');
const sock = new WebSocket(page.webSocketDebuggerUrl); await new Promise(ok => { sock.onopen = ok; });
let id = 0; const open = new Map(), errors = [];
sock.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { open.get(m.id)?.(m.result); open.delete(m.id); } else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text); else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map(a => a.value || a.description).join(' ')); };
const send = (method, params = {}) => new Promise(ok => { open.set(++id, ok); sock.send(JSON.stringify({ id, method, params })); });
const js = async x => (await send('Runtime.evaluate', { expression: x, awaitPromise: true, returnByValue: true }))?.result?.value;
const shot = async n => writeFileSync(join(shots, `${n}.png`), Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
try {
    await send('Runtime.enable'); await send('Page.enable'); await send('Page.navigate', { url });
    const t0 = Date.now();
    while (Date.now() - t0 < 60000 && !(await js("document.body.classList.contains('ready')"))) { await wait(300); const s = await js("document.getElementById('status')?.textContent"); if (/Could not|stopped/.test(s || '')) { errors.push(s); break; } }
    console.log(`ready after ${((Date.now() - t0) / 1000).toFixed(1)} s`);
    const say = () => js("['clock','spike-rate','touch','counts'].map(i=>document.getElementById(i)?.textContent).join(' | ')");
    for (let k = 1; k <= 5; k++) { await wait(1000 * secs / 5); console.log(await say()); if (k % 2) await shot(`page${k}`); }
} finally { console.log(errors.length ? 'ERRORS\n' + [...new Set(errors)].join('\n').slice(0, 1500) : 'no errors'); sock.close(); chrome.kill(); srv.close(); await wait(500); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
