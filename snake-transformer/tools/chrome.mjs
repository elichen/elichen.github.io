// node tools/chrome.mjs [screenshot.png]   Headless Chrome: WebGPU vs PyTorch, every jump on the chart, the full map, food drag, the end of a game.
import http from 'node:http';
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { spawn } from 'node:child_process';

const root = new URL('..', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const server = http.createServer((q, r) => {
  const f = join(root, decodeURIComponent(q.url.split('?')[0]));
  if (!existsSync(f) || statSync(f).isDirectory()) return r.writeHead(404).end();
  r.writeHead(200, { 'Content-Type': types[extname(f)] || 'application/octet-stream', 'Cache-Control': 'no-store' }).end(readFileSync(f));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = 9400 + Math.floor(Math.random() * 500), profile = mkdtempSync(join(tmpdir(), 'snake-'));
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', `--remote-debugging-port=${port}`, '--no-first-run', '--enable-unsafe-webgpu', '--use-angle=metal', `--user-data-dir=${profile}`, 'about:blank'], { stdio: 'ignore' });
process.on('exit', () => chrome.kill());
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
let page;
for (let i = 0; i < 60 && !page; i++) {
  await wait(200);
  page = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json()).then((l) => l.find((t) => t.type === 'page')).catch(() => null);
}
const ws = new WebSocket(page.webSocketDebuggerUrl), replies = new Map(), errors = [];
await new Promise((r) => (ws.onopen = r));
ws.onmessage = ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) replies.get(m.id)(m.result);
  else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description);
  else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map((a) => a.description ?? a.value).join(' '));
};
let id = 0;
const send = (method, params = {}) => new Promise((r) => { replies.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const run = async (f, ...args) => {
  const r = await send('Runtime.evaluate', { expression: `(${f})(...${JSON.stringify(args)})`, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
  return r.result.value;
};
let ok = true;
const check = (name, pass, detail) => { ok &&= pass; console.log(pass ? 'PASS' : 'FAIL', name, JSON.stringify(detail)); };

await send('Runtime.enable'); await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 900, height: 1300, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/index.html` });
await wait(500);
await run(async () => { for (let i = 0; i < 100 && !pred; i++) await new Promise((r) => setTimeout(r, 100)); pause(); while (running) await new Promise((r) => setTimeout(r, 10)); });

const refs = JSON.parse(readFileSync(join(root, 'tools/ref.json')));
const gpu = await run(async (refs) => {
  let worst = 0, same = 0;
  const boards = refs.map((r) => agent.encodeBoard(r.snake.map(cell), r.dir, cell(r.food), r.since)), all = [];
  for (let i = 0; i < boards.length; i += MAX_BOARDS) all.push(...(await agent.run(boards.slice(i, i + MAX_BOARDS))));
  for (const [i, r] of refs.entries()) {
    const out = all[i];
    worst = Math.max(worst, ...r.logits.map((v, i) => Math.abs(v - out.logits[i])));
    same += r.logits.indexOf(Math.max(...r.logits)) === out.action;
  }
  return { backend: agent.backend, boards: refs.length, same, worst };
}, refs);
check('WebGPU vs PyTorch', gpu.backend === 'webgpu' && gpu.same === gpu.boards && gpu.worst < 0.05, gpu);

const jumps = await run(async () => {
  const ready_ = async () => { while (pred.version !== version || pred.done < Math.min(24, pred.total)) await new Promise((r) => setTimeout(r)); };
  let bad = [], move = 0, nextCell = 0, n = 0;
  for (let l = 3; l <= 397; l++) {
    jump(l); await ready_();
    const s = sim.snake, apart = s.every((p, i) => !i || Math.abs(p.x - s[i - 1].x) + Math.abs(p.y - s[i - 1].y) === 1);
    if (s.length !== l || !apart || new Set(s.map(index)).size !== l || s.some((p) => index(p) === index(sim.food))) bad.push(l);
    n++; move += pred.dir === explain.recorded.dir[sim.steps];
    const to = index({ x: s[0].x + DIRS[pred.dir].x, y: s[0].y + DIRS[pred.dir].y });
    nextCell += to === index(sim.food) || to === index(s.at(-1)) || pred.use[to] > 0.9;
  }
  return { n, bad, sameMoveAsRecorded: move, needsNextCellFree: nextCell };
});
check('jump to every length', !jumps.bad.length && jumps.sameMoveAsRecorded === jumps.n && jumps.needsNextCellFree > 0.9 * jumps.n, jumps);

const full = await run(async () => {
  const out = [];
  for (const l of [5, 60, 180, 300, 390]) {
    const t = performance.now(); jump(l);
    while (pred.version !== version || pred.done < pred.total) await new Promise((r) => setTimeout(r, 1));
    const cells = pred.use.filter((v) => v >= 0).length;
    out.push({ length: l, ms: Math.round(performance.now() - t), boards: pred.total, cells, bright: pred.use.filter((v) => v > 0.25).length });
  }
  return out;
});
check('pause tests every cell', full.every((f) => f.cells === 398), full); // all but the head and the cell behind it

const at = await run(() => { jump(12); const r = canvas.getBoundingClientRect(); return { x: r.x + ((sim.food.x + 0.5) * r.width) / 20, y: r.y + ((sim.food.y + 0.5) * r.height) / 20, w: r.width / 20, food: index(sim.food) }; });
await wait(300);
const to = at.food % 20 > 9 ? -3 : 3;
for (const [type, dx] of [['mousePressed', 0], ['mouseMoved', to], ['mouseReleased', to]]) await send('Input.dispatchMouseEvent', { type, x: at.x + dx * at.w, y: at.y, button: 'left', buttons: 1, clickCount: 1 });
await wait(300);
const drag = await run(() => ({ food: index(sim.food), playing, dragging }));
check('drag the food', drag.food === at.food + to && !drag.playing && !drag.dragging, drag);

const speed = await run(async () => {
  const out = {};
  for (const [name, value, l] of [['max', 'Infinity', 60], ['max, long', 'Infinity', 300], ['24', '24', 60]]) {
    jump(l); $('speed').value = value; setPlaying(true);
    await new Promise((r) => setTimeout(r, 300));
    const s = sim.steps, t = performance.now(); let frames = 0, on = true;
    const tick = () => { frames++; if (on) requestAnimationFrame(tick); }; requestAnimationFrame(tick);
    await new Promise((r) => setTimeout(r, 1500)); on = false;
    const dt = (performance.now() - t) / 1000;
    out[name] = { movesPerSecond: Math.round((sim.steps - s) / dt), framesPerSecond: Math.round(frames / dt) };
    pause();
  }
  return out;
});
check('speed', speed.max.movesPerSecond > 150 && Math.abs(speed[24].movesPerSecond - 24) <= 2, speed);

const end = await run(async () => {
  $('speed').value = 'Infinity'; jump(385); await new Promise((r) => setTimeout(r, 100)); setPlaying(true);
  for (let i = 0; i < 600 && !sim.done; i++) await new Promise((r) => setTimeout(r, 25));
  pause(); await new Promise((r) => setTimeout(r, 300)); return { won: sim.won, reason: sim.reason, score: sim.score, text: $('verdict').textContent };
});
check('play to the end', end.score > 385 && /^(It filled|Game over)/.test(end.text), end);
await run(async () => { jump(180); await new Promise((r) => setTimeout(r, 1500)); });
if (process.argv[2]) writeFileSync(process.argv[2], Buffer.from((await send('Page.captureScreenshot')).data, 'base64'));
check('no page errors', !errors.length, errors);
chrome.kill(); server.close(); await wait(300); rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
console.log(ok ? 'PASS' : 'FAIL'); process.exit(ok ? 0 : 1);
