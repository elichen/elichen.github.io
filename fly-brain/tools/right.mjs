// Can the fly get back on its feet by itself? Random search for one open-loop move of the legs and wings that turns a fallen fly over,
// after which the walking policy stands it up. No new policy.
//   node tools/right.mjs <full body dir> search <samples> <seed>            prints the best moves found, as JSON lines
//   node tools/right.mjs <full body dir> refine <file of JSON lines> <seconds> <seed>     searches around the best
//   node tools/right.mjs <full body dir> tries <file with one or more moves, or -> <poses> <seed>     as on the page: three tries
//   node tools/right.mjs <full body dir> test <file with one move, or - for the page's> <trials> <seed>
import fs from 'node:fs'; import loadMujoco from '@mujoco/mujoco';
import { WasmPolicy } from '../walker.js'; import { legs } from './legs.mjs'; import { Flyer } from '../flyer.js'; import { Life } from '../life.js';
const [dir, what, a3, a4, a5] = process.argv.slice(2);
let seed = +(what === 'search' ? a4 : a5) || 1; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
const mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync(`${dir}/meshes`)) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`${dir}/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(fs.readFileSync(`${dir}/fly.xml`, 'utf8'), vfs), d = new mujoco.MjData(m);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));
const load = (p, shape) => { const b = fs.readFileSync(p), e = new WebAssembly.Instance(wasm).exports; return new WasmPolicy(e, new Float32Array(b.buffer, b.byteOffset, b.length / 4), shape); };
const wm = JSON.parse(fs.readFileSync('policy/walk.json')), fm = JSON.parse(fs.readFileSync('policy/fly.json'));
const W = legs(mujoco, m, d, wasm), F = new Flyer(mujoco, m, d, fm, load('policy/fly.bin', [104, 256, 2, 12]));
const L = new Life(mujoco, m, d, W, F), f = F.freeq;
const { fallen, GET_UP, PHASES } = await import('../righting.js');
const move = () => ({ phases: Array.from({ length: PHASES }, () => ({ T: 0.02 + 0.13 * rnd(), near: Array.from({ length: 8 }, rnd), far: Array.from({ length: 8 }, rnd), wingNear: [0, 1, 2].map(() => 2 * rnd() - 1), wingFar: [0, 1, 2].map(() => 2 * rnd() - 1), stickNear: rnd() < 0.5, stickFar: rnd() < 0.5 })) });
const nudge = (M, s) => ({ phases: M.phases.map(p => ({ T: Math.max(0.01, p.T + s * 0.05 * (rnd() - 0.5)), near: p.near.map(x => Math.min(1, Math.max(0, x + s * (rnd() - 0.5)))), far: p.far.map(x => Math.min(1, Math.max(0, x + s * (rnd() - 0.5)))), wingNear: p.wingNear.map(x => Math.min(1, Math.max(-1, x + 2 * s * (rnd() - 0.5)))), wingFar: p.wingFar.map(x => Math.min(1, Math.max(-1, x + 2 * s * (rnd() - 0.5)))), stickNear: rnd() < 0.1 ? !p.stickNear : p.stickNear, stickFar: rnd() < 0.1 ? !p.stickFar : p.stickFar })) });
// The poses a fly on this page is in when it has fallen: dropped on its back or side, then 0.4 s with the nerve cord (or the policy) still moving the legs.
// Every second one has also made a random move that failed, which leaves its wings open under it. Kept, so that every move starts from the same poses.
const keep = () => ({ q: d.qpos.slice(), v: d.qvel.slice(), a: d.act.slice(), c: d.ctrl.slice() });
const still = () => { L.startWalking(); L.speed = L.yaw = 0; for (let t = 0; t < 0.4;) t += L.step(); return Number.isFinite(d.qpos[f]) && L.up() < 0.2; };
const run = M => { L.getUp(M); while (L.mode === 'getup') L.step(); };
function down(s, i) {
    for (;;) {
        fallen(mujoco, m, d, W, F, L, s);
        if (still()) { if (i % 2 === 0) return keep(); run(move()); if (still()) return keep(); }
        s = pose();
    }
}
// one trial: from a kept pose, the move, then the nerve cord or the walking policy. Returns how upright it ends (1 = on its feet).
function trial(M, s, walk = true) {
    mujoco.mj_resetData(m, d); d.qpos.set(s.q); d.qvel.set(s.v); d.act.set(s.a); d.ctrl.set(s.c); mujoco.mj_forward(m, d);
    const up0 = L.up(); run(M);
    if (!Number.isFinite(d.qpos[f])) return { up0, up: -1 };
    if (!walk) return { up0, up: L.up() };
    L.speed = 0; L.yaw = 0; let t = 0; while (t < 0.6) t += L.step();
    return { up0, up: Number.isFinite(d.qpos[f]) && d.qpos[f + 2] < 0.3 ? L.up() : -1 };
}
const pose = () => ({ roll: (rnd() < 0.5 ? -1 : 1) * (1.2 + 1.94 * rnd()), pitch: 0.5 * (rnd() - 0.5), yaw: 6.28 * rnd() });
const states = n => Array.from({ length: n }, (_, i) => down(pose(), i));
const score = (M, S) => S.reduce((x, s) => x + trial(M, s).up, 0) / S.length;
if (what === 'search') { const S = states(3), best = []; for (let i = 0; i < +a3; i++) { const M = move(), v = score(M, S); if (v > 0.2) { console.log(JSON.stringify({ v, M })); } } }
if (what === 'refine') {      // for a4 seconds: changes the best moves a little, or takes a new one; each is tried on 24 poses, and dropped as soon as it cannot be among the best
    const S = states(24), end = Date.now() + 1000 * a4, pool = [], worst = () => pool.length < 6 ? -9 : pool.at(-1).v;
    const add = M => { let v = 0; for (let k = 0; k < S.length; k++) { v += Math.min(0.6, trial(M, S[k], false).up) / 0.6; if (v + S.length - k - 1 < worst() * S.length) return; } pool.push({ v: v / S.length, M }); pool.sort((x, y) => y.v - x.v); pool.length = Math.min(6, pool.length); };
    for (const l of fs.readFileSync(a3, 'utf8').trim().split('\n')) add(JSON.parse(l).M);
    let n = 0; while (Date.now() < end) { add(rnd() < 0.15 ? move() : nudge(pool[Math.floor(rnd() * pool.length)].M, [0.05, 0.12, 0.3, 0.6][Math.floor(rnd() * 4)])); if (++n % 50 === 0) console.error(n, pool.map(p => p.v.toFixed(2)).join(' ')); }
    for (const p of pool.slice(0, 2)) console.log(JSON.stringify(p));
}
if (what === 'tries') {     // as on the page: three tries, 0.4 s apart; the moves in the file take turns
    const list = a3 === '-' ? [GET_UP].flat() : fs.readFileSync(a3, 'utf8').trim().split('\n').map(l => JSON.parse(l).M), S = states(+a4), n = [0, 0, 0]; let never = 0;
    for (let s of S) { let k = 0; for (; k < 3; k++) { const r = trial(list[k % list.length], s); if (r.up > 0.9) break; s = keep(); } if (k < 3) n[k]++; else never++; }
    console.log(`up at try 1, 2, 3: ${n.join(', ')}; never ${never}; of ${S.length}`);
}
if (what === 'test') {
    const M = a3 === '-' ? GET_UP : JSON.parse(fs.readFileSync(a3, 'utf8').trim().split('\n')[0]).M, S = states(+a4); let ok = 0, back = 0, okBack = 0, side = 0, okSide = 0;
    for (const s of S) { const r = trial(M, s), good = r.up > 0.9; if (good) ok++; if (r.up0 < -0.5) { back++; if (good) okBack++; } else { side++; if (good) okSide++; } }
    console.log(`on its feet ${ok} of ${S.length}; from its back ${okBack} of ${back}; from its side ${okSide} of ${side}`);
}
