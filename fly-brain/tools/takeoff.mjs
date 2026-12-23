// The takeoff as the day uses it: walk and turn, slow to a stand (or not: WALKING=1), wait, take off. Counts the flies that fly on.
//   node tools/takeoff.mjs <full body dir> [trials] [seed]      ESCAPE=1 for the giant fiber's jump; TO='{"femur":2}' tries other settings
import fs from 'node:fs'; import loadMujoco from '@mujoco/mujoco';
import { WasmPolicy } from '../walker.js'; import { legs } from './legs.mjs';
import { Flyer } from '../flyer.js';
import { Life, TAKEOFF, ESCAPE } from '../life.js';
const dir = process.argv[2], N = +(process.argv[3] || 40); let seed = +(process.argv[4] || 1); const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
const mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync(`${dir}/meshes`)) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`${dir}/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(fs.readFileSync(`${dir}/fly.xml`, 'utf8'), vfs), d = new mujoco.MjData(m);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));
const load = (p, shape) => { const b = fs.readFileSync(p), e = new WebAssembly.Instance(wasm).exports; return new WasmPolicy(e, new Float32Array(b.buffer, b.byteOffset, b.length / 4), shape); };
const wm = JSON.parse(fs.readFileSync('policy/walk.json')), fm = JSON.parse(fs.readFileSync('policy/fly.json'));
const W = legs(mujoco, m, d, wasm), F = new Flyer(mujoco, m, d, fm, load('policy/fly.bin', [104, 256, 2, 12]));
const L = new Life(mujoco, m, d, W, F); L.rnd = rnd;
const f = F.freeq, how = { ...(process.env.ESCAPE ? ESCAPE : TAKEOFF), ...JSON.parse(process.env.TO || '{}') };
const reset = h => { mujoco.mj_resetData(m, d); m.opt.timestep = 2e-4; W.setState(wm.qpos0); for (const q of F.wq) d.qpos[q] = m.qpos_spring[q]; d.qpos[f + 3] = Math.cos(h / 2); d.qpos[f + 4] = d.qpos[f + 5] = 0; d.qpos[f + 6] = Math.sin(h / 2); mujoco.mj_forward(m, d); L.startWalking(); };
const wait = T => { let t = 0; while (t < T) t += L.step(); };
const tally = { flew: 0, fell: 0 }, notes = [];
for (let i = 0; i < N; i++) {
    reset((rnd() - 0.5) * 6.2);
    // as day.js walks: ramp to 1.5-2 cm/s, turn, ramp down at 4 cm/s per s
    let v = 0; const top = 1.5 + 0.5 * rnd(), yaw = (rnd() - 0.5) * 6, T = 0.6 + rnd() * 1.5, stand = rnd() < 0.5 ? 0 : rnd() * 3;
    for (let t = 0; t < T; t += 0.002) { v = Math.min(top, v + 2 * 0.002); L.speed = v; L.yaw = v >= 0.8 ? Math.max(-2 * v, Math.min(2 * v, yaw)) : 0; L.step(); }
    if (!process.env.WALKING) while (v > 0.05) { v -= 4 * 0.002; L.speed = Math.max(0, v); L.yaw = 0; L.step(); }
    if (!process.env.WALKING) { L.speed = 0; wait(stand); }
    if (L.up() < 0.95) { i--; continue; }
    L.takeOff(how); let t = 0, level = null, minUp = 1; const from = L.up();
    while (L.mode !== 'launch' && t < 0.2) t += L.step();
    const nose = -L.pitch() * 57.3;
    for (t = 0; t < 0.7;) { t += L.step(); L.speed = 14; minUp = Math.min(minUp, L.up()); if (L.up() < 0.5) level = null; else level ??= t; }
    const ok = d.qpos[f + 2] > 0.3 && L.up() > 0.2 && Number.isFinite(d.qpos[f]);
    tally[ok ? 'flew' : 'fell']++; notes.push(`${i}: ${ok ? 'flew' : 'FELL'} (up ${from.toFixed(2)}, nose ${nose.toFixed(0)} deg at lift-off, least up ${minUp.toFixed(2)}, level after ${level === null ? '-' : (1000 * level).toFixed(0)} ms, stand ${stand.toFixed(1)})`);
}
console.log(JSON.stringify(tally), 'of', N); if (process.env.NOTES) console.log(notes.join('\n'));
