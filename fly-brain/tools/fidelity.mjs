// How near is it to a real fly? The same measures as the papers, on our fly.
//   node tools/fidelity.mjs walk <policy | dir with cord.bin> [starts per speed]
//     SPEEDS=2,3 cm/s. MOVES=25: a foot is in swing while it moves faster than 25 mm/s over the table, the only measure that recordings without a touch sensor allow
//     LEGS=1: each leg alone, and how much a foot slips
//   node tools/fidelity.mjs takeoff [trials] [seed]          CORD=<dir>; both kinds, from a stand
// Walking: Wosnitza et al. 2013 (J Exp Biol 216, 480; 500 frames/s) and Mendes et al. 2013 (eLife 2, e00231).
//   swing, stance: ms between lift-off and touchdown. amplitude: from lift-off to the next touchdown, from the thorax, mm. TCS: of the swings of one tripod,
//   time all three overlap / time from the first lift-off to the last touchdown; steps where they do not overlap are not tripod steps.
//   tripod frames: share of the time when exactly the three legs of one tripod are up. phase: lift-off of a leg in the cycle of the left front leg.
// Takeoff: Card & Dickinson 2008 (J Exp Biol 211, 341; 6000 frames/s). Lift-off: both middle feet are off the table (a touch counts below 0.2 mm: in the air the feet brush each other). speed, steadiness: means of the first 2 ms in the air;
//   steadiness = 1 - angular speed / 30,500 deg/s. push: from 10% of the lift-off speed to lift-off (theirs: from the first movement of the middle legs).
import fs from 'node:fs'; import loadMujoco from '@mujoco/mujoco';
import { WasmPolicy } from '../walker.js'; import { legs } from './legs.mjs'; import { Flyer } from '../flyer.js'; import { Life, TAKEOFF, ESCAPE } from '../life.js';
const [what, a1, a2] = process.argv.slice(2);
if (what === 'walk') process.env.CORD = a1;
const mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync('body/meshes')) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`body/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(fs.readFileSync('body/fly.xml', 'utf8'), vfs), d = new mujoco.MjData(m);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm')), W = legs(mujoco, m, d, wasm), wm = JSON.parse(fs.readFileSync('policy/walk.json')), f = W.freeq;
const mean = x => x.reduce((p, v) => p + v, 0) / x.length, med = x => { const s = [...x].sort((p, q) => p - q), n = s.length; return n ? (s[(n - 1) >> 1] + s[n >> 1]) / 2 : NaN; }, r = (x, k = 1) => x === undefined ? NaN : +x.toFixed(k);
const q3 = (x, k = 0) => { const s = [...x].sort((p, q) => p - q), at = p => s[Math.min(s.length - 1, Math.floor(p * s.length))]; return `${r(med(x), k)} (${r(at(0.25), k)}-${r(at(0.75), k)})`; };
if (what === 'walk') {
    const MOVES = +(process.env.MOVES || 0), N = +(a2 || 12), names = ['L1', 'R1', 'L2', 'R2', 'L3', 'R3'], claw = ['T1', 'T2', 'T3'].flatMap(t => ['left', 'right'].map(s => mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY.value, `walker/claw_${t}_${s}`)));
    let s = 9; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648 - 0.5; };
    m.opt.timestep = 2e-4;
    for (const speed of (process.env.SPEEDS || '1,2,3').split(',').map(Number)) {
        const swing = [], stance = [], amp = [], tcs = [], phase = names.map(() => []); const per = names.map(() => ({ n: 0, fast: 0, all: 0, load: 0, on: 0 })); let tri = 0, tetra = 0, frames = 0, steps = 0, not = 0, v = 0;
        for (let n = 0; n < N; n++) {
            mujoco.mj_resetData(m, d); W.setState(wm.qpos0); for (const q of W.jq) d.qpos[q] += 0.1 * rnd();
            mujoco.mj_forward(m, d); W.cord?.reset(); for (const k in W.buf) W.buf[k].fill(0); W.nbuf = 0; W.setRef(0, 0, 0); W.speed = speed; W.yaw = 0;
            const up = names.map(() => []), at = names.map(() => []), last = names.map(() => null); let x0, y0;
            for (let i = 0; i < 1000; i++) {
                W.step(); if (i < 200) { x0 = d.qpos[f]; y0 = d.qpos[f + 1]; continue; }
                v += Math.hypot(d.qpos[f] - x0, d.qpos[f + 1] - y0) / 1.6 / N; x0 = d.qpos[f]; y0 = d.qpos[f + 1];
                const h = Math.atan2(2 * (d.qpos[f + 3] * d.qpos[f + 6] + d.qpos[f + 4] * d.qpos[f + 5]), 1 - 2 * (d.qpos[f + 5] ** 2 + d.qpos[f + 6] ** 2));
                claw.forEach((c, k) => { const X = d.xpos[3 * c], Y = d.xpos[3 * c + 1], fast = last[k] ? 10 * Math.hypot(X - last[k][0], Y - last[k][1]) / 0.002 > MOVES : 0; last[k] = [X, Y]; { const F = d.sensordata[W.sens.touch[k][0]], P = per[k]; P.all++; if (F > 0.005) { P.on++; P.load += F; P.fast += +fast; } } up[k].push(MOVES ? +fast : d.sensordata[W.sens.touch[k][0]] > 0.005 ? 0 : 1); const x = d.xpos[3 * c] - x0, y = d.xpos[3 * c + 1] - y0; at[k].push([x * Math.cos(h) + y * Math.sin(h), y * Math.cos(h) - x * Math.sin(h)]); });
            }
            // a phase shorter than 3 frames (6 ms) is a flicker of the touch sensor
            const swings = up.map(u => { for (const val of [1, 0]) for (let i = 1; i < u.length;) { if (u[i] === val && u[i - 1] !== val) { let j = i; while (j < u.length && u[j] === val) j++; if (j - i < 3 && j < u.length) for (let k = i; k < j; k++) u[k] = 1 - val; i = j; } else i++; }
                const o = []; for (let i = 1, a = -1; i < u.length; i++) { if (u[i] && !u[i - 1]) a = i; if (!u[i] && u[i - 1] && a > 0) o.push([a, i]); } return o; });
            swings.forEach((o, k) => { steps += o.length; per[k].n += o.length; o.forEach(([a, b], i) => { swing.push(2 * (b - a)); amp.push(10 * Math.hypot(at[k][a][0] - at[k][b][0], at[k][a][1] - at[k][b][1])); if (o[i + 1]) stance.push(2 * (o[i + 1][0] - b)); }); });
            for (let i = 0; i < 800; i++) { frames++; const w = up.map(u => u[i]).join(''), c = up.reduce((p, u) => p + u[i], 0); if (w === '100110' || w === '011001') tri++; if (c === 2) tetra++; }
            for (const g of [[0, 3, 4], [1, 2, 5]]) for (const [a, b] of swings[g[0]]) {
                const near = g.slice(1).map(k => swings[k].reduce((p, o) => { const ov = Math.min(o[1], b) - Math.max(o[0], a); return ov > p[0] ? [ov, o] : p; }, [0, null])[1]);
                if (near.some(o => !o)) { not++; continue; }
                const all = [[a, b], ...near], t2 = Math.min(...all.map(o => o[1])) - Math.max(...all.map(o => o[0])), t1 = Math.max(...all.map(o => o[1])) - Math.min(...all.map(o => o[0]));
                if (t2 > 0) tcs.push(t2 / t1); else not++;
            }
            for (let i = 0; i + 1 < swings[0].length; i++) { const [a] = swings[0][i], T = swings[0][i + 1][0] - a; swings.forEach((o, k) => { for (const [b] of o) if (b >= a && b < a + T) phase[k].push((b - a) / T * 2 * Math.PI); }); }
        }
        if (process.env.LEGS) console.log(names.map((k, i) => `${k} ${r(per[i].n / 1.6 / N)}/s, moves ${r(per[i].fast * 100 / per[i].all, 0)}% of the time on the table, load ${r(per[i].load / per[i].on, 2)}`).join(' | '));      // slips
        const ph = phase.map(p => { const c = mean(p.map(Math.cos)), q = mean(p.map(Math.sin)); return `${Math.round((Math.atan2(q, c) * 57.3 + 360) % 360)}\u00b0 (R ${r(Math.hypot(c, q), 2)})`; });
        console.log(`${a1.split('/').pop()} asked ${10 * speed} mm/s, went ${r(10 * v)}: steps/s ${r(steps / 6 / 1.6 / N)}, swing ms ${q3(swing)}, stance ms ${q3(stance)}, amplitude mm ${q3(amp, 2)}, tripod steps ${Math.round(100 * tcs.length / (tcs.length + not))}%, TCS ${q3(tcs, 2)}, tripod frames ${Math.round(100 * tri / frames)}%, two legs up ${Math.round(100 * tetra / frames)}%, phase ${names.map((k, i) => `${k} ${ph[i]}`).join(', ')}`);
    }
} else {
    const N = +(a1 || 20); let seed = +(a2 || 1); const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
    const b = fs.readFileSync('policy/fly.bin'), F = new Flyer(mujoco, m, d, JSON.parse(fs.readFileSync('policy/fly.json')), new WasmPolicy(new WebAssembly.Instance(wasm).exports, new Float32Array(b.buffer, b.byteOffset, b.length / 4), [104, 256, 2, 12]));
    const L = new Life(mujoco, m, d, W, F); L.rnd = rnd; const fv = F.freev;
    for (const [name, how] of [['voluntary', TAKEOFF], ['escape', ESCAPE]]) {
        const R = { total: [], push: [], speed: [], angle: [], steady: [], roll: [], pitch: [], yaw: [] }; let none = 0;
        for (let i = 0; i < N; i++) {
            const h = (rnd() - 0.5) * 6.2; mujoco.mj_resetData(m, d); m.opt.timestep = 2e-4; W.setState(wm.qpos0); for (const q of F.wq) d.qpos[q] = m.qpos_spring[q];
            d.qpos[f + 3] = Math.cos(h / 2); d.qpos[f + 4] = d.qpos[f + 5] = 0; d.qpos[f + 6] = Math.sin(h / 2); mujoco.mj_forward(m, d); L.startWalking(); L.speed = 0;
            for (let t = 0, T = 0.6 + rnd(); t < T;) t += L.step();
            L.takeOff(how); L.speed = 14; const log = []; let t = 0, lift = 0;
            while (t < 0.4) { t += L.step(); const mid = Math.max(...[2, 3].map(k => (d.xpos[3 * L.feet[k] + 2] < 0.02 ? d.sensordata[L.touch[k]] : 0))), V = [0, 1, 2].map(k => d.qvel[fv + k]); if (mid > 0) lift = t; else if (t - lift > 0.02 && L.mode !== 'raise' && L.mode !== 'push') break; log.push([t, Math.hypot(...V), Math.atan2(V[2], Math.hypot(V[0], V[1])) * 57.3, ...[3, 4, 5].map(k => d.qvel[fv + k] * 57.3)]); }
            const air = log.filter(o => o[0] > lift && o[0] <= lift + 0.002), after = log.filter(o => o[0] > lift && o[0] <= lift + 0.02); if (!air.length || L.mode === 'walk') { none++; continue; }
            const v = air[0][1], start = log.filter(o => o[0] <= lift && o[1] < 0.1 * v).pop();
            R.total.push(1000 * lift); R.push.push(1000 * (lift - (start ? start[0] : 0))); R.speed.push(mean(air.map(o => o[1])) / 100); R.angle.push(mean(air.map(o => o[2]))); R.steady.push(1 - mean(air.map(o => Math.hypot(o[3], o[4], o[5]))) / 30500);
            ['roll', 'pitch', 'yaw'].forEach((k, j) => R[k].push(Math.max(...after.map(o => Math.abs(o[3 + j])))));
        }
        console.log(`${name}: ${N - none} of ${N}; command to lift-off ms ${q3(R.total)}, push ms ${q3(R.push, 1)}, speed m/s ${q3(R.speed, 2)}, angle deg ${q3(R.angle)}, steadiness ${q3(R.steady, 2)}, peak deg/s roll ${q3(R.roll)}, pitch ${q3(R.pitch)}, yaw ${q3(R.yaw)}`);
    }
}
