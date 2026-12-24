// Does BANC's optic-lobe wiring separate an approaching hand from receding, translating, rotating, dimming, stationary
// and spatially shuffled motion? Uses the shipped Eye (eye.js) and brain settings (day.js), with no body.
//   node tools/vision_controls.mjs [seeds]
import fs from 'node:fs';
import zlib from 'node:zlib';
import { Eye, hitBox, SILENCED_NAN } from '../eye.js';
import { ADAPT, SLOW_DNP04, SLOW_DNP11 } from '../day.js';
import { HAND } from '../things.js';

const nSeeds = +(process.argv[2] || 8);
const neurons = JSON.parse(fs.readFileSync('model/neurons.json', 'utf8'));
const bytes = zlib.gunzipSync(fs.readFileSync('model/banc.gz'));
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));

const typeIdx = name => neurons.cell_type.names.indexOf(name);
const sideOf = i => neurons.side.names[neurons.side.index[i]];
const typed = (...names) => {
    const ks = names.map(typeIdx);
    return neurons.cell_type.index.flatMap((v, i) => (ks.includes(v) ? [i] : []));
};

const TTM = new Set(typed('tergotrochanter_extensor_TT', 'tergotrochanter_extensor_TT_PDMN'));
const GF = neurons.life.GF, PSI = typed('PSI'), DLM = typed('DLM1-4', 'DLM5');
const LPLC2_L = neurons.life.LPLC2.left, LPLC2_R = neurons.life.LPLC2.right;
const LC4_L = neurons.looms.LC4.left, LC4_R = neurons.looms.LC4.right;
const [ID04L] = neurons.named.DNp04.left, [ID04R] = neurons.named.DNp04.right;
const [ID11L] = neurons.named.DNp11.left, [ID11R] = neurons.named.DNp11.right;
const [ID03L] = neurons.named.DNp03.left, [ID03R] = neurons.named.DNp03.right;

function makeBrain(seed) {
    const w = new WebAssembly.Instance(wasm).exports, p = w.alloc(bytes.length);
    new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes);
    w.init(p, bytes.length, seed);
    w.set_adaptation(ADAPT.step, ADAPT.tau);
    for (const i of SILENCED_NAN) w.set_silenced(i, true);
    for (const g of GF) {
        for (const h of GF) if (h !== g) w.link(g, h, 2);
        for (const t of TTM) if (sideOf(t) === sideOf(g)) w.link(g, t, 8);
        for (const q of PSI) w.link(g, q, 5);
    }
    for (const q of PSI) for (const m of DLM) if (sideOf(m) !== sideOf(q)) w.link(q, m, 9);
    return w;
}

const STOPS = 7, BRAKE = 4, HOLD = 0.6, FAN = 0.3, FAN_HZ = 3;
function handAxes(from, a, t, swish = true) {
    const g = swish ? FAN * Math.sin(2 * Math.PI * FAN_HZ * t) : 0, tg = [-Math.sin(a), Math.cos(a), 0];
    const x = tg.map((v, i) => Math.cos(g) * v + Math.sin(g) * from[i]);
    const z = from.map((v, i) => Math.cos(g) * v - Math.sin(g) * tg[i]);
    const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    return [...x, ...y, ...z];
}

function makeStim(kind, { fromSide = 0, speed = 30, degPerSec = 55 } = {}) {
    const head = [0, 0, 0.15], aim = [0, 0, 0.15 + HAND.half[1]], up = 0.1, a = fromSide;
    const from = [Math.cos(up) * Math.cos(a), Math.cos(up) * Math.sin(a), Math.sin(up)];
    const deg = s => 2 * Math.atan2(HAND.half[1], Math.max(s - HAND.half[2], 0.5)) * 180 / Math.PI;
    if (kind === 'wave') {
        let s = 30, held = 0;
        const traj = [];
        for (let ms = 0; ms <= 2500; ms++) {
            traj.push(s);
            if (s > STOPS + 0.05) s -= speed * Math.min(1, Math.sqrt((s - STOPS) / BRAKE)) * 0.001;
            else { held += 0.001; if (held > HOLD) break; }
        }
        const dur = traj.length * 0.001;
        return {
            dur, deg: t => deg(traj[Math.min(traj.length - 1, Math.floor(t * 1000))]),
            cm: t => traj[Math.min(traj.length - 1, Math.floor(t * 1000))],
            lum: (t, dx, dy, dz) => {
                if (t > dur) return 1;
                const sNow = traj[Math.min(traj.length - 1, Math.max(0, Math.floor(t * 1000)))];
                const at = aim.map((v, i) => v + sNow * from[i]);
                return hitBox(head[0], head[1], head[2], dx, dy, dz, at, handAxes(from, a, Math.max(0, t), true), HAND.half) ? 0.18 : 1;
            },
        };
    }
    if (kind === 'recede') {
        const dur = 0.85;
        return {
            dur, deg: t => deg(Math.min(30, STOPS + speed * Math.max(0, t))), cm: t => Math.min(30, STOPS + speed * Math.max(0, t)),
            lum: (t, dx, dy, dz) => {
                if (t > dur) return 1;
                const sNow = t < 0 ? STOPS : Math.min(30, STOPS + speed * t), at = aim.map((v, i) => v + sNow * from[i]);
                return hitBox(head[0], head[1], head[2], dx, dy, dz, at, handAxes(from, a, 0, false), HAND.half) ? 0.18 : 1;
            },
        };
    }
    if (kind === 'translate') {
        const span = 90, dur = span / degPerSec, d = 16;
        return {
            dur, deg: () => deg(d), cm: () => d,
            lum: (t, dx, dy, dz) => {
                if (t > dur) return 1;
                const az = (-115 + span * Math.max(0, Math.min(1, t / dur))) * Math.PI / 180;
                const fr = [Math.cos(up) * Math.cos(az), Math.cos(up) * Math.sin(az), Math.sin(up)];
                return hitBox(head[0], head[1], head[2], dx, dy, dz, aim.map((v, i) => v + d * fr[i]), handAxes(fr, az, 0, false), HAND.half) ? 0.18 : 1;
            },
        };
    }
    if (kind === 'stationary') {
        const dur = 0.85, d = 14, at = aim.map((v, i) => v + d * from[i]), axes = handAxes(from, a, 0, false);
        return { dur, deg: () => deg(d), cm: () => d, lum: (t, dx, dy, dz) => hitBox(head[0], head[1], head[2], dx, dy, dz, at, axes, HAND.half) ? 0.18 : 1 };
    }
    if (kind === 'dimming') {
        const dur = 0.6;
        return { dur, deg: () => 180, cm: () => 0, lum: t => t <= 0 ? 1 : t <= 0.5 ? 1 - 0.82 * (t / 0.5) : t <= dur ? 0.18 : 1 };
    }
    if (kind === 'rotation') {
        const dur = 0.7, om = degPerSec * Math.PI / 180;
        return { dur, deg: () => 180, cm: () => 0, lum: (t, dx, dy) => Math.sin(5 * (Math.atan2(dy, dx) + (t > 0 ? om * Math.min(t, dur) : 0))) > 0 ? 0.95 : 0.22 };
    }
    throw new Error(kind);
}

const CASES = [
    ['Wave right 30 cm/s',           makeStim('wave', { fromSide: -1.2, speed: 30 }), () => ({})],
    ['Wave front 30 cm/s',           makeStim('wave', { fromSide:  0.0, speed: 30 }), () => ({})],
    ['Wave left 30 cm/s',            makeStim('wave', { fromSide: +1.2, speed: 30 }), () => ({})],
    ['Shuffle right 30 cm/s',        makeStim('wave', { fromSide: -1.2, speed: 30 }), s => ({ shuffleSeed: 100 + s })],
    ['Shuffle front 30 cm/s',        makeStim('wave', { fromSide:  0.0, speed: 30 }), s => ({ shuffleSeed: 200 + s })],
    ['Shuffle left 30 cm/s',         makeStim('wave', { fromSide: +1.2, speed: 30 }), s => ({ shuffleSeed: 300 + s })],
    ['Receding hand right 30 cm/s',  makeStim('recede', { fromSide: -1.2, speed: 30 }), () => ({})],
    ['Receding hand front 30 cm/s',  makeStim('recede', { fromSide:  0.0, speed: 30 }), () => ({})],
    ['Translating hand 55 deg/s',    makeStim('translate', { degPerSec: 55 }), () => ({})],
    ['Translating hand 120 deg/s',   makeStim('translate', { degPerSec: 120 }), () => ({})],
    ['Stationary hand 14 cm',        makeStim('stationary', { fromSide: -1.2 }), () => ({})],
    ['Whole-eye dimming',            makeStim('dimming'), () => ({})],
    ['Whole-field yaw 115 deg/s',    makeStim('rotation', { degPerSec: 115 }), () => ({})],
    ['Whole-field yaw 230 deg/s',    makeStim('rotation', { degPerSec: 230 }), () => ({})],
];

const avg = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
const a50 = Math.exp(-0.001 / 0.05);

for (const [label, stim, optsFn] of CASES) {
    let jumps = 0, fast = 0;
    const degs = [], lplc2 = [], lc4 = [], pk04 = [], pk11 = [], pk03L = [], pk03R = [], tails = [];
    const stimMs = Math.round(stim.dur * 1000), totalMs = stimMs + 400;
    for (let s = 1; s <= nSeeds; s++) {
        const brain = makeBrain(s), eye = new Eye(optsFn(s));
        eye.reset(brain, (x, y, z) => stim.lum(-0.01, x, y, z));
        const counts = new Uint32Array(neurons.count);
        let f04L = 0, f04R = 0, f11L = 0, f11R = 0, f03L = 0, f03R = 0;
        let m04 = 0, m11 = 0, m03L = 0, m03R = 0, trig = null, isFast = false, tail = 0, cleared = false;
        for (let ms = 0; ms < totalMs; ms++) {
            const t = ms * 0.001;
            if (ms % 10 === 0) {
                if (ms < stimMs) eye.step(brain, (x, y, z) => stim.lum(t, x, y, z), true);
                else if (!cleared) { cleared = true; eye.clear(brain); }
            }
            const m = brain.run(10), sp = new Uint32Array(brain.memory.buffer, brain.spikes(), 2 * m);
            let c04L = 0, c04R = 0, c11L = 0, c11R = 0, c03L = 0, c03R = 0;
            for (let j = 1; j < sp.length; j += 2) {
                const id = sp[j];
                if (ms < stimMs) {
                    counts[id]++;
                    if (TTM.has(id)) { if (!trig) trig = stim.deg(t); isFast = true; }
                    if (id === ID04L) c04L++; else if (id === ID04R) c04R++;
                    else if (id === ID11L) c11L++; else if (id === ID11R) c11R++;
                    else if (id === ID03L) c03L++; else if (id === ID03R) c03R++;
                } else if (ms >= totalMs - 250) tail++;
            }
            if (ms < stimMs) {
                f04L = f04L * a50 + (1 - a50) * c04L * 1000; f04R = f04R * a50 + (1 - a50) * c04R * 1000;
                f11L = f11L * a50 + (1 - a50) * c11L * 1000; f11R = f11R * a50 + (1 - a50) * c11R * 1000;
                f03L = f03L * a50 + (1 - a50) * c03L * 1000; f03R = f03R * a50 + (1 - a50) * c03R * 1000;
                m04 = Math.max(m04, f04L, f04R); m11 = Math.max(m11, f11L, f11R);
                m03L = Math.max(m03L, f03L); m03R = Math.max(m03R, f03R);
                if (!trig && (Math.max(f04L, f04R) > SLOW_DNP04 || Math.max(f11L, f11R) > SLOW_DNP11)) trig = stim.deg(t);
            }
        }
        if (trig !== null) { jumps++; if (isFast) fast++; degs.push(trig); }
        const rateOf = arr => arr.reduce((p, i) => p + counts[i] / stim.dur, 0) / arr.length;
        lplc2.push(Math.max(rateOf(LPLC2_L), rateOf(LPLC2_R)));
        lc4.push(Math.max(rateOf(LC4_L), rateOf(LC4_R)));
        pk04.push(m04); pk11.push(m11); pk03L.push(m03L); pk03R.push(m03R); tails.push(tail / 0.25);
    }
    console.log(
        `${label.padEnd(28)} | jumps ${String(jumps).padStart(2)}/${nSeeds} (fast ${String(fast).padStart(2)}) ` +
        `at ${(degs.length ? avg(degs).toFixed(0) + ' deg' : '-').padStart(6)} | ` +
        `LPLC2 ${avg(lplc2).toFixed(1)} Hz  LC4 ${avg(lc4).toFixed(1)} Hz  ` +
        `DNp04 ${avg(pk04).toFixed(0)}  DNp11 ${avg(pk11).toFixed(0)}  DNp03 ${avg(pk03L).toFixed(0)}/${avg(pk03R).toFixed(0)}  ` +
        `tail ${avg(tails).toFixed(0)}/s`
    );
}
