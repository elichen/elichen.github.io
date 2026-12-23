// Dust on the eye and the brain model alone, with no body: what the eye's bristle neurons do to the grooming neurons, to oDN1 and to the giant fiber.
//   CORD=<dir with cord.json> node tools/touch.mjs <left | right | front_leg> <Hz,Hz,...> [seeds]
// Each run: 1 s of touch, 1 s more with P9 at 150 Hz, 0.5 s of touch alone, then an object that grows in the right eye for 0.2 s (LC4, LPLC1, LPLC4 at 100 Hz), then 0.5 s with no input.
import fs from 'node:fs'; import zlib from 'node:zlib'; import { withGrooming } from './legs.mjs'; import { ADAPT } from '../day.js';
const [side = 'right', list = '0,20,40,60', seeds = 5] = process.argv.slice(2), n = withGrooming(JSON.parse(fs.readFileSync('model/neurons.json'))), bytes = zlib.gunzipSync(fs.readFileSync('model/banc.gz')), wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));
const cells = side === 'front_leg' ? [...n.feel.legs.T1_left.touch, ...n.feel.legs.T1_right.touch] : n.groom.bristles[side], loom = Object.values(n.looms).flatMap(v => v.right), GF = n.named.DNp01.right, type = i => n.cell_type.names[n.cell_type.index[i]] + ' ' + n.side.names[n.side.index[i]][0];
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
for (const hz of list.split(',').map(Number)) {
    const out = { groom: [], each: n.groom.cells.map(() => 0), walk: [], gf: [], peak: [], spikes: [], after: [] };
    for (let s = 1; s <= +seeds; s++) {
        const w = new WebAssembly.Instance(wasm).exports, p = w.alloc(bytes.length);
        new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes); w.init(p, bytes.length, s); w.set_adaptation(ADAPT.step, ADAPT.tau);
        const count = (sec, each) => { const c = new Map(); let k = 0; for (let t = 0; t < Math.round(sec * 1000); t++) { const m = w.run(10), a = new Uint32Array(w.memory.buffer, w.spikes(), 2 * m); k += m; const now = new Map(); for (let j = 1; j < a.length; j += 2) { c.set(a[j], (c.get(a[j]) || 0) + 1); now.set(a[j], 1); } each?.(now); } return { rate: g => mean(g.map(i => (c.get(i) || 0) / sec)), all: k / sec }; };
        const set = (g, h) => { for (const i of g) w.set_rate(i, h); };
        set(cells, hz); const a = count(1); out.groom.push(a.rate(n.groom.cells)); out.spikes.push(a.all); n.groom.cells.forEach((i, k) => { out.each[k] += a.rate([i]) / +seeds; });
        set(n.life.P9, 150); count(0.3); out.walk.push(count(0.7).rate(n.life.oDN1)); set(n.life.P9, 0); count(0.5);
        set(loom, 100); let r = 0, top = 0; const g = count(0.2, now => { const e = Math.exp(-1 / 50); r = r * e + (1 - e) * 1000 * mean(GF.map(i => now.get(i) || 0)); top = Math.max(top, r); }); out.gf.push(g.rate(GF)); out.peak.push(top); set(loom, 0); set(cells, 0);
        count(0.3); out.after.push(count(0.2).rate(n.groom.cells));
    }
    console.log(`${side} ${hz} Hz on ${cells.length} cells: grooming neurons ${mean(out.groom).toFixed(1)} Hz (${n.groom.cells.map((i, k) => `${type(i)} ${out.each[k].toFixed(0)}`).join(', ')}); oDN1 with P9 ${mean(out.walk).toFixed(1)}; right giant fiber on a loom ${mean(out.gf).toFixed(0)} Hz, filtered peak ${mean(out.peak).toFixed(0)}, past 30 Hz in ${out.peak.filter(x => x > 30).length} of ${seeds}; grooming after ${mean(out.after).toFixed(1)} Hz; ${(mean(out.spikes) / 1000).toFixed(0)}k spikes/s`);
}
