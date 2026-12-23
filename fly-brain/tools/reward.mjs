// Does taste reach the dopamine neurons? The brain model alone, no body. PAM neurons signal reward in real flies (sugar), PPL1 neurons mostly punishment.
//   CORD=<dir with cord.json> node tools/reward.mjs [seeds]
// Each run: 2 s of one input; the table gives the firing of each group in the last 1.5 s.
import fs from 'node:fs'; import zlib from 'node:zlib'; import { withGrooming } from './legs.mjs'; import { ADAPT } from '../day.js';
const seeds = +(process.argv[2] || 3), n = withGrooming(JSON.parse(fs.readFileSync('model/neurons.json'))), bytes = zlib.gunzipSync(fs.readFileSync('model/banc.gz')), wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));
const T = n.cell_type.names, at = re => { const o = []; n.cell_type.index.forEach((k, i) => { if (re.test(T[k])) o.push(i); }); return o; };
const PAM = at(/^PAM/), PPL = at(/^PPL1/), MBON = at(/^MBON/), KC = at(/^KC/), feet = [...n.feel.legs.T1_left.touch, ...n.feel.legs.T1_right.touch], loom = Object.values(n.looms).flatMap(v => v.right);
const inputs = [['nothing', [], 0], ['sugar 50', n.life.sugar, 50], ['sugar 100', n.life.sugar, 100], ['sugar 150', n.life.sugar, 150], ['touch, front feet 60', feet, 60], ['touch, right eye 60', n.groom.bristles.right, 60], ['walk (P9) 150', n.life.P9, 150], ['object, right eye 100', loom, 100], ['PAM themselves 40', PAM, 40]];
console.log(`${PAM.length} PAM, ${PPL.length} PPL1, ${MBON.length} MBON, ${KC.length} Kenyon cells`);
for (const [name, cells, hz] of inputs) {
    const c = new Map(); let all = 0;
    for (let s = 1; s <= seeds; s++) {
        const w = new WebAssembly.Instance(wasm).exports, p = w.alloc(bytes.length);
        new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes); w.init(p, bytes.length, s); w.set_adaptation(ADAPT.step, ADAPT.tau);
        for (const i of cells) w.set_rate(i, hz);
        for (let t = 0; t < 2000; t++) { const m = w.run(10); if (t < 500) continue; all += m; const a = new Uint32Array(w.memory.buffer, w.spikes(), 2 * m); for (let j = 1; j < a.length; j += 2) c.set(a[j], (c.get(a[j]) || 0) + 1); }
    }
    const hzOf = i => (c.get(i) || 0) / 1.5 / seeds, mean = g => g.reduce((x, i) => x + hzOf(i), 0) / g.length, by = {};
    for (const i of [...PAM, ...PPL]) { const k = T[n.cell_type.index[i]] + ' ' + n.side.names[n.side.index[i]][0]; (by[k] ??= []).push(hzOf(i)); }
    const top = Object.entries(by).map(([k, v]) => [k, v.reduce((x, y) => x + y, 0) / v.length, v.filter(x => x > 1).length, v.length]).filter(x => x[2]).sort((x, y) => y[1] - x[1]).slice(0, 7);
    console.log(`${name.padEnd(24)} PAM ${mean(PAM).toFixed(2)} Hz (${PAM.filter(i => hzOf(i) > 1).length} fire), PPL1 ${mean(PPL).toFixed(2)}, MBON ${mean(MBON).toFixed(2)}, KC ${mean(KC).toFixed(2)}, MN9 ${mean(n.life.MN9).toFixed(1)}, ${(all / 1.5 / seeds / 1000).toFixed(1)}k spikes/s | ${top.map(x => `${x[0]} ${x[1].toFixed(1)} Hz ${x[2]}/${x[3]}`).join(', ')}`);
}
