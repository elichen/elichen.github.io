// The search after sugar, in the whole loop (day.js, search.js): a hungry fly stands on a drop that is almost empty, eats the rest, and searches. The loops against the recordings.
//   CORD=<dir> node tools/search.mjs [trials] [seed]      one line of JSON for each search. Far from the things on the table; no other sugar
import fs from 'node:fs'; import zlib from 'node:zlib'; import loadMujoco from '@mujoco/mujoco';
import { WasmPolicy } from '../walker.js'; import { legs, withGrooming } from './legs.mjs'; import { Flyer } from '../flyer.js'; import { Day } from '../day.js'; import { addThings } from '../things.js';
const [N = 4, seed = 1] = process.argv.slice(2), mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync('body/meshes')) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`body/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(addThings(fs.readFileSync('body/fly.xml', 'utf8')), vfs), d = new mujoco.MjData(m);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm')), bytes = zlib.gunzipSync(fs.readFileSync('model/banc.gz')), n = withGrooming(JSON.parse(fs.readFileSync('model/neurons.json')));
const engine = () => new WebAssembly.Instance(wasm).exports, B = engine(), p = B.alloc(bytes.length);
new Uint8Array(B.memory.buffer, p, bytes.length).set(bytes); B.init(p, bytes.length, +seed);
const fp = fs.readFileSync('policy/fly.bin'), W = legs(mujoco, m, d, wasm), F = new Flyer(mujoco, m, d, JSON.parse(fs.readFileSync('policy/fly.json')), new WasmPolicy(engine(), new Float32Array(fp.buffer, fp.byteOffset, fp.length / 4), [104, 256, 2, 12]));
const D = new Day(mujoco, m, d, W, F, B, n, +seed), r1 = x => +x.toFixed(1);
D.onTable = () => true; for (let k = 0; k < 50; k++) D.rnd();      // small seeds start alike
for (let k = 0; k < +N; k++) {
    D.foods = []; D.hunger = 0.5; D.bored = 0; D.goal = D.search = null; D.dust.clear(); D.throwDust = () => {}; D.reset(-80, -60, D.rnd() * 6.28); D.calm(); D.putBacks = D.jumps = D.getUps = 0;
    while (D.t < 1) { D.goal = null; D.bored = 0; D.step(); }
    const x = d.geom_xpos[3 * D.lobe], y = d.geom_xpos[3 * D.lobe + 1], t0 = D.t; D.addFood(x, y, 0.45, 0.03); D.hunger = 0.9;
    while (!D.search && D.t < t0 + 20) D.step();
    if (!D.search) { console.log(JSON.stringify({ k, search: false, hunger: r1(D.hunger), up: r1(D.life.up()) })); continue; }
    const S = D.search, home = [...S.place], t1 = D.t, out = [], back = []; let far = 0, near = null, leg = S.out, moving = 0, up = 1;
    while (D.search === S && D.t < t1 + 200) {
        D.step(); const p = F.position(), l = Math.hypot(p[0] - home[0], p[1] - home[1]); up = Math.min(up, D.life.up()); moving += 1e-3 * (D.life.speed > 0.3);
        if (S.out !== leg) { if (leg) { out.push(r1(far / 0.25)); near = 99; } else { if (near !== null) back.push(r1(near * 10)); far = 0; } leg = S.out; }
        far = Math.max(far, l); if (near !== null) near = Math.min(near, l);
    }
    const q = [...back].sort((a, b) => a - b);
    console.log(JSON.stringify({ k, search: true, seconds: r1(D.t - t1), walked_cm: r1(S.walked), planned_cm: r1(S.enough), loops_body_lengths: out, back_mm: back, back_median_mm: q[q.length >> 1], remembered_place_off_mm: r1(10 * Math.hypot(S.home[0] - home[0], S.home[1] - home[1])), least_up: +up.toFixed(2), putBacks: D.putBacks, getUps: D.getUps, jumps: D.jumps }));
}
