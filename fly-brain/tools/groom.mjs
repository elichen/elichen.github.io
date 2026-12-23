// Does the fly clean itself? Dust on the eyes -> bristle neurons -> brain model -> grooming neurons -> nerve cord -> front legs -> dust gone. The page's own loop (day.js).
//   CORD=<dir> node tools/groom.mjs [trials] [seed] [walk: it is on its way when the dust comes] [wave: a hand comes DELAY s after the dust (0: the fly must jump while it cleans itself)]
//   NODUST=1: no dust, for comparison with wave. CUT=1: the brain's grooming neurons do not reach the cord. STILL=1: the front feet take no dust away
import fs from 'node:fs'; import zlib from 'node:zlib'; import loadMujoco from '@mujoco/mujoco';
import { WasmPolicy } from '../walker.js'; import { legs, withGrooming } from './legs.mjs'; import { Flyer } from '../flyer.js'; import { Day } from '../day.js'; import { addThings } from '../things.js';
const [N = 4, seed = 1, ...how] = process.argv.slice(2), mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync('body/meshes')) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`body/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(addThings(fs.readFileSync('body/fly.xml', 'utf8')), vfs), d = new mujoco.MjData(m);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm')), bytes = zlib.gunzipSync(fs.readFileSync('model/banc.gz')), n = withGrooming(JSON.parse(fs.readFileSync('model/neurons.json')));
const engine = () => new WebAssembly.Instance(wasm).exports, B = engine(), p = B.alloc(bytes.length);
new Uint8Array(B.memory.buffer, p, bytes.length).set(bytes); B.init(p, bytes.length, +seed);
const fp = fs.readFileSync('policy/fly.bin'), W = legs(mujoco, m, d, wasm), F = new Flyer(mujoco, m, d, JSON.parse(fs.readFileSync('policy/fly.json')), new WasmPolicy(engine(), new Float32Array(fp.buffer, fp.byteOffset, fp.length / 4), [104, 256, 2, 12]));
const D = new Day(mujoco, m, d, W, F, B, n, +seed), walk = how.includes('walk'), wave = how.includes('wave'), DELAY = +(process.env.DELAY || 0);
if (process.env.STILL) D.dust.wipe = () => {};
const claw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE.value, 'walker/claw_T1_right'), root = F.root;
const rel = () => { const R = d.xmat, v = [0, 1, 2].map(i => d.site_xpos[3 * claw + i] - d.xpos[3 * root + i]); return R[9 * root + 2] * v[0] + R[9 * root + 5] * v[1] + R[9 * root + 8] * v[2]; };
const mean = a => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length), all = [];
for (let k = 0; k < +N; k++) {
    D.foods = []; D.hunger = 0.1; D.bored = 0; D.goal = null; D.dust.clear(); D.reset(-80, -60, D.rnd() * 6.28); D.calm(); D.putBacks = D.jumps = D.touched = D.grooms = 0;
    const t0 = D.t, quiet = () => { D.hunger = 0.1; D.bored = 0; if (!walk) D.goal = null; };
    while (D.t < t0 + 1) { quiet(); if (walk && !D.goal) D.goal = { x: -80 + 5.5 * Math.cos(D.life.heading()), y: -60 + 5.5 * Math.sin(D.life.heading()), why: 'boredom' }; D.step(); }
    const before = [D.dust.count(0), D.dust.count(1)]; if (!process.env.NODUST) D.throwDust(1); D.fastJumps = 0; const full = [D.dust.count(0), D.dust.count(1)], v0 = D.life.speed;
    let first = null, last = null, time = 0, up = 1, h = [], o = [], stop = null, waved = false, off = null, flew = 0, fell = 0, mode = 'walk', jumpAt = null, busy = null, high = null, nose = null, wipes = []; const t1 = D.t, W0 = D.dust.wiped;
    while (D.t < t1 + (wave ? 1.6 + DELAY : 15)) {
        quiet(); if (wave && !waved && D.t > t1 + DELAY) { waved = true; D.wave([0, 1.2, -1.2][k % 3]); }
        if (process.env.CUT) for (const g of D.groom) g.rate = 0;
        const w = D.dust.wiped; D.step(); if (D.life.mode !== mode) { mode = D.life.mode; if (mode === 'raise' || mode === 'push') { jumpAt ??= D.t - t1 - DELAY; busy ??= D.grooms > 0 && last !== null && D.t - t1 - last < 0.05; } if (mode === 'launch') off ??= D.object?.s; if (mode === 'launch') nose ??= -D.life.pitch() * 57.3; flew += mode === 'fly'; fell += mode === 'getup'; } if (D.dust.wiped > w) wipes.push(D.t - t1);
        if (jumpAt !== null && high === null && D.t > t1 + DELAY + jumpAt + 0.2) high = F.position()[2];
        if (D.life.mode === 'walk') up = Math.min(up, D.life.up());
        if (D.grooming) { first ??= D.t - t1; last = D.t - t1; time += 1e-3; h.push(rel()); o.push(D.oDN1.rate); }
        if (walk && stop === null && D.life.speed === 0) stop = D.t - t1;
    }
    const mid = (Math.max(...h) + Math.min(...h)) / 2; let beats = 0; for (let i = 1; i < h.length; i++) if (h[i] > mid && h[i - 1] <= mid) beats++;
    const r = { bouts: D.grooms, first, last, time, sweeps: beats, hz: beats / (time || 1), reach: h.length ? Math.max(...h) - Math.min(...h) : 0, left: 1 - D.dust.count(0) / (full[0] || 1), right: 1 - D.dust.count(1) / (full[1] || 1), up, putBacks: D.putBacks, jumps: D.jumps, touched: D.touched, off, flew, fell };
    all.push(r);
    console.log(`${k}: ${first === null ? 'no cleaning' : `starts ${(1000 * first).toFixed(0)} ms after the dust, last at ${last.toFixed(1)} s, ${time.toFixed(1)} s in ${r.bouts} bouts, ${beats} sweeps (${r.hz.toFixed(1)}/s, ${r.reach.toFixed(3)} cm)`}; cleaned left ${(100 * r.left).toFixed(0)}% right ${(100 * r.right).toFixed(0)}%, least upright ${up.toFixed(2)}${walk ? `, was walking at ${v0.toFixed(1)} cm/s, stood after ${stop?.toFixed(2)} s` : ''}${wave ? `, jumped ${D.jumps}, flew ${flew}, touched ${D.touched}, hand ${off?.toFixed(1)} cm away as it left, fell ${fell}, ${busy ? 'cleaning' : 'not cleaning'}, jump at ${jumpAt?.toFixed(3)} s ${D.fastJumps ? 'fast' : 'slow'}, nose up ${nose?.toFixed(0)} deg, ${high?.toFixed(2)} cm high 0.2 s later` : ''}, put back ${D.putBacks}, oDN1 while cleaning ${mean(o).toFixed(1)} Hz`);
}
console.log(JSON.stringify(Object.fromEntries(['time', 'bouts', 'hz', 'left', 'right', 'up', 'putBacks', 'jumps', 'touched', 'flew', 'fell'].map(k => [k, +mean(all.map(r => r[k])).toFixed(2)]))));
