// Runs the brain + nerve cord model and the fly's day (day.js) together, paced to real time, and posts spikes and the world to the page.
// In: {type: 'wave', side} | {type: 'food', x, y} | {type: 'dust'} | {type: 'reset'} | {type: 'pause', on} | {type: 'slow', on}
import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.14.0/mujoco.js';
import { Day } from './day.js';
import { loadRetina } from './eye.js';
import { WasmPolicy } from './walker.js';
import { loadCord, CordWalker } from './cord.js';
import { Flyer } from './flyer.js';
import { addThings } from './things.js';

const MODEL_FILES = 'https://huggingface.co/elichen77/personal-site-models/resolve/d72ed728868d25fd00c349240255464da96f5e9b/fly-brain/';

const BUDGET = 25, STEP = 1e-4, SLOW = 0.02, BLUR = 12, BLUR_EVERY = 2, EYE_EVERY_MS = 66, MOTION_FULL = 1.1;
let timeScale = 1, wings = [], ring = null, ringAt = 0, ctrlCount = 0, eyeAt = -1e9;
let cordCells = null, inCord = null, usual = null;   // the nerve cord's cells (their numbers in the whole model), and each one's average activity over the last half second
let w = null, day = null, paused = false, dirty = false, clockStart = 0, simStart = 0, samples = [], spikeTotal = 0, spikeRate = 0;

const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r; };

async function load() {
    const names = await get('body/manifest.json').then(r => r.json());
    const xml = await get('body/fly.xml').then(r => r.text());
    const files = {};
    await Promise.all(names.map(async n => { files[n] = new Uint8Array(await get(`body/meshes/${n}`).then(r => r.arrayBuffer())); }));
    const [bin, res, retRes, neurons, wm, fm, cb, cj, fp, mujoco] = await Promise.all([
        get('engine.wasm').then(r => r.arrayBuffer()), get(MODEL_FILES + 'model/banc.gz'), get(MODEL_FILES + 'model/retina.gz'), get(MODEL_FILES + 'model/neurons.json').then(r => r.json()),
        get(MODEL_FILES + 'policy/walk.json').then(r => r.json()), get(MODEL_FILES + 'policy/fly.json').then(r => r.json()),
        get(MODEL_FILES + 'model/cord.bin').then(r => r.arrayBuffer()), get(MODEL_FILES + 'model/cord.json').then(r => r.json()), get(MODEL_FILES + 'policy/fly.bin').then(r => r.arrayBuffer()), loadMujoco(),
    ]);
    const total = Number(res.headers.get('content-length')) || 28729403;
    let loaded = 0;
    const counted = res.body.pipeThrough(new TransformStream({ transform(c, ctl) { loaded += c.length; postMessage({ type: 'progress', loaded, total }); ctl.enqueue(c); } }));
    const [bytes, retBytes] = await Promise.all([
        new Response(counted.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer().then(b => new Uint8Array(b)),
        new Response(retRes.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer().then(b => new Uint8Array(b)),
    ]);
    postMessage({ type: 'building' });
    const module = await WebAssembly.compile(bin);
    const fresh = () => new WebAssembly.Instance(module).exports;
    w = fresh();
    const p = w.alloc(bytes.length);
    new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes);
    const n = w.init(p, bytes.length, (Math.random() * 2 ** 32) >>> 0);
    loadRetina(w, retBytes);
    const vfs = new mujoco.MjVFS();
    for (const [name, b] of Object.entries(files)) vfs.addBuffer(name, b);
    const m = mujoco.MjModel.from_xml_string(addThings(xml), vfs), d = new mujoco.MjData(m);
    vfs.delete();
    cordCells = Uint32Array.from(cj.index); inCord = new Uint8Array(n); for (const i of cordCells) inCord[i] = 1; usual = new Float32Array(cordCells.length);
    const walker = new CordWalker(mujoco, m, d, wm, loadCord(fresh(), new Uint8Array(cb)));
    const flyer = new Flyer(mujoco, m, d, fm, new WasmPolicy(fresh(), new Float32Array(fp), [104, 256, 2, 12]));
    if (cj.groom) neurons.groom = { cells: cj.groom, bristles: cj.eye_bristles };
    day = new Day(mujoco, m, d, walker, flyer, w, neurons, (Math.random() * 2 ** 32) >>> 0);
    day.newDay();
    const body = n2 => mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY.value, n2), wb = [body('walker/wing_left'), body('walker/wing_right')];
    for (let g = 0; g < m.ngeom; g++) if (m.geom_group[g] <= 2 && wb.includes(m.geom_bodyid[g])) wings.push(g);
    ring = new Float64Array(BLUR * wings.length * 12);
    day.onControl = () => {
        if (++ctrlCount % BLUR_EVERY) return;
        let o = ringAt * wings.length * 12;
        const px = d.geom_xpos, mx = d.geom_xmat;
        for (const g of wings) {
            for (let i = 0; i < 3; i++) ring[o++] = px[3 * g + i];
            for (let i = 0; i < 9; i++) ring[o++] = mx[9 * g + i];
        }
        ringAt = (ringAt + 1) % BLUR;
    };
    postMessage({ type: 'body', ...describe(mujoco, m), wings, blurCopies: BLUR, pattern: fm.pattern, dust: { geom: day.dust.geom, at: day.dust.at } });
    postMessage({ type: 'cord', cells: cordCells, groom: cj.groom || [] });
    postMessage({ type: 'ready', n });
    restart();
    tick();
}

function describe(mujoco, m) {
    const geoms = [], meshes = {};
    for (let g = 0; g < m.ngeom; g++) {
        const name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM.value, g);
        if (m.geom_group[g] > 2 || m.geom_type[g] === 0 || name === 'looming') continue;   // the dodge test's sphere, parked under the table in the model; the page draws the visitor's hand
        const mat = m.geom_matid[g];
        const rgba = mat >= 0 ? Array.from(m.mat_rgba.slice(4 * mat, 4 * mat + 4)) : Array.from(m.geom_rgba.slice(4 * g, 4 * g + 4));
        const mesh = m.geom_type[g] === 7 ? m.geom_dataid[g] : -1;
        if (mesh >= 0 && !meshes[mesh]) {
            const v0 = m.mesh_vertadr[mesh], nv = m.mesh_vertnum[mesh], f0 = m.mesh_faceadr[mesh], nf = m.mesh_facenum[mesh];
            meshes[mesh] = { vert: Float32Array.from(m.mesh_vert.slice(3 * v0, 3 * (v0 + nv))), face: Uint32Array.from(m.mesh_face.slice(3 * f0, 3 * (f0 + nf))) };
        }
        geoms.push({ g, type: m.geom_type[g], size: Array.from(m.geom_size.slice(3 * g, 3 * g + 3)), mesh, rgba, name });
    }
    return { geoms, meshes };
}

const now = () => day.t;
function restart() { clockStart = performance.now(); simStart = now(); eyeAt = -1e9; }

// behind real time, go on at once: a timer here would give away about a quarter of the CPU. A message, not a timer, so that clicks still get through.
const soon = new MessageChannel();
soon.port1.onmessage = () => tick();

// How far each cord cell is above its own recent average, 0 to 255. While the cord moves the legs, the page shows this for its cells and not the spikes that the
// whole-brain model makes for the same cells, which move nothing.
let cordAt = 0;
function cordGlow() {
    const r = day.W.cord.rates(), out = new Uint8Array(r.length), k = Math.min(1, Math.max(0, now() - cordAt) / 0.5);
    cordAt = now();
    for (let i = 0; i < r.length; i++) { out[i] = 255 * Math.min(1, Math.max(0, r[i] - usual[i])); usual[i] += k * (r[i] - usual[i]); }
    return out;
}

function tick() {
    let behind = false;
    if (!paused || dirty) {   // a change made while paused still shows
        dirty = false;
        const start = performance.now();
        const target = simStart + timeScale * (start - clockStart) / 1000;
        const out = [];
        while (!paused && now() + 10 * STEP <= target + 1e-9 && performance.now() - start < BUDGET) {
            const s = day.step();
            if (s.length) out.push(s);
        }
        const lag = target - now();
        behind = !paused && lag > 10 * STEP;
        if (lag > 0.25 * timeScale) simStart -= lag;
        const real = performance.now();
        for (const p of out) spikeTotal += p.length / 2;
        samples.push([real, now(), spikeTotal]);
        while (samples.length > 2 && real - samples[0][0] > 1000) samples.shift();
        const [r0, s0, n0] = samples[0];
        if (now() > s0) spikeRate = (spikeTotal - n0) / (now() - s0);   // per simulated second; paused, the last value stays
        const speed = real > r0 ? (now() - s0) / ((real - r0) / 1000) / timeScale : 1;
        const walking = day.life.mode === 'walk', cord = walking ? cordGlow() : null;
        let len = 0;
        for (const p of out) len += p.length;
        let spikes = new Uint32Array(len), o = 0;
        for (const p of out) for (let k = 0; k < p.length; k += 2) if (!walking || !inCord[p[k + 1]]) { spikes[o++] = p[k]; spikes[o++] = p[k + 1]; }
        spikes = spikes.slice(0, o);
        const d = day.data, xpos = Float64Array.from(d.geom_xpos), xmat = Float64Array.from(d.geom_xmat), blur = ring.slice(), L = day.life;
        const flapping = L.mode === 'launch' || L.mode === 'fly' || L.mode === 'descend';
        const transfer = [spikes.buffer, xpos.buffer, xmat.buffer, blur.buffer];
        let eye = null;
        if (real - eyeAt >= EYE_EVERY_MS) {
            eyeAt = real;
            const lumF = new Float32Array(w.memory.buffer, w.retina_lum(), 1382);
            const motF = new Float32Array(w.memory.buffer, w.retina_motion(), 1382 * 4);
            const lum = new Uint8Array(1382), motion = new Uint8Array(1382 * 4);
            for (let i = 0; i < 1382; i++) lum[i] = Math.round(255 * Math.min(1, Math.max(0, lumF[i])));
            for (let i = 0; i < 1382 * 4; i++) motion[i] = Math.round(255 * Math.min(1, Math.max(0, motF[i] / MOTION_FULL)));
            eye = { lum, motion };
            transfer.push(lum.buffer, motion.buffer);
        }
        postMessage({ type: 'spikes', spikes, cord, eye, t: now(), speed, spikeRate, xpos, xmat, fly: day.F.position(),
            mode: L.mode, perched: L.mode === 'walk' && L.floor > 0, hunger: day.hunger, bored: day.bored, goal: day.goal && { x: day.goal.x, y: day.goal.y, why: day.goal.why }, eating: !!day.eating, cleaning: !!day.grooming, heading: L.heading(), dust: Uint8Array.from(day.dust.born, b => b >= 0),
            foods: day.foods.map(f => [f.x, f.y, f.r, f.amount]), hand: day.object && { at: day.object.at, axes: day.object.axes },
            rates: { oDN1: day.oDN1.rate, GF: day.GF.rate, slow: Math.max(day.slowL.rate, day.slowR.rate), MN9: day.mouth.MN9.rate, dnL: day.dnL.rate, dnR: day.dnR.rate, groom: day.groom.reduce((s, g) => s + g.rate, 0) / (day.groom.length || 1) },
            counts: { putBacks: day.putBacks || 0, getUps: day.getUps || 0, jumps: day.jumps || 0, grooms: day.grooms || 0 }, blur: timeScale === 1 && flapping ? blur : null, slow: timeScale < 1, flapping, wingHz: day.F.freq }, transfer);
    }
    if (behind) soon.port2.postMessage(0); else setTimeout(tick, 8);
}

onmessage = e => {
    const m = e.data;
    if (!w) return;
    dirty = true;
    if (m.type === 'wave' && !day.object) day.wave(m.side);   // one at a time: a second click must not teleport the hand
    if (m.type === 'food') day.addFood(m.x, m.y);
    if (m.type === 'dust') day.throwDust();
    if (m.type === 'slow') { timeScale = m.on ? SLOW : 1; samples = []; restart(); }
    if (m.type === 'pause') { paused = m.on; samples = []; restart(); }
    if (m.type === 'reset') { day.newDay(); samples = []; restart(); }
};

load().catch(err => { console.error(err); postMessage({ type: 'error', message: err?.message || String(err) }); });
