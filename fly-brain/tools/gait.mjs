// How does it walk? The same measures for any driver of the legs, on the page's body and physics.
//   node tools/gait.mjs <policy | dir with cord.bin> [starts per command] [NUMB=1: the cord feels nothing] [JSON=1]
// speed and turn: means after 0.4 s. step rate: lift-offs per foot and second. swing: share of the time a foot is off the ground.
// tripod: how much better feet of one tripod (front + hind of one side, middle of the other) agree on being up or down than feet of different tripods:
// the mean correlation within tripods minus the mean between them (2 = perfect alternation, 0 = none).
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { loadCord, CordWalker, CONTROL_DT } from '../cord.js';
import { Walker, WasmPolicy } from '../walker.js';
const [who, N = 3] = process.argv.slice(2);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm')), engine = () => new WebAssembly.Instance(wasm).exports;
const mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync('body/meshes')) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`body/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(fs.readFileSync('body/fly.xml', 'utf8'), vfs), d = new mujoco.MjData(m); m.opt.timestep = 2e-4;
const meta = JSON.parse(fs.readFileSync('policy/walk.json'));
let W;
if (who === 'policy') { const b = fs.readFileSync('policy/walk.bin'); W = new Walker(mujoco, m, d, meta, new WasmPolicy(engine(), new Float32Array(b.buffer, b.byteOffset, b.length / 4))); }
else { W = new CordWalker(mujoco, m, d, meta, loadCord(engine(), fs.readFileSync(`${who}/cord.bin`))); if (process.env.NUMB) { const r = W.readLegs.bind(W); W.readLegs = () => r().fill(0); } }
const f = W.freeq, feet = [0, 1, 2, 3, 4, 5].map(k => W.sens.touch[k][0]), corr = (a, b) => {
    const n = a.length, x = a.reduce((s, v) => s + v, 0) / n, y = b.reduce((s, v) => s + v, 0) / n;
    let xy = 0, xx = 0, yy = 0; for (let i = 0; i < n; i++) { xy += (a[i] - x) * (b[i] - y); xx += (a[i] - x) ** 2; yy += (b[i] - y) ** 2; }
    return xx && yy ? xy / Math.sqrt(xx * yy) : 0;
};
const A = [0, 3, 4], tri = k => A.includes(k), wrap = a => Math.atan2(Math.sin(a), Math.cos(a));     // left front, right middle, left hind
let s = 9; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648 - 0.5; };
const rows = [];
for (const [speed, yaw] of [[0, 0], [1, 0], [2, 0], [3, 0], [2, 2], [2, -2]]) {
    const R = { speed, yaw, fell: 0, v: 0, turn: 0, steps: 0, swing: 0, tripod: 0 };
    for (let n = 0; n < N; n++) {
        mujoco.mj_resetData(m, d); W.setState(meta.qpos0);
        for (const q of W.jq) d.qpos[q] += 0.1 * rnd();
        mujoco.mj_forward(m, d); W.cord?.reset(); for (const k in W.buf) W.buf[k].fill(0); W.nbuf = 0; W.setRef(0, 0, 0); W.speed = speed; W.yaw = yaw;
        const up = feet.map(() => []); let h0 = 0, x0 = 0, y0 = 0, path = 0, turn = 0, low = 1;
        for (let i = 0; i < 1000; i++) {
            W.step();
            const q = d.qpos, h = Math.atan2(2 * (q[f + 3] * q[f + 6] + q[f + 4] * q[f + 5]), 1 - 2 * (q[f + 5] ** 2 + q[f + 6] ** 2));
            low = Math.min(low, 1 - 2 * (q[f + 4] ** 2 + q[f + 5] ** 2));
            if (i >= 200) { path += Math.hypot(q[f] - x0, q[f + 1] - y0); turn += wrap(h - h0); feet.forEach((a, k) => up[k].push(d.sensordata[a] > 0.005 ? 0 : 1)); }
            h0 = h; x0 = q[f]; y0 = q[f + 1];
        }
        let same = [], diff = [], lifts = 0;
        for (let a = 0; a < 6; a++) {
            // a lift-off counts if the foot stays up for 6 ms
            for (let i = 1; i + 3 < up[a].length; i++) if (!up[a][i - 1] && up[a][i] && up[a][i + 1] && up[a][i + 2]) lifts++;
            for (let b = 0; b < a; b++) (tri(a) === tri(b) ? same : diff).push(corr(up[a], up[b]));
        }
        const mean = x => x.reduce((p, v) => p + v, 0) / x.length;
        R.fell += low < 0.6; R.v += path / 1.6 / N; R.turn += turn / 1.6 / N; R.steps += lifts / 6 / 1.6 / N; R.swing += mean(up.map(mean)) / N; R.tripod += (mean(same) - mean(diff)) / N;
    }
    rows.push(R);
}
if (process.env.JSON) console.log(JSON.stringify(rows));
else for (const R of rows) console.log(`${who.split('/').pop().padEnd(10)} asked ${R.speed} cm/s ${String(R.yaw).padStart(2)} rad/s: ${R.v.toFixed(2)} cm/s ${R.turn.toFixed(2).padStart(5)} rad/s, ${R.steps.toFixed(1)} steps/s per foot, swing ${(100 * R.swing).toFixed(0)}%, tripod ${R.tripod.toFixed(2)}${R.fell ? `, FELL ${R.fell}/${N}` : ''}`);
