// The engine's nerve cord vs PyTorch (training/cord/export.py writes cord_ref.json), then alone on the body.
//   node tools/cord_parity.mjs <dir with cord.bin, cord_ref.json> [seconds]
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { loadCord, CordWalker, CONTROL_DT } from '../cord.js';
const dir = process.argv[2], T = +(process.argv[3] || 2);
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));
const cord = loadCord(new WebAssembly.Instance(wasm).exports, fs.readFileSync(`${dir}/cord.bin`));
const ref = JSON.parse(fs.readFileSync(`${dir}/cord_ref.json`));
let worst = 0;
ref.feel.forEach((legs, t) => {
    const f = new Float32Array(66);
    legs.forEach((x, k) => { f.set(x, 11 * k); f[11 * k + 10] = Math.abs(x[7]); });
    const [speed, turn, ...g] = ref.cmd[t], u = cord.step(f, speed, turn, g);
    for (let i = 0; i < 48; i++) worst = Math.max(worst, Math.abs(u[i] - ref.u[t][i]));
});
console.log(worst < 1e-4 ? 'PASS' : 'FAIL', `largest difference in a muscle command over 40 steps: ${worst.toExponential(1)}`);
let t0 = performance.now(); for (let i = 0; i < 500; i++) cord.step(new Float32Array(66), 2, 0);
cord.step(new Float32Array(66), 0, 0, new Float32Array(16));
console.log(`cord: ${(performance.now() - t0).toFixed(0)} ms of computing per simulated second`);
const mujoco = await loadMujoco(), vfs = new mujoco.MjVFS();
for (const f of fs.readdirSync('body/meshes')) vfs.addBuffer(f, new Uint8Array(fs.readFileSync(`body/meshes/${f}`)));
const m = mujoco.MjModel.from_xml_string(fs.readFileSync('body/fly.xml', 'utf8'), vfs), d = new mujoco.MjData(m); m.opt.timestep = 2e-4;
const W = new CordWalker(mujoco, m, d, JSON.parse(fs.readFileSync('policy/walk.json')), cord), f = W.freeq;
for (const [speed, yaw] of [[0, 0], [1, 0], [2, 0], [3, 0], [2, 2], [2, -2]]) {
    mujoco.mj_resetData(m, d); W.setState(W.meta.qpos0); mujoco.mj_forward(m, d); cord.reset(); for (const k in W.buf) W.buf[k].fill(0); W.nbuf = 0;
    W.speed = speed; W.yaw = yaw;
    let up = 1, turn = 0, path = 0, h0 = 0, x0 = d.qpos[f], y0 = d.qpos[f + 1];
    const steps = Math.round(T / CONTROL_DT);
    for (let i = 0; i < steps; i++) {
        W.step();
        const q = d.qpos, h = Math.atan2(2 * (q[f + 3] * q[f + 6] + q[f + 4] * q[f + 5]), 1 - 2 * (q[f + 5] ** 2 + q[f + 6] ** 2));
        up = Math.min(up, 1 - 2 * (q[f + 4] ** 2 + q[f + 5] ** 2)); turn += Math.atan2(Math.sin(h - h0), Math.cos(h - h0)); h0 = h;
        path += Math.hypot(q[f] - x0, q[f + 1] - y0); x0 = q[f]; y0 = q[f + 1];
    }
    console.log(`asked ${speed} cm/s ${yaw} rad/s: ${up > 0.6 ? 'stayed up' : 'FELL'} (least upright ${up.toFixed(2)}), went ${(path / T).toFixed(2)} cm/s, turned ${(turn / T).toFixed(2)} rad/s`);
}
