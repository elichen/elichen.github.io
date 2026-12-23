// What moves the legs in the tools: CORD=<dir with cord.bin> the nerve cord, as on the page; without it, flybody's walking policy.
import fs from 'node:fs';
import { Walker, WasmPolicy } from '../walker.js';
import { loadCord, CordWalker } from '../cord.js';
export function legs(mujoco, m, d, wasm) {
    const meta = JSON.parse(fs.readFileSync('policy/walk.json')), engine = new WebAssembly.Instance(wasm).exports, dir = process.env.CORD;
    if (dir && dir !== 'policy') return new CordWalker(mujoco, m, d, meta, loadCord(engine, fs.readFileSync(`${dir}/cord.bin`)));
    const b = fs.readFileSync('policy/walk.bin');
    return new Walker(mujoco, m, d, meta, new WasmPolicy(engine, new Float32Array(b.buffer, b.byteOffset, b.length / 4)));
}
// the brain's grooming neurons and the eyes' bristle neurons, from the cord's file (as worker.js does)
export function withGrooming(neurons) {
    const f = `${process.env.CORD}/cord.json`, c = process.env.CORD && fs.existsSync(f) ? JSON.parse(fs.readFileSync(f)) : {};
    if (c.groom) neurons.groom = { cells: c.groom, bristles: c.eye_bristles };
    return neurons;
}
