// The nerve cord moves the legs. BANC's leg circuits (15,301 neurons, 363,230 connections, all fixed) read the legs' own sensors and
// the brain's walking command, and the 391 leg motor neurons pull the legs through the muscles that BANC names. What a wiring diagram
// does not have (how excitable a cell type is, how fast, how strong its synapses and muscles are) was fitted: training/cord/.
// Shared by the page and the tools. engine/src/cord.rs runs the neurons; this file is the body side.
import { Walker, CONTROL_STEPS, CONTROL_DT } from './walker.js';

export const LEGS = ['T1_left', 'T1_right', 'T2_left', 'T2_right', 'T3_left', 'T3_right'];
const JOINTS = ['coxa_abduct', 'coxa_twist', 'coxa', 'femur_twist', 'femur', 'tibia', 'tarsus'];
const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

// a fresh engine instance and cord.bin -> the running cord
export function loadCord(engine, bytes) {
    const p = engine.alloc(bytes.length);
    new Uint8Array(engine.memory.buffer, p, bytes.length).set(bytes);
    const n = engine.cord_init(p, bytes.length), at = engine.cord_feel(), out = engine.cord_out(), rates = engine.cord_rates(), groom = engine.cord_groom();
    return {
        n,
        step(feel, speed, turn, grooming = null) {
            new Float32Array(engine.memory.buffer, at, 66).set(feel);
            if (grooming) new Float32Array(engine.memory.buffer, groom, 16).set(grooming);
            engine.cord_step(speed, turn);
            return new Float32Array(engine.memory.buffer, out, 48);
        },
        rates: () => new Float32Array(engine.memory.buffer, rates, n),
        reset: () => engine.cord_reset(),
    };
}

// Same interface as Walker, which life.js drives: speed (cm/s), yaw (rad/s), step(). No path, no position, no sense of balance.
export class CordWalker extends Walker {
    constructor(mujoco, model, data, meta, cord) {
        super(mujoco, model, data, meta, null);
        this.cord = cord;
        const id = (t, n) => mujoco.mj_name2id(model, mujoco.mjtObj[t].value, n);
        this.legs = LEGS.map((l, k) => ({
            q: JOINTS.map(j => model.jnt_qposadr[id('mjOBJ_JOINT', `walker/${j}_${l}`)]),
            tibia: model.jnt_dofadr[id('mjOBJ_JOINT', `walker/tibia_${l}`)],
            a: [...JOINTS.map(j => id('mjOBJ_ACTUATOR', `walker/${j}_${l}`)), id('mjOBJ_ACTUATOR', `walker/adhere_claw_${l}`)],
            k,
        }));
        this.feel = new Float32Array(66);
        this.grooming = new Float32Array(16);     // the firing of the brain's grooming neurons / 60 Hz, in cord.json's order (day.js)
    }

    // the legs' joints, the tibia's speed and the load on the foot (means over the last 2 ms for the loads)
    readLegs() {
        const { data: d, feel, buf, nbuf } = this, s = nbuf || 1;
        for (const { q, tibia, k } of this.legs) {
            const o = 11 * k, F = buf.force;
            for (let j = 0; j < 7; j++) feel[o + j] = clip(d.qpos[q[j]], -4, 4);
            feel[o + 7] = clip(d.qvel[tibia] / 20, -4, 4);
            feel[o + 8] = Math.min(4, Math.hypot(F[3 * k], F[3 * k + 1], F[3 * k + 2]) / s);
            feel[o + 9] = Math.min(4, buf.touch[k] / s);
            feel[o + 10] = Math.abs(feel[o + 7]);
        }
        return feel;
    }

    step() {
        const { data: d, model: m, mj } = this, u = this.cord.step(this.readLegs(), this.speed, this.yaw, this.grooming), r = m.actuator_ctrlrange;
        for (const c of this.ctrl) d.ctrl[c] = 0;       // head and abdomen stay at rest
        for (const { a, k } of this.legs) a.forEach((i, j) => { d.ctrl[i] = clip(u[8 * k + j], r[2 * i], r[2 * i + 1]); });
        for (const k in this.buf) this.buf[k].fill(0);
        this.nbuf = 0;
        for (let i = 0; i < CONTROL_STEPS; i++) { mj.mj_step(m, d); this.readSensors(); }
    }
}
export { CONTROL_DT };
