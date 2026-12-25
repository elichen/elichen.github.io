// Compound-eye adapter for the Rust graded-potential optic-lobe solver (`engine/src/optics.rs` + `retina.rs`).
//
// All optical raycasting (691 directions per eye across the full 3D kitchen at 2 ms / 500 Hz, ~5.8 deg FWHM
// Gaussian lens acceptance, multi-exposure motion integration during fast flight saccades) and all early visual
// processing (photoreceptor adaptation -> BANC's L1, L2, L3 -> medulla/lobula + 3D-EM-compartmentalized CT1 +
// TmY15 -> T4a-d, T5a-d dendrites & terminals <-> LPi opponency -> stochastic presynaptic release into Brain)
// run inside `engine.wasm`. No hand-written motion, surround or flow-subtraction formulas remain here.
//
// Neuron 118608 is right PVLP011, which has no transmitter prediction in BANC (treated as excitatory in banc.gz);
// left PVLP011 (52647) and both FlyWire homologs are GABAergic. Silencing 118608 removes +2,344 false excitatory
// feedback synapses onto right LPLC2.
export const SILENCED_NAN = [118608];

// Standing upright rest matrix of `walker/head` at heading = 0 (+X forward, +Y left, +Z up).
export const R_HEAD_REST = [0, 0.9697, 0.2441, -1, 0, 0, 0, -0.2441, 0.9697];

// Construct a 3x3 MuJoCo `walker/head` world rotation matrix for a given yaw, pitch (nose up > 0), and roll (rad).
export function headMatrix(yaw = 0, pitch = 0, roll = 0) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(-pitch), sp = Math.sin(-pitch);
    const cr = Math.cos(roll), sr = Math.sin(roll);
    // R_world = Rz(yaw) * Ry(-pitch) * Rx(roll) * R_HEAD_REST
    const r00 = cy * cp, r01 = cy * sp * sr - sy * cr, r02 = cy * sp * cr + sy * sr;
    const r10 = sy * cp, r11 = sy * sp * sr + cy * cr, r12 = sy * sp * cr - cy * sr;
    const r20 = -sp,     r21 = cp * sr,                r22 = cp * cr;
    const H = R_HEAD_REST;
    return [
        r00 * H[0] + r01 * H[3] + r02 * H[6], r00 * H[1] + r01 * H[4] + r02 * H[7], r00 * H[2] + r01 * H[5] + r02 * H[8],
        r10 * H[0] + r11 * H[3] + r12 * H[6], r10 * H[1] + r11 * H[4] + r12 * H[7], r10 * H[2] + r11 * H[5] + r12 * H[8],
        r20 * H[0] + r21 * H[3] + r22 * H[6], r20 * H[1] + r21 * H[4] + r22 * H[7], r20 * H[2] + r21 * H[5] + r22 * H[8],
    ];
}

// Exact 691 ommatidial directions per eye matching `EyeGrid::build` in `engine/src/optics.rs`.
export function buildFacetCoords(side, nSphere = 1450) {
    const golden = (1 + Math.sqrt(5)) / 2, DEG = 180 / Math.PI;
    const dirs = [], az = [], el = [];
    for (let i = 0; i < nSphere; i++) {
        const z = 1 - 2 * (i + 0.5) / nSphere, r = Math.sqrt(Math.max(0, 1 - z * z)), phi = 2 * Math.PI * i / golden;
        const x = r * Math.cos(phi), y = r * Math.sin(phi);
        const a = Math.atan2(y, x) * DEG, e = Math.asin(Math.max(-1, Math.min(1, z))) * DEG;
        const ok = (side === 'left' ? a >= -18 && a <= 162 : a >= -162 && a <= 18) && e >= -72 && e <= 72;
        if (ok) { dirs.push(x, y, z); az.push(a); el.push(e); }
    }
    return { count: az.length, dirs: Float32Array.from(dirs), az: Float32Array.from(az), el: Float32Array.from(el) };
}

export function loadRetina(brain, bytes) {
    const p = brain.alloc(bytes.length);
    new Uint8Array(brain.memory.buffer, p, bytes.length).set(bytes);
    return brain.retina_init(p, bytes.length);
}

let nodeFs = null, nodeZlib = null;
if (typeof process !== 'undefined' && process.versions?.node) {
    [nodeFs, nodeZlib] = await Promise.all([import('node:fs'), import('node:zlib')]);
}
let nodeRetinaCache = null;
let nodeRetinaPath = null;
function defaultNodeRetinaBytes() {
    if (!nodeFs || !nodeZlib) return null;
    const p = process.env.RETINA || 'model/retina.gz';
    if (!nodeRetinaCache || nodeRetinaPath !== p) {
        const raw = nodeFs.readFileSync(p);
        nodeRetinaCache = new Uint8Array(p.endsWith('.gz') ? nodeZlib.gunzipSync(raw) : raw);
        nodeRetinaPath = p;
    }
    return nodeRetinaCache;
}

export class Eye {
    constructor({ retinaBytes = null } = {}) {
        this.retinaBytes = retinaBytes;
        this.boundBrain = null;
    }

    ensure(brain) {
        if (this.retinaBytes && this.boundBrain !== brain) {
            loadRetina(brain, this.retinaBytes);
            this.boundBrain = brain;
            return;
        }
        if (brain.retina_n_comp() === 0) {
            const bytes = this.retinaBytes || defaultNodeRetinaBytes();
            if (!bytes) throw new Error('Retina model not loaded: call loadRetina(brain, bytes) first');
            loadRetina(brain, bytes);
            this.boundBrain = brain;
        }
    }

    writePose(brain, pose) {
        const buf = new Float32Array(brain.memory.buffer, brain.retina_pose_buf(), 90);
        if (pose?.xpos && pose?.xmat && pose.head !== undefined) {
            const b3 = 3 * pose.head, b9 = 9 * pose.head;
            buf[0] = pose.xpos[b3]; buf[1] = pose.xpos[b3 + 1]; buf[2] = pose.xpos[b3 + 2];
            for (let i = 0; i < 9; i++) buf[3 + i] = pose.xmat[b9 + i];
        } else {
            const hp = pose?.headPos || [-20, -8, 0.16], hm = pose?.headXmat || R_HEAD_REST;
            buf[0] = hp[0]; buf[1] = hp[1]; buf[2] = hp[2];
            for (let i = 0; i < 9; i++) buf[3 + i] = hm[i];
        }
        const o = pose?.object;
        if (o && o.at && o.axes) {
            buf[12] = 1;
            buf[13] = o.at[0]; buf[14] = o.at[1]; buf[15] = o.at[2];
            for (let i = 0; i < 9; i++) buf[16 + i] = o.axes[i];
        } else {
            buf[12] = 0;
        }
        const foods = pose?.foods;
        const nf = foods ? Math.min(16, foods.length) : 0;
        buf[25] = nf;
        for (let k = 0; k < nf; k++) {
            const f = foods[k], s = f.r * Math.sqrt(Math.max(0.1, f.amount ?? 1)), base = 26 + 4 * k;
            buf[base] = f.x; buf[base + 1] = f.y; buf[base + 2] = s; buf[base + 3] = s * 0.22;
        }
    }

    clear(brain) {
        if (brain && brain.retina_n_comp() > 0) brain.retina_clear();
    }

    reset(brain, pose) {
        this.ensure(brain);
        this.writePose(brain, pose);
        brain.retina_reset();
    }

    step(brain, pose) {
        this.ensure(brain);
        this.writePose(brain, pose);
        brain.retina_step();
    }
}
