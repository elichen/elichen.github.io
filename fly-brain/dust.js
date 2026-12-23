// Dust on the fly's eyes. A grain sits at a fixed point of the eye and bends the bristles there: their neurons fire, less and less as the grain stays
// (touch neurons adapt). A front foot that passes close enough takes the grain away. The brain model does the rest: day.js.
// Our choices: the number of grains, the reach of the foot, the firing rate and its decay.
const GRAINS = 90;                // per eye
const REACH = 0.006;              // cm from the line of the foot: the foot and its bristles
const FULL_HZ = 60, FADES = 12;   // Hz with every grain fresh; s
const FOOT = ['tarsus', 'tarsus2', 'tarsus3', 'tarsus4', 'claw'];

export class Dust {
    constructor(mujoco, model, data, rnd) {
        Object.assign(this, { data, rnd }); mujoco.mj_forward(model, data);
        const id = (t, n) => mujoco.mj_name2id(model, mujoco.mjtObj[t].value, n), m = model;
        const g = this.geom = id('mjOBJ_GEOM', 'walker/head_red'), hull = id('mjOBJ_GEOM', 'walker/head_collision'), thorax = id('mjOBJ_BODY', 'walker/thorax');
        this.feet = ['left', 'right'].map(s => FOOT.map(n => id('mjOBJ_BODY', `walker/${n}_T1_${s}`)));
        // the outside of the eyes: mesh points that lie outside the head's hull
        const a = m.mesh_vertadr[m.geom_dataid[g]], n = m.mesh_vertnum[m.geom_dataid[g]], X = data.geom_xpos, R = data.geom_xmat, eyes = [[], []];
        const out = (p, k, q) => [0, 1, 2].map(i => X[3 * k + i] + R[9 * k + 3 * i] * p[0] + R[9 * k + 3 * i + 1] * p[1] + R[9 * k + 3 * i + 2] * p[2] - q[i]);
        for (let v = a; v < a + n; v++) {
            const p = [0, 1, 2].map(i => m.mesh_vert[3 * v + i]), w = out(p, g, [0, 1, 2].map(i => X[3 * hull + i]));
            const e = [0, 1, 2].map(j => (R[9 * hull + j] * w[0] + R[9 * hull + 3 + j] * w[1] + R[9 * hull + 6 + j] * w[2]) / m.geom_size[3 * hull + j]);
            if (Math.hypot(...e) < 1) continue;
            const t = out(p, g, [0, 1, 2].map(i => data.xpos[3 * thorax + i])), T = data.xmat, side = T[9 * thorax + 1] * t[0] + T[9 * thorax + 4] * t[1] + T[9 * thorax + 7] * t[2];
            eyes[side > 0 ? 0 : 1].push(p);
        }
        // the same grains every time: evenly through the list
        this.at = eyes.flatMap(e => Array.from({ length: GRAINS }, (_, k) => e[Math.floor((k * 0.618034 % 1) * e.length)]));
        this.born = new Float64Array(this.at.length).fill(NaN);       // when each grain landed; NaN: none there
        this.wiped = 0;
    }

    clear() { this.born.fill(NaN); }
    // dust falls on both eyes: this share of the grains
    fall(share, t) { for (let k = 0; k < this.born.length; k++) if (this.rnd() < share) this.born[k] = t; }
    count(side) { let c = 0; for (let k = side * GRAINS; k < (side + 1) * GRAINS; k++) c += this.born[k] >= 0; return c; }
    // Hz of the bristle neurons of one eye (0 left, 1 right), in steps of 5
    hz(side, t) { let s = 0; for (let k = side * GRAINS; k < (side + 1) * GRAINS; k++) if (this.born[k] >= 0) s += Math.exp((this.born[k] - t) / FADES); return 5 * Math.round(FULL_HZ * s / GRAINS / 5); }

    // the front feet take away the grains they pass
    wipe() {
        const { data: d, geom: g, born } = this, X = d.geom_xpos, R = d.geom_xmat, P = d.xpos;
        for (const foot of this.feet) {
            const near = Math.min(...foot.map(b => Math.hypot(P[3 * b] - X[3 * g], P[3 * b + 1] - X[3 * g + 1], P[3 * b + 2] - X[3 * g + 2])));
            if (near > 0.09) continue;
            const L = foot.map(b => { const v = [0, 1, 2].map(i => P[3 * b + i] - X[3 * g + i]); return [0, 1, 2].map(j => R[9 * g + j] * v[0] + R[9 * g + 3 + j] * v[1] + R[9 * g + 6 + j] * v[2]); });   // the foot in the eyes' frame
            for (let k = 0; k < born.length; k++) {
                if (!(born[k] >= 0)) continue;
                const p = this.at[k];
                for (let i = 0; i < 4; i++) {
                    const a = L[i], b = L[i + 1], u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                    const s = Math.max(0, Math.min(1, (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / (u[0] ** 2 + u[1] ** 2 + u[2] ** 2)));
                    if (Math.hypot(w[0] - s * u[0], w[1] - s * u[1], w[2] - s * u[2]) < REACH) { born[k] = NaN; this.wiped++; break; }
                }
            }
        }
    }
}
