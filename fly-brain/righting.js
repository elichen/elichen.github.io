// Getting up: one open-loop move of the legs and wings that turns a fallen fly over, found by random search (tools/right.mjs) from the poses in which the page's fly falls. Not a policy, and not from recordings.
// `near` is the side of the body nearer the ground. Each phase sets the leg joints of each side to a share of their range, pushes the wings, and may hold the feet down.
export const PHASES = 2;
// The move the page uses. Leg joints in the model's order: coxa abduct, coxa twist, coxa, femur twist, femur, tibia, tarsus, tarsus 2; wings: yaw, roll, pitch (torque, -1 to 1).
export const GET_UP = { phases: [
    { T: 0.0928, near: [0.346, 0.17, 0.25, 0.442, 0.818, 0.753, 0.789, 0.334], far: [0.147, 0.88, 0.148, 0.258, 0.201, 0.596, 0.882, 0.231], wingNear: [0.344, -0.774, -0.336], wingFar: [-0.401, -0.188, -0.32], stickNear: false, stickFar: true },
    { T: 0.0912, near: [0.013, 0.543, 0.085, 0.82, 0.205, 0.223, 0.263, 0.682], far: [0.915, 0.657, 0.949, 0.529, 0.289, 0.959, 0.458, 0.966], wingNear: [-0.986, -0.872, 0.779], wingFar: [-0.941, -0.822, -0.069], stickNear: true, stickFar: true },
] };
// Before the move the fly folds its wings and takes its legs to the standing pose, for this long (s). The move was searched from there. A failed try leaves the
// wings open under the body, and without this every later try failed too.
export const GATHER = 0.15;
const smooth = x => { const u = Math.min(1, Math.max(0, x)); return u * u * (3 - 2 * u); };

// a fallen fly, for the search: turned by roll and pitch, dropped from 3 mm, legs slack at the angles they had, settled for 0.25 s
export function fallen(mujoco, m, d, W, F, L, { roll, pitch, yaw }) {
    const f = F.freeq, q = (a, k) => { const r = [Math.cos(a / 2), 0, 0, 0]; r[k] = Math.sin(a / 2); return r; };
    const mul = (a, b) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2], a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
    mujoco.mj_resetData(m, d); W.setState(W.meta.qpos0);
    for (const w of F.wq) d.qpos[w] = m.qpos_spring[w];
    const o = mul(q(yaw, 3), mul(q(roll, 1), q(pitch, 2)));
    for (let i = 0; i < 4; i++) d.qpos[f + 3 + i] = o[i];
    d.qpos[f + 2] = 0.3;
    for (const l of L.legs) d.ctrl[l.a] = d.qpos[l.q];
    m.opt.timestep = 5e-5; mujoco.mj_forward(m, d);
    for (let i = 0; i < 5000; i++) mujoco.mj_step(m, d);
    L.mode = 'down';
}

// starts the move from the pose the fly is in; returns a function that sets the commands of the next control step (0.2 ms) and returns false after the last
export function rightingMove(L, M) {
    const { model: m, data: d, F } = L, f = F.freeq, q = d.qpos;
    // the body's left axis in the world: if it points down, the left side is the near side
    const nearLeft = 2 * (q[f + 5] * q[f + 6] + q[f + 3] * q[f + 4]) < 0;
    const stick = L.adhere.map(a => /left/.test(L.mj.mj_id2name(m, L.mj.mjtObj.mjOBJ_ACTUATOR.value, a)) === nearLeft);
    const wing = i => F.ctrl[F.meta.wing_action[i]];
    let from = L.legs.map(l => q[l.q]), at = 0, k = 0, gather = Math.round(GATHER / 2e-4);
    const start = L.legs.map(l => L.W.meta.qpos0[l.q]);
    return () => {
        if (gather > 0) {
            const u = smooth(1 - --gather * 2e-4 / GATHER);
            L.legs.forEach((l, i) => { d.ctrl[l.a] = from[i] * (1 - u) + start[i] * u; });
            F.wq.slice(0, 6).forEach((w, i) => { d.ctrl[wing(i)] = Math.max(-3, Math.min(3, m.qpos_spring[w] - q[w])); });
            for (const a of L.adhere) d.ctrl[a] = 0;
            if (!gather) from = start;
            return true;
        }
        const p = M.phases[at];
        if (!p) { for (let i = 0; i < 6; i++) d.ctrl[wing(i)] = 0; return false; }
        const n = Math.round(p.T / 2e-4), u = smooth((k + 1) / n / 0.6);
        L.legs.forEach((l, i) => { const share = ((l.leg % 2 === 0) === nearLeft ? p.near : p.far)[L.byLeg[l.leg].indexOf(l)]; d.ctrl[l.a] = from[i] * (1 - u) + (l.lo + share * (l.hi - l.lo)) * u; });
        for (let i = 0; i < 6; i++) d.ctrl[wing(i)] = ((i < 3) === nearLeft ? p.wingNear : p.wingFar)[i % 3];
        L.adhere.forEach((a, i) => { d.ctrl[a] = (stick[i] ? p.stickNear : p.stickFar) ? 1 : 0; });
        if (++k >= n) { k = 0; at++; from = L.legs.map(l => d.ctrl[l.a]); }
        return true;
    };
}
