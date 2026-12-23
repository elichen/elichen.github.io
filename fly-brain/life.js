// One fly's whole day on one body: walk (flybody's walking policy), take off, fly (flybody's flight policy), land, walk again.
// The two policies are unchanged and neither was trained for the handovers. The handovers are stated rules, here:
// takeoff = the jump muscles of the middle legs push the fly off the table, from the posture it stands in; then the flight policy runs the wings.
// Until the fly is level, the path moves with the body: the policy gets a posture and a speed to reach, and no place. (Asked to hold a path, it threw a tumbling fly over.)
// Landing = the path sinks to the floor, slows, legs reach out; on first touch the wings shut and the walking policy takes over.
import { CONTROL_DT as FLY_DT } from './flyer.js';
import { CONTROL_DT as WALK_DT } from './walker.js';
import { rightingMove, GET_UP } from './righting.js';

// The jump: two muscles of each middle leg. The jump muscle (TTM) extends the femur; the tibia's extensor (TLM) straightens the leg `lag` s later
// (giant fiber to TTM 0.8 ms; to TLM 1.46 ms, Trimarchi & Schneiderman 1993). The force grows in a straight line for `rise` s: the time to the peak that
// Zumstein et al. 2004 measured. The legs leave the table before the peak. femur, tibia: torque at the peak, dyn cm, fitted to the lift-off speeds of
// Card & Dickinson 2008 (0.48 m/s escape, 0.28 m/s voluntary). wings: s to raise the wings first (their voluntary takeoffs: 35 ms; escapes: none).
// damping: flybody gives a leg joint so much friction that this muscle could not extend it in 4 ms; during the push the middle legs have this share of it. Our choice.
export const MUSCLE = { rise: 0.0082, lag: 0.0007, damping: 0.1, most: 0.012 };
export const TAKEOFF = { wings: 0.035, femur: 1.1, tibia: 0.37 };
export const ESCAPE = { wings: 0, femur: 3.4, tibia: 1.13 };
const LEVEL = 0.1, TUCK = 0.03, SLOWS = 0.03;   // s: the path moves with the body; the legs fold; the speed of the jump fades into cruise
// the path: fall from cruise at `rate` cm/s to `near` cm, still flying forward; brake to a hover over `slow` s, nose down to `pitch`; hold; sink to `floor` over `sink` s
// rate: at 8 cm/s the flight policy lost control in 7 of 9 long descents and fell; at 3-5 cm/s, 0 of 28
export const LANDING = { rate: 4, near: 0.8, slow: 0.5, hold: 0.1, sink: 0.6, pitch: 35, floor: 0.2, legs: 0.2, still: 0.5, wait: 1 };
const CRUISE = -47.5 * Math.PI / 180, DEG = Math.PI / 180, WALK_H = 2e-4, FLY_H = 5e-5, CLIMB = 8;
const smooth = x => { const u = Math.min(1, Math.max(0, x)); return u * u * (3 - 2 * u); };

export class Life {
    constructor(mujoco, model, data, walker, flyer, landing = LANDING) {
        Object.assign(this, { mj: mujoco, model, data, W: walker, F: flyer, LA: landing });
        const m = model, nm = j => mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT.value, j);
        const act = n => mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR.value, n);
        this.legs = [...Array(m.njnt).keys()].filter(j => /coxa|femur|tibia|tarsus/.test(nm(j) || '')).map(j => {
            const n = nm(j), p = m.jnt_qposadr[j];
            const pair = /T1/.test(n) ? 0 : /T2/.test(n) ? 1 : 2, a = act(n);
            return { n, q: p, a, pair, leg: 2 * pair + (/left/.test(n) ? 0 : 1), tuck: m.qpos_spring[p] * 0.6, rest: m.qpos0[p], lo: a >= 0 ? m.actuator_ctrlrange[2 * a] : 0, hi: a >= 0 ? m.actuator_ctrlrange[2 * a + 1] : 0 };
        }).filter(l => l.a >= 0);
        this.feet = ['T1', 'T2', 'T3'].flatMap(t => ['left', 'right'].map(s => mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY.value, `walker/claw_${t}_${s}`)));
        this.byLeg = this.feet.map((_, k) => this.legs.filter(l => l.leg === k));
        const dof = n => m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT.value, n)], middle = this.legs.filter(l => l.pair === 1), all = [...Array(m.njnt).keys()].filter(j => /(coxa|femur|tibia|tarsus).*T2/.test(nm(j) || ''));   // the toes' joints too
        this.jumper = {      // the middle legs: where the muscles pull, the motors that give way to them, and the friction of their joints
            femur: ['left', 'right'].map(s => dof(`walker/femur_T2_${s}`)), tibia: ['left', 'right'].map(s => dof(`walker/tibia_T2_${s}`)),
            motors: middle.filter(l => /\/(femur|tibia)_T2/.test(l.n)).map(l => l.a), dofs: all.map(j => m.jnt_dofadr[j]), friction: all.map(j => m.dof_damping[m.jnt_dofadr[j]]),
        };
        this.jumper.gain = this.jumper.motors.map(a => m.actuator_gainprm[a * (m.actuator_gainprm.length / m.nu)]);
        this.adhere = [...Array(m.nu).keys()].filter(a => /adhere_claw/.test(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR.value, a)));
        this.touch = ['T1', 'T2', 'T3'].flatMap(t => ['left', 'right'].map(s => m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR.value, `walker/touch_claw_${t}_${s}`)]));
        // the wings at the top of their stroke, where a voluntary takeoff raises them
        const S = new mujoco.MjData(m), tips = ['left', 'right'].map(s => m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT.value, `walker/wing_yaw_${s}`)]);
        const high = p => { flyer.wing(p).forEach((v, i) => { S.qpos[flyer.wq[i]] = v; }); mujoco.mj_kinematics(m, S); return S.xipos[3 * tips[0] + 2] + S.xipos[3 * tips[1] + 2]; };
        this.top = [...Array(50).keys()].map(i => i / 50).reduce((a, b) => (high(b) > high(a) ? b : a)); this.raised = flyer.wing(this.top); S.delete();
        this.mode = 'walk'; this.t = 0;
        this.noContact = mujoco.mjtDisableBit.mjDSBL_CONTACT.value; this.contactOff = false;
        this.rnd = Math.random;            // Day passes its own, so that a seed repeats a day
        this.speed = 0; this.yaw = 0;      // what walking or flying is asked to do now
        this.cruise = 1;                   // height flying aims at, cm above the table
        this.floor = 0;                    // height of what the feet stand on
        this.near = null;                  // (x, y, z) => is something solid near? Day sets it when the model has things on the table
    }

    pitch() { const f = this.F.freeq, q = this.data.qpos; return Math.asin(Math.max(-1, Math.min(1, 2 * (q[f + 3] * q[f + 5] - q[f + 6] * q[f + 4])))); }
    heading() { const f = this.F.freeq, q = this.data.qpos; return Math.atan2(2 * (q[f + 3] * q[f + 6] + q[f + 4] * q[f + 5]), 1 - 2 * (q[f + 5] ** 2 + q[f + 6] ** 2)); }
    up() { const f = this.F.freeq, q = this.data.qpos; return 1 - 2 * (q[f + 4] ** 2 + q[f + 5] ** 2); }

    // q and -q are the same pose, but the policies read the numbers: past 180 deg of heading the body's sign can differ from the path's,
    // and the policy throws the fly over. Each handover makes them agree.
    alignQuat(r) {
        const q = this.data.qpos, f = this.F.freeq;
        if (q[f + 3] * r[0] + q[f + 4] * r[1] + q[f + 5] * r[2] + q[f + 6] * r[3] < 0) for (let i = 3; i < 7; i++) q[f + i] = -q[f + i];
    }

    startWalking() {
        const { W, F, data: d } = this, f = F.freeq;
        this.alignQuat([Math.cos(this.heading() / 2), 0, 0, Math.sin(this.heading() / 2)]);
        this.grip(false); this.model.opt.timestep = WALK_H;
        Object.values(W.buf).forEach(b => b.fill(0)); W.nbuf = 0;
        W.setRef(d.qpos[f], d.qpos[f + 1], this.heading()); W.cord?.reset();
        // what the feet stand on: the table, or the flat top of something on it. The walking policy knows flat ground only, and measures its height from there.
        const low = Math.min(...this.feet.map(c => d.xpos[3 * c + 2]));
        this.floor = W.floor = low > 0.3 ? low - 0.008 : 0;
        this.mode = 'walk'; this.t = 0;
    }

    // `how` = TAKEOFF or ESCAPE. An escape while the wings of a voluntary takeoff still go up: the legs push at once (von Reyn et al. 2014: the spike's time picks the takeoff)
    takeOff(how = TAKEOFF) {
        if (this.mode !== 'walk' && !(this.mode === 'raise' && how.wings === 0)) return false;
        this.how = how; this.fast = how.wings === 0;
        this.model.opt.timestep = FLY_H;
        this.legs.forEach(l => { this.data.ctrl[l.a] = this.data.qpos[l.q]; });      // the legs hold still. (The walking controller's last commands are not a posture)
        this.wing0 = this.F.wq.map(q => this.data.qpos[q]);
        if (this.fast) this.push(); else { this.mode = 'raise'; this.t = 0; }
        return true;
    }

    // the muscles take the middle legs over from their motors, and give them back
    grip(on) {
        const { model: m, jumper: J } = this, g = m.actuator_gainprm.length / m.nu, b = m.actuator_biasprm.length / m.nu;
        J.motors.forEach((a, i) => { m.actuator_gainprm[a * g] = on ? 0 : J.gain[i]; m.actuator_biasprm[a * b + 1] = on ? 0 : -J.gain[i]; });
        J.dofs.forEach((v, i) => { m.dof_damping[v] = J.friction[i] * (on ? MUSCLE.damping : 1); });
        if (!on) for (const v of [...J.femur, ...J.tibia]) this.data.qfrc_applied[v] = 0;
    }
    push() { for (const a of this.adhere) this.data.ctrl[a] = 0; this.grip(true); this.mode = 'push'; this.t = 0; this.off = 0; }

    // wings to an angle, by their motors
    holdWings(at) { const { F, data: d } = this; F.wq.forEach((q, i) => { d.ctrl[F.ctrl[F.meta.wing_action[i]]] = Math.max(-1, Math.min(1, at[i] - d.qpos[q])); }); }

    // a fallen fly gets up: one move of the legs and wings turns it over (righting.js), then the walking policy stands it up
    getUp(move = GET_UP) { this.model.opt.timestep = FLY_H; this.next = rightingMove(this, move); this.mode = 'getup'; this.t = 0; }

    land() { if (this.mode === 'fly') { this.mode = 'descend'; this.t = 0; this.sinkAt = null; this.fromH = this.F.height; this.fromP = this.F.pitch; this.fromS = this.F.speed; this.from = this.legs.map(l => this.data.ctrl[l.a]); } }

    // how far the fly travels on its way down, if it starts now
    landingRun() { const A = Math.max(0, (this.F.height - this.LA.near) / this.LA.rate); return this.F.speed * (A + this.LA.slow / 2); }

    // runs the path from where the body is now
    pathFromHere(pitch, phase = this.F.phase) {
        const { F, data: d } = this, f = F.freeq, th = this.heading();
        F.freq = F.meta.base_freq; F.phase = phase; F.buf.fill(0); F.nbuf = 0; F.yaw = 0; F.speed = 0; F.pitch = pitch; F.height = 1;
        const { p, q } = F.pose(0, 0, th, 0);
        this.alignQuat(q);
        F.ref = { x: d.qpos[f] - p[0], y: d.qpos[f + 1] - p[1], heading: th };
        F.height = 1 - (p[2] - d.qpos[f + 2]);
    }

    // moves the path to where the body is, and keeps its direction, height above it and posture
    follow() {
        const { F, data: d } = this, f = F.freeq, th = F.ref.heading, { p, q } = F.pose(0, 0, th, 0);
        F.ref.x = d.qpos[f] - p[0]; F.ref.y = d.qpos[f + 1] - p[1]; F.height += d.qpos[f + 2] - p[2];
        this.alignQuat(q);
    }

    touching() { const s = this.data.sensordata; return this.touch.some(a => s[a] > 0); }

    // one control step of whichever mode; returns the simulated seconds it took
    step() {
        const { mj, model: m, data: d, W, F, LA } = this;
        // high in the air there is nothing to touch, except near what stands on the table: leaving contacts out is what keeps flight near real time
        const f = F.freeq, off = (this.mode === 'fly' || this.mode === 'descend') && d.qpos[f + 2] > 1 && !this.near?.(d.qpos[f], d.qpos[f + 1], d.qpos[f + 2]);
        if (off !== this.contactOff) { this.contactOff = off; if (off) m.opt.disableflags |= this.noContact; else m.opt.disableflags &= ~this.noContact; }
        if (this.mode === 'walk') { W.speed = this.speed; W.yaw = this.yaw; W.step(); this.t += WALK_DT; return WALK_DT; }
        if (this.mode === 'getup') {
            const more = this.next();
            for (let i = 0; i < 4; i++) mj.mj_step(m, d);
            this.t += FLY_DT;
            if (!more) this.startWalking();
            return FLY_DT;
        }
        if (this.mode === 'raise') {
            const u = smooth(this.t / this.how.wings);
            this.holdWings(this.wing0.map((v, i) => v + (this.raised[i] - v) * u));
            for (let i = 0; i < 4; i++) mj.mj_step(m, d);
            this.t += FLY_DT;
            if (this.t >= this.how.wings) this.push();
            return FLY_DT;
        }
        if (this.mode === 'push') {
            const { femur, tibia } = this.jumper, held = this.fast ? this.wing0 : this.raised;
            this.holdWings(held);
            for (let i = 0; i < 4; i++) {
                const pull = s => Math.min(1, Math.max(0, s / MUSCLE.rise));
                for (const v of femur) d.qfrc_applied[v] = this.how.femur * pull(this.t);
                for (const v of tibia) d.qfrc_applied[v] = this.how.tibia * pull(this.t - MUSCLE.lag);
                mj.mj_step(m, d); this.t += FLY_H;
                const s = d.sensordata; this.off = s[this.touch[2]] > 0 || s[this.touch[3]] > 0 ? 0 : this.off + FLY_H;
            }
            if (this.off > 2e-4 || this.t > MUSCLE.most) {      // off the table: the wings beat
                this.grip(false);
                this.p0 = this.pitch(); this.pathFromHere(this.p0, this.fast ? this.rnd() : this.top);
                this.v0 = Math.hypot(d.qvel[F.freev], d.qvel[F.freev + 1]); this.from = this.legs.map(l => d.qpos[l.q]);
                this.mode = 'launch'; this.t = 0;
            }
            return FLY_DT;
        }
        if (this.mode === 'launch') {
            const t = this.t, s = smooth(t / LEVEL), keep = Math.exp(-t / SLOWS), u = smooth(t / TUCK);
            F.pitch = this.p0 + (CRUISE - this.p0) * s; F.speed = 14 + (this.v0 - 14) * keep; F.yaw = 0;
            this.follow();
            this.legs.forEach((l, i) => { d.ctrl[l.a] = this.from[i] * (1 - u) + l.tuck * u; });
            F.step(); this.t += FLY_DT;
            if (this.t > LEVEL) { F.speed = 14; F.pitch = CRUISE; this.mode = 'fly'; this.t = 0; }
            return FLY_DT;
        }
        if (this.mode === 'fly') { F.yaw = this.yaw; F.height += Math.max(-this.LA.rate * FLY_DT, Math.min(CLIMB * FLY_DT, this.cruise - F.height)); F.step(); this.t += FLY_DT; return FLY_DT; }
        if (this.mode === 'descend') {
            const A = Math.max(0, (this.fromH - LA.near) / LA.rate), t = this.t, r = smooth((t - A) / LA.slow);
            // sink only from a still hover (first touch at 2.5 cm/s or more tips the fly over); a stated rule
            if (this.sinkAt === null && t > A + LA.slow + LA.hold && (Math.hypot(d.qvel[F.freev], d.qvel[F.freev + 1]) < LA.still || t > A + LA.slow + LA.hold + LA.wait)) this.sinkAt = t;
            const D = this.sinkAt ?? Infinity, l_ = smooth((t - A - LA.slow) / LA.legs);
            F.height = t < A ? this.fromH + (LA.near - this.fromH) * t / A : LA.near + (LA.floor - LA.near) * (t > D ? smooth((t - D) / LA.sink) : 0);
            F.speed = this.fromS * (1 - r); F.pitch = this.fromP + (-LA.pitch * DEG - this.fromP) * r; F.yaw = this.yaw * (1 - r);
            this.legs.forEach((l, i) => { d.ctrl[l.a] = this.from[i] * (1 - l_) + l.rest * l_; });
            F.step(); this.t += FLY_DT;
            if (this.touching() || t > A + LA.slow + LA.hold + LA.wait + LA.sink + 1) { this.mode = 'touch'; this.t = 0; this.touchAt = t; }
            return FLY_DT;
        }
        if (this.mode === 'touch') {     // wings shut, then the walking policy
            for (let i = 0; i < 6; i++) { const q = F.wq[i]; d.ctrl[F.ctrl[F.meta.wing_action[i]]] = Math.max(-3, Math.min(3, m.qpos_spring[q] - d.qpos[q])); }
            this.legs.forEach(l => { d.ctrl[l.a] = l.rest; });
            for (let i = 0; i < 4; i++) mj.mj_step(m, d);
            this.t += FLY_DT;
            if (this.t > 0.03) { for (let i = 0; i < 6; i++) d.ctrl[F.ctrl[F.meta.wing_action[i]]] = 0; this.startWalking(); }
            return FLY_DT;
        }
    }
}
