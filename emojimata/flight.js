// All positions in metres (east, north, up). The underlying Tempest plant
// integrates the rigid body, filtered gyro, mixer and four motors at 250 Hz.
import { Plant, G, TICK } from '../drone-racing/sim.js';
import { Cells, C, SPEED, PERIOD } from './cells.js';

export const COUNT = 192;
export const ORIGIN = [0, 0, 7.5];
export { TICK };
const DIAMETER = .34;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));

export function randomStream(seed) {
    return () => {
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        return seed / 4294967296;
    };
}

function resetBody(body, p, yaw) {
    body.reset(p, [Math.cos(yaw/2), 0, 0, Math.sin(yaw/2)], [0, 0, 0]);
    // Trim the motors to hover, including the nominal high-command loss.
    let t = .34;
    for (let i = 0; i < 5; i++) {
        t = body.hoverPerRotor/body.max / ((1-body.curve + body.curve*t)*(1-body.highCommandLoss*t));
    }
    body.motor.fill(t*body.max);
    body.trim = 1 / (1-body.highCommandLoss*t);
    body.rates = new Float64Array(3);
    body.guard = new Float64Array(3);
    body.gust = new Float64Array(3);
    body.blackout = body.flash = body.wake = 0;
}

// Velocity requests from the living cells go through the same low-level
// flight controller on every airframe. Only tilt and thrust can accelerate it.
function fly(body, state, offset, wx, wy, wz) {
    const { p, R, v, guard, rates } = body;
    const ux = state[offset], uy = state[offset+1], uz = state[offset+2];
    const k = SPEED/Math.max(1, Math.sqrt(ux*ux + uy*uy + uz*uz));
    const x = 3.5*(ux*k+guard[0]-v[0]), y = 3.5*(uy*k+guard[1]-v[1]);
    const bound = Math.min(1, 6.4 / Math.sqrt(x*x+y*y+1e-8));
    const ax = x*bound, ay = y*bound;
    const floor = Math.max(0, (1.2-p[2])*2.5);
    const az = G + clamp(4.2*(uz*k+guard[2]-v[2]+floor), -5.2, 6.5);
    const rate = 7.5/Math.sqrt(ax*ax+ay*ay+az*az);
    rates[0] = -rate*(R[1]*ax+R[4]*ay+R[7]*az);
    rates[1] =  rate*(R[0]*ax+R[3]*ay+R[6]*az);
    rates[2] = 0;
    const lift = body.mass * body.trim * Math.max(.28*G, R[2]*ax+R[5]*ay+R[8]*az);
    // Integrate in the moving air frame to make drag and inflow use
    // airspeed, then transform velocities and positions back to earth.
    v[0] -= wx; v[1] -= wy; v[2] -= wz;
    for (let i = 0; i < 4; i++) body.substep(lift, rates);
    v[0] += wx; v[1] += wy; v[2] += wz;
    p[0] += TICK*wx; p[1] += TICK*wy; p[2] += TICK*wz;
    if (p[2] < .04) {
        p[2] = .04;
        v[2] = Math.max(0, v[2]);
    }
}

export class Swarm {
    constructor(plant, rule, seed = 2026, count = COUNT) {
        this.bodies = Array.from({ length: count }, () => new Plant(plant));
        this.cells = new Cells(count, rule);
        this.wind = .55;
        this.reset(seed);
    }

    reset(seed) {
        this.random = randomStream(seed);
        this.ticks = this.contacts = this.guardCount = 0;
        this.minDistance = Infinity;
        const { bodies, random } = this;
        const m = Math.ceil((1.6*bodies.length)**(1/3));
        const lattice = Array.from({ length: m**3 }, (_, i) => i);
        for (let i = 0; i < bodies.length; i++) {
            const j = i+Math.floor(random()*(lattice.length-i));
            [lattice[i], lattice[j]] = [lattice[j], lattice[i]];
            const p = ORIGIN.map((center, a) => center + 1.18 * (
                Math.floor(lattice[i]/(m**a))%m - (m-1)/2 + .46*(random()-.5)));
            resetBody(bodies[i], p, -Math.PI/2+.65*(random()-.5));
        }
        this.reseed(this.cells.rule);
    }

    // Changing the genome never changes vehicle positions or velocities.
    reseed(rule, seed = 0) {
        this.cells.rule = rule;
        this.cells.offline = -1;
        this.cells.state.fill(0);
        this.seed = seed;
        this.cells.seed(seed);
        for (const body of this.bodies) body.blackout = 0;
        this.cells.sense(this.bodies);
        this.generation = 0;
    }

    get time() { return this.ticks*TICK; }

    // Erase a region of cell memory and apply an air gust.
    // Affected drones stay aloft on the inner loop during radio dropout.
    disturb(center, direction, radius = 2.6, strength = 1) {
        let hits = 0;
        const { bodies } = this;
        for (let i = 0; i < bodies.length; i++) {
            const b = bodies[i], p = b.p;
            const r = Math.hypot(p[0]-center[0], p[1]-center[1], p[2]-center[2])/radius;
            if (r >= 1) continue;
            this.cells.erase(i);
            const speed = (10+12*(1-r*r))*strength;
            for (let a = 0; a < 3; a++) b.gust[a] = speed*direction[a];
            b.blackout = .42+.45*(1-r*r);
            b.flash = 1;
            hits++;
        }
        return hits;
    }

    // Very short range collision guard, compliant contacts and a simple
    // conical wake below each aircraft. These do not depend on the formation.
    proximity() {
        const bodies = this.bodies;
        for (const b of bodies) {
            b.guard.fill(0);
            b.wake = 0;
        }
        let min2 = Infinity, guards = 0;
        for (let i = 0; i < bodies.length; i++) {
            const a = bodies[i], p = a.p, v = a.v;
            for (let j = i+1; j < bodies.length; j++) {
                const b = bodies[j], q = b.p, w = b.v;
                const x = p[0]-q[0], y = p[1]-q[1], z = p[2]-q[2];
                const h2 = x*x+y*y, d2 = h2+z*z;
                if (d2 < min2) min2 = d2;
                if (h2 < .28 && Math.abs(z) < 2.2) {
                    const width = .18 + .14*Math.abs(z);
                    const k = Math.max(0, 1-h2/(width*width));
                    (z > 0 ? b : a).wake += 1.65*k*k*(1-Math.abs(z)/2.2);
                }
                if (d2 > 2.56) continue;
                const dx = v[0]-w[0], dy = v[1]-w[1], dz = v[2]-w[2];
                const closing = -(dx*x + dy*y + dz*z);
                const t = clamp(closing/(dx*dx+dy*dy+dz*dz+.02), 0, .34);
                const sx = x+t*dx, sy = y+t*dy, sz = z+t*dz;
                const near2 = sx*sx+sy*sy+sz*sz;
                if (near2 > .61*.61) continue;
                const d = Math.max(1e-6, Math.sqrt(d2));
                const force = Math.min(2.5, 4.8*(.61-Math.sqrt(near2)))/d;
                guards++;
                a.guard[0] += x*force; a.guard[1] += y*force; a.guard[2] += z*force;
                b.guard[0] -= x*force; b.guard[1] -= y*force; b.guard[2] -= z*force;
                if (d < DIAMETER) {
                    const impulse = .56*Math.max(0, closing)/d2;
                    const shift = .5*(DIAMETER-d)/d;
                    for (let axis = 0; axis < 3; axis++) {
                        const diff = p[axis]-q[axis];
                        v[axis] += impulse*diff; w[axis] -= impulse*diff;
                        p[axis] += shift*diff; q[axis] -= shift*diff;
                    }
                    this.contacts++;
                }
            }
        }
        this.minDistance = Math.sqrt(min2);
        this.guardCount = guards;
    }

    tick() {
        const { cells, bodies, time, wind } = this;
        if (this.ticks % (PERIOD/TICK) === 0) {
            cells.step(bodies, this.random);
            for (let i = 0; i < bodies.length; i++) {
                if (bodies[i].blackout > 0) cells.erase(i);
            }
            this.generation++;
        }
        this.proximity();
        for (let i = 0; i < bodies.length; i++) {
            const b = bodies[i], g = b.gust, p = b.p;
            const wx = wind*(.83+.23*Math.sin(1.3*time + .35*p[1])) + g[0];
            const wy = wind*.29*Math.cos(.9*time + .5*p[2]) + g[1];
            const wz = wind*.13*Math.sin(1.7*time + .6*p[0]) + g[2] - b.wake;
            fly(b, cells.state, C*i, wx, wy, wz);
            for (let a = 0; a < 3; a++) g[a] *= .956;
            b.blackout = Math.max(0, b.blackout-TICK);
            b.flash = Math.max(0, b.flash-1.8*TICK);
        }
        this.ticks++;
    }

    stats() {
        let live = 0, v2 = 0, height = 0;
        const { cells, bodies } = this;
        for (let i = 0; i < bodies.length; i++) {
            const { v, p } = bodies[i];
            live += Number(cells.state[C*i+3] > .1);
            height += p[2];
            v2 += v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
        }
        return { live, rms: Math.sqrt(v2/bodies.length), altitude: height/bodies.length,
            minDistance: this.minDistance, contacts: this.contacts, guards: this.guardCount };
    }
}
