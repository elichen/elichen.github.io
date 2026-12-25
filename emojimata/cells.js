// The growing cell from train/train.py. Every drone carries 16 persistent
// channels. A cell can read only the last generation of its radio neighbours.
export const C = 16, WIDTH = 128, K = 24, RANGE = 3.25, PERIOD = 0.096, SPEED = 2.6;
const INPUT = 4 * C, EDGE = Math.exp(-RANGE*RANGE/6);
const alive = (s, i) => s[C * i + 3] > .1;

export class Rule {
    constructor(buffer) {
        const weights = new Float32Array(buffer);
        if (weights.length !== WIDTH * (INPUT + 1) + C * (WIDTH + 1) || !weights.every(Number.isFinite)) {
            throw new Error('Invalid cell weights');
        }
        let cursor = 0;
        const take = n => weights.subarray(cursor, cursor += n);
        this.w1 = take(WIDTH * INPUT);
        this.b1 = take(WIDTH);
        this.w2 = take(C * WIDTH);
        this.b2 = take(C);
        this.hidden = new Float32Array(WIDTH);
    }

    // The same two pointwise convolutions as Growing Emoji. The extra
    // directional derivative changes only the width of the first input.
    update(obs, out, start) {
        const { w1, b1, w2, b2, hidden } = this;
        for (let h = 0, w = 0; h < WIDTH; h++) {
            let y = b1[h];
            for (let j = 0; j < INPUT; j++) y += obs[j] * w1[w++];
            hidden[h] = Math.max(0, y);
        }
        // Same bounded residual and channel ordering as train.py.
        for (let c = 0, w = 0; c < C; c++) {
            let y = b2[c];
            for (let h = 0; h < WIDTH; h++) y += hidden[h] * w2[w++];
            out[start + c] = Math.max(-4, Math.min(4, obs[c] + y));
        }
    }
}

export class Cells {
    constructor(count, rule) {
        this.count = count;
        this.offline = -1;
        this.rule = rule;
        this.state = new Float32Array(C * count);
        this.next = new Float32Array(C * count);
        this.id = new Int32Array(K * count);
        this.dist2 = new Float32Array(K * count);
        this.degree = new Uint8Array(count);
        this.pre = new Uint8Array(count);
        this.obs = new Float32Array(INPUT);
    }

    seed(i) {
        this.erase(i);
        this.state.fill(1, C*i + 3, C*(i+1));
    }

    erase(i) {
        this.state.fill(0, C*i, C*(i+1));
    }

    // Small sorted lists, in metres. No fixed links or formation slots.
    sense(bodies) {
        const { count, degree, id, dist2 } = this;
        degree.fill(0);
        for (let i = 0; i < count; i++) {
            if (i === this.offline) continue;
            const p = bodies[i].p;
            for (let j = i + 1; j < count; j++) {
                if (j === this.offline) continue;
                const q = bodies[j].p;
                const x = q[0]-p[0], y = q[1]-p[1], z = q[2]-p[2];
                const d = x*x + y*y + z*z;
                if (d >= RANGE*RANGE) continue;
                for (let a = 0; a < 2; a++) {
                    const src = a ? i : j, dst = a ? j : i;
                    const base = dst*K, n = degree[dst];
                    if (n === K && d >= dist2[base+K-1]) continue;
                    let slot = Math.min(n, K-1);
                    while (slot && dist2[base+slot-1] > d) {
                        dist2[base+slot] = dist2[base+slot-1];
                        id[base+slot] = id[base+slot-1];
                        slot--;
                    }
                    id[base+slot] = src;
                    dist2[base+slot] = d;
                    if (n < K) degree[dst]++;
                }
            }
        }
    }

    living(s, i) {
        if (alive(s, i)) return true;
        for (let k = i*K; k < i*K+this.degree[i]; k++) {
            if (alive(s, this.id[k])) return true;
        }
        return false;
    }

    perceive(bodies, i) {
        const { state, id, degree, dist2, obs } = this;
        const p = bodies[i].p;
        obs.fill(0);
        obs.set(state.subarray(C*i, C*(i+1)));
        // First moments replace Sobel's left/right, near/far and up/down
        // taps on a lattice. The kernel is odd in each measured direction.
        for (let k = i*K; k < i*K+degree[i]; k++) {
            const j = id[k], q = bodies[j].p, d = dist2[k];
            // Two receptive fields. The first eight channels emphasize
            // nearby cells. The other eight reach across the radio radius.
            const near = Math.exp(-d/1.45)/(d+.10), far = .2*(Math.exp(-d/6)-EDGE);
            const x = q[0]-p[0], y = q[1]-p[1], z = q[2]-p[2];
            for (let c = 0; c < C; c++) {
                const value = state[j*C+c]*(c < 8 ? near : far);
                obs[C+c] += x*value;
                obs[2*C+c] += y*value;
                obs[3*C+c] += z*value;
            }
        }
        return obs;
    }

    step(bodies, random) {
        const { state, next, pre, count } = this;
        this.sense(bodies);
        next.set(state);
        for (let i = 0; i < count; i++) {
            pre[i] = this.living(state, i);
            // Sample independently. Always read state, never a partially
            // updated neighbor. Apply both life masks after every cell has fired or skipped.
            if (random() < .5) this.rule.update(this.perceive(bodies, i), next, C*i);
        }
        for (let i = 0; i < count; i++) {
            if (!pre[i] || !this.living(next, i)) state.fill(0, i*C, (i+1)*C);
            else state.set(next.subarray(C*i, C*(i+1)), C*i);
        }
    }
}
