// The visitor's hand, drawn from capsules that melt into each other (a distance field, meshed once at load). The same size as the box in the physics (things.js).
// Its frame: x along the fingers, y across the palm (the thumb at +y), z out of the back of the hand. The palm looks along -z, at the fly.
import * as THREE from 'three';
import { HAND } from './things.js';

const BONES = [   // from, to, radius at each end, cm
    [[-6.5, 0, 0], [-15, 0, 0.1], 2.1, 2.5],                                                    // wrist
    [[-5.5, 1.6, 0], [0.6, 2.5, 0], 1.35, 1.0], [[-5.5, 0.5, 0], [1, 0.9, 0.1], 1.35, 1.05], [[-5.5, -0.7, 0], [0.8, -0.8, 0.1], 1.3, 1.0], [[-5.5, -1.7, 0], [0, -2.5, 0], 1.25, 0.95],   // palm
    [[0.6, 2.6, 0], [4.4, 3.1, -0.1], 0.82, 0.7], [[4.4, 3.1, -0.1], [7.4, 3.3, -0.7], 0.7, 0.55],  // fingers, a little bent
    [[1, 0.9, 0.1], [5.2, 1.1, 0], 0.85, 0.72], [[5.2, 1.1, 0], [8.5, 1.1, -0.7], 0.72, 0.56],
    [[0.8, -0.8, 0.1], [4.8, -0.95, 0], 0.82, 0.7], [[4.8, -0.95, 0], [8, -1.05, -0.7], 0.7, 0.54],
    [[0, -2.5, 0], [3.2, -2.9, -0.1], 0.72, 0.6], [[3.2, -2.9, -0.1], [5.8, -3.1, -0.6], 0.6, 0.47],
    [[-5, 1.8, -0.4], [-1.9, 4.1, -0.9], 1.25, 0.9], [[-1.9, 4.1, -0.9], [1, 5.1, -1.2], 0.82, 0.62],   // thumb
].map(([a, b, r, s]) => ({ a, r, s, d: b.map((v, i) => v - a[i]), l2: b.reduce((q, v, i) => q + (v - a[i]) ** 2, 0) }));
const MELT = 0.28;
function field(x, y, z) {
    let sum = 0;
    for (const { a, d, l2, r, s } of BONES) {
        const px = x - a[0], py = y - a[1], pz = z - a[2], t = Math.min(1, Math.max(0, (px * d[0] + py * d[1] + pz * d[2]) / l2));
        sum += Math.exp(-(Math.hypot(px - t * d[0], py - t * d[1], pz - t * d[2]) - r - t * (s - r)) / MELT);
    }
    return -MELT * Math.log(sum);
}

// surface nets: one vertex in each cell that the surface crosses, one square across each edge that it crosses
function skin() {
    const h = 0.28, lo = [-14, -4.6, -2.9], n = [87, 40, 21], id = (i, j, k) => (i * n[1] + j) * n[2] + k, f = new Float32Array(n[0] * n[1] * n[2]), cell = new Int32Array(f.length).fill(-1), v = [], tri = [];
    for (let i = 0; i < n[0]; i++) for (let j = 0; j < n[1]; j++) for (let k = 0; k < n[2]; k++) f[id(i, j, k)] = field(lo[0] + i * h, lo[1] + j * h, lo[2] + k * h);
    for (let i = 0; i < n[0] - 1; i++) for (let j = 0; j < n[1] - 1; j++) for (let k = 0; k < n[2] - 1; k++) {
        const c = [0, 0, 0]; let m = 0;
        for (let e = 0; e < 12; e++) {
            const ax = e >> 2, p = [0, 0, 0], q = [0, 0, 0], o = [(ax + 1) % 3, (ax + 2) % 3]; p[o[0]] = q[o[0]] = e & 1; p[o[1]] = q[o[1]] = e >> 1 & 1; q[ax] = 1;
            const a = f[id(i + p[0], j + p[1], k + p[2])], b = f[id(i + q[0], j + q[1], k + q[2])];
            if (a < 0 === b < 0) continue;
            const t = a / (a - b); m++;
            for (let x = 0; x < 3; x++) c[x] += p[x] + t * (q[x] - p[x]);
        }
        if (m) { cell[id(i, j, k)] = v.length / 3; v.push(lo[0] + h * (i + c[0] / m), lo[1] + h * (j + c[1] / m), lo[2] + h * (k + c[2] / m)); }
    }
    for (let i = 1; i < n[0] - 1; i++) for (let j = 1; j < n[1] - 1; j++) for (let k = 1; k < n[2] - 1; k++) for (let ax = 0; ax < 3; ax++) {
        const step = [0, 0, 0]; step[ax] = 1;
        const a = f[id(i, j, k)] < 0, b = f[id(i + step[0], j + step[1], k + step[2])] < 0;
        if (a === b) continue;
        const u = [0, 0, 0], w = [0, 0, 0]; u[(ax + 1) % 3] = 1; w[(ax + 2) % 3] = 1;
        const q = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([s, t]) => cell[id(i - s * u[0] - t * w[0], j - s * u[1] - t * w[1], k - s * u[2] - t * w[2])]);
        if (!a) q.reverse();
        tri.push(q[0], q[1], q[2], q[0], q[2], q[3]);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setIndex(tri); g.computeVertexNormals();
    return g;
}

export function hand() {
    const group = new THREE.Group(), add = (geometry, color, roughness) => { const m = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness, side: THREE.DoubleSide })); m.castShadow = true; group.add(m); return m; };
    add(skin(), '#c68e6c', 0.62);
    const sleeve = new THREE.CylinderGeometry(3.1, 3.9, 26, 40, 1, true); sleeve.rotateZ(Math.PI / 2);
    add(sleeve, '#3f6f8f', 0.95).position.x = -24.5;
    const cuff = new THREE.TorusGeometry(3.1, 0.35, 12, 40); cuff.rotateY(Math.PI / 2);
    add(cuff, '#3f6f8f', 0.95).position.x = -11.5;
    for (const [x, y, z, r] of [[7.5, 3.3, -0.2, 0.42], [8.6, 1.1, -0.2, 0.44], [8.1, -1.05, -0.2, 0.42], [5.9, -3.1, -0.18, 0.36], [1, 5.1, -0.65, 0.48]]) {      // nails
        const s = new THREE.SphereGeometry(r, 20, 12); s.scale(1.15, 0.85, 0.3); s.rotateY(0.2); add(s, '#e2b59c', 0.35).position.set(x - 0.1, y, z);
    }
    group.visible = false;
    group.userData.half = HAND.half;
    return group;
}
