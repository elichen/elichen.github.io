import { random, TAU } from '../../geometry.js';
import { margin, height } from './ground.js';
import { Surface, limb } from './surface.js';

const { abs, sin, cos, exp, hypot, max, min } = Math;

// These trees frame the bend. In between them is a break in the canopy
// facing the morning sun. More distant trees are seeded around the clearing.
function grove(rand) {
    const trees = [
        [-3.98, -5.6, 1.46], [4.25, -5.96, 1.2], [3.61, -7.76, .43],
        [-4.83, -8.37, .66], [-.47, -10.38, 1.04], [-1.78, -12.11, .23],
        [-6.83, -11.79, 1.17], [6.78, -11.37, 1.38], [8.41, -10.87, .54],
        [.51, -17.6, 1.14], [1.72, -16.81, .27], [7.59, -17.82, .87],
        [-.48, -15.02, .53], [-8.98, -17.8, 1.32], [-3.2, -18.7, .56],
        [5.05, -22, 1.42], [2.63, -23.6, .74], [-5.38, -24.6, 1.04],
    ];
    for (let i = 0; i < 1900; i++) {
        const z = -3.6 - rand() * 73;
        const x = (rand() - .5) * min(145, 13 - 3.06 * z);
        const r = .13 + rand() ** 2 * 1.27;
        if (z > -19 && abs(x) < 9 || margin(x, z) < r * 1.2 + .56) continue;
        if (abs(x - z * .37) < r + .038 * abs(z)) continue;
        if (trees.some(([a, b, radius]) => hypot(a - x, b - z) < radius + r + 1.45)) continue;
        trees.push([x, z, r]);
    }
    return trees.sort((a, b) => b[1] - a[1]);
}

// Scale the base fluting independently of the fine bark ridges. The largest
// flutes continue as individual roots under the groundcover.
function redwood(bark, roots, [x, z, r], rand) {
    const y = height(x, z), distance = hypot(x, z);
    const close = distance < 21;
    const budget = distance < 13 ? 152 : close ? 68 : distance < 38 ? 25 : 12;
    const sides = max(9, Math.round(budget * min(1, .34 + r * .64)));
    const rings = close ? [-.8, -.22, 0, .12, .29, .53, .91, 1.4, 2, 2.9, 4, 5.5, 7.5, 10, 14, 20, 32, 75]
        : [-1, .22, 1.15, 3.6, 8, 17, 34, 81];
    const phase = TAU * rand(), flutes = 6 + Math.floor(rand() * 5);
    const lean = .018 * (rand() - .5) / (.18 + r);
    const tone = .61 + .6 * rand(), hue = .82 + .44 * rand();
    const repeats = max(1, Math.round(TAU * r / 1.57));
    for (let i = 0; i < rings.length; i++) {
        const h = rings[i], rise = max(h, 0);
        const taper = 1 - .0076 * rise;
        const flare = exp(-rise * 1.26 / r);
        const dx = lean * rise + .1 * sin(phase + rise * .32);
        for (let j = 0; j <= sides; j++) {
            const k = bark.count;
            const a = j * TAU / sides;
            const f = a * flutes + phase;
            const wave = .025 * sin(phase + h * 1.47 + 3 * a) + .032 * sin(h * .42 + a * 7);
            const angle = a + wave * .35;
            const flute = (.5 + .5 * cos(f + wave * 1.38)) ** 2;
            const ridge = .42 * sin(angle * 19 + phase) + .33 * sin(angle * 32 + phase * 3)
                + .25 * sin(angle * 53 + h * .5);
            const radius = r * taper * (1 + (.046 + flare * .1) * ridge + flare * (.16 + flute * .44)
                + .045 * sin(angle * 4 + phase + h * .16) + .035 * cos(angle * 9 - phase) + flute * .06);
            const value = tone * (.77 + .31 * ridge + .15 * flute) * (1 - .31 * flare);
            const u = repeats * (angle / TAU) + phase;
            const v = phase + h * .343 + sin(5 * a + phase) * .038 + wave;
            bark.point(x + radius * cos(a) + dx, y + h, z - radius * sin(a), u, v, value * hue, value, value / hue);
            if (i && j) bark.quad(k - sides - 2, k - sides - 1, k, k - 1);
        }
    }
    if (!close) return;
    for (let j = 0; j < flutes; ++j) {
        const a = (TAU * j - phase) / flutes;
        const length = r * (1.1 + 1.57 * rand()), bend = .73 * (rand() - .5);
        const knots = [];
        for (const [t, lift, radius] of [[0, 1.08, .28], [.16, .51, .27], [.39, .19, .21], [.66, .042, .155], [.83, .015, .093], [1, -.06, .025]]) {
            const ax = x + (r + length * t) * cos(a + bend * t);
            const az = z - (r + length * t) * sin(a + bend * t);
            const surface = margin(ax, az) < 0 ? -.22 : 0;
            knots.push([ax, height(ax, az) + lift * r + surface, az, radius * r]);
        }
        limb(roots, knots, 10, tone * .74, a);
    }
}

export function trees(group, mat) {
    const rand = random(571);
    const forest = grove(rand);
    const near = new Surface(), far = new Surface(), roots = new Surface();
    forest.forEach(tree => redwood(tree[1] > -35 ? near : far, roots, tree, rand));
    // Fallen nurse logs, partly submerged in the banks.
    for (const [x, z, dx, dz, r] of [[-2.04, -8.04, -4.1, -3.66, .31], [2.52, -3.5, 3.8, -.65, .29],
        [-4.8, -14.3, 4.1, .51, .49], [3.6, -8.21, 4.28, -2.9, .34], [-1.21, -6.71, -3.2, .36, .14]]) {
        const y = height(x, z) + r * .61;
        const end = height(x + dx, z + dz) + r * .36;
        const knots = Array.from({ length: 8 }, (_, i) => {
            const t = i / 7;
            return [x + t * dx, y + t * (end - y) + .07 * rand(), z + t * dz, r * (1 - t * .33)];
        });
        limb(roots, knots, 21, .8, rand() * TAU);
        for (const i of [2, 5]) {
            const [ax, ay, az] = knots[i];
            limb(roots, [[ax, ay, az, .118], [ax + .4, ay + .39, az + .1, .04]], 7, .71);
        }
    }
    near.build(group, mat.bark);
    roots.build(group, mat.bark);
    far.build(group, mat.distant);
    return forest;
}
