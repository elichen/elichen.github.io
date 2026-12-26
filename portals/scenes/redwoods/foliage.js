import { random, TAU, v3 } from '../../geometry.js';
import { margin, height } from './ground.js';
import { Surface, limb } from './surface.js';

const { abs, sin, cos, hypot, max } = Math;

// A curved blade with a real midrib fold. The frond keeps its orientation
// when the eye moves. The alpha texture only cuts out the small leaflets.
function spray(surface, base, angle, reach, rise, sag, width, bank, color, cuts, center = .5) {
    const dx = cos(angle), dz = sin(angle);
    const cross = cuts <= 2 ? 1 : 2;
    for (let i = 0; i <= cuts; i++) {
        const t = i / cuts;
        const h = t * (rise + sag * (1 - t));
        const distance = reach * (t * .74 + t * t * .26);
        const roll = bank * (.64 + .36 * t);
        for (let j = 0; j <= cross; j++) {
            const k = surface.count, u = j / cross;
            const side = width * (u - center - (.5 - center) * t);
            const offset = side * cos(roll);
            const lift = side * sin(roll) + .16 * abs(side);
            const shade = color * (.31 + .79 * Math.sqrt(t));
            surface.point(base.x + dx * distance - dz * offset, base.y + h + lift, base.z + dz * distance + dx * offset,
                u, t, shade, shade, shade * .96);
            if (i && j) surface.quad(k - cross - 2, k - cross - 1, k, k - 1);
        }
    }
}

function fern(pinnae, posts, x, z, size, rand) {
    const base = v3(x, height(x, z) - .07, z);
    const detailed = z > -12;
    const count = detailed ? 15 : 8;
    const phase = TAU * rand();
    const neighbors = posts.filter(p => Math.abs(p.z - z) < 1.9 && Math.abs(p.x - x) < 1.9);
    for (let j = 0; j < count; j++) {
        const elevation = j / count;
        const length = size * (.87 + .4 * rand());
        let reach = length * (.94 - .72 * elevation ** 2);
        const rise = length * (.02 + .71 * elevation + .24 * rand());
        const sag = length * (1.34 - elevation + .26 * rand());
        const angle = phase + j * 2.4 + .41 * rand();
        const dx = cos(angle), dz = sin(angle);
        const roll = (rand() - .5) * 1.61, tint = .56 + .87 * rand();
        for (const p of neighbors) {
            const along = (p.x - x) * dx + (p.z - z) * dz;
            const across = (p.x - x) * dz - (p.z - z) * dx;
            if (along > 0 && abs(across) < .23) reach = Math.min(reach, along - .18);
        }
        // High fronds can arch over the rail. Lower ones stop just behind it.
        if (neighbors.length && rise + base.y < .78 && margin(x + dx * reach, z + dz * reach) < .37) {
            reach = Math.min(reach, margin(x, z) - .32);
        }
        const cuts = z < -12 || z > 2 ? 2 : z < -8 || size < .48 ? 4 : 7;
        if (reach > .04) spray(pinnae, base, angle, reach, rise, sag, .26 * length, roll, tint, cuts);
    }
}

// Three notched leaflets on a stem, clustered in small patches of sorrel.
function sorrel(leaves, x, z, size, rand) {
    const y = height(x, z), h = y + size * (1.5 + 2.51 * rand());
    const phase = rand() * TAU;
    const color = .6 + .84 * rand();
    const stem = leaves.count;
    leaves.point(x - .002, y - .04, z, 0, 0, .13, .31, .01);
    leaves.point(x + .002, y - .04, z + .003, 0, 0, .15, .36, .02);
    leaves.point(x, h, z, 0, 1, .24, .42, .03);
    leaves.indices.push(stem, stem + 1, stem + 2);
    for (let j = 0; j < 3; ++j) {
        const a = phase + TAU * j / 3, tilt = .61 * rand() - .28;
        const k = leaves.count;
        for (const [i, [u, v]] of [[0, 0], [-.61, .7], [-.36, 1], [0, .84], [.36, 1], [.61, .7]].entries()) {
            const r = size * v, w = size * u;
            const brightness = color * (i ? 1 : .46);
            leaves.point(x + r * cos(a) - w * sin(a), h + r * tilt + abs(w) * .27, z + r * sin(a) + w * cos(a),
                u, v, brightness * .111, brightness * .26, brightness * .019);
            if (i > 1) leaves.indices.push(k, k + i - 1, k + i);
        }
    }
}

function understory(root, mat, posts, rand) {
    const blades = new Surface(), leaves = new Surface();
    for (const [x, z, r] of [[-1.94, -3.48, 1.04], [2.13, -3.25, 1.01], [-2.16, -5.14, 1.12],
        [2.37, -5.11, 1.01], [-1.86, -6.6, .92], [-1.04, -8.54, .72]]) fern(blades, posts, x, z, r, rand);
    for (let i = 0; i < 620; ++i) {
        const z = -.44 - rand() * 22;
        const x = (rand() - .5) * (8 - z * 1.58);
        if (margin(x, z) < .28) continue;
        fern(blades, posts, x, z, .31 + rand() ** 2 * .89, rand);
    }
    const extra = random(154);
    for (let i = 0; i < 144; i++) {
        const z = -.9 + extra() * 9, x = (extra() - .5) * 10;
        if (margin(x, z) > .47) fern(blades, posts, x, z, .37 + extra() * .68, extra);
    }
    for (let i = 0; i < 215; ++i) {
        const bx = (rand() - .5) * 12, bz = -.5 - rand() * 11;
        const r = .036 + rand() * .04;
        for (let j = 0; j < 17; ++j) {
            const x = bx + rand() - .5, z = bz + rand() - .5;
            if (margin(x, z) > .07) sorrel(leaves, x, z, r * (.73 + rand() * .7), rand);
        }
    }
    for (let j = 0; j < 4; ++j) {
        spray(blades, v3(2.20, .36, -2.25), Math.PI + .04 + .15 * j, 1.17 - j * .12,
            .46 + j * .13, 1.41 - j * .21, .33, -.46 + .52 * j, 1.16, 10);
    }
    blades.build(root, mat.fern);
    leaves.build(root, mat.sorrel);
}

function sapling(wood, leaf, x, z, h, rand) {
    const y = height(x, z);
    const count = h > 2 ? 6 : 3;
    const trunk = [[x, y - .12, z, .023 * h]];
    let a = rand() * TAU;
    for (let j = 0; j < count; j++) {
        const t = (j + 1) / count;
        a += 2.4;
        const p = v3(x + h * t * .135 * sin(x + z + t), y + h * t * .82, z + h * t * .091 * cos(z + t));
        trunk.push([p.x, p.y, p.z, h * (.017 - .016 * t)]);
        const l = h * (.15 + rand() * .16);
        const q = p.clone().add(v3(cos(a) * l, l * .48, sin(a) * l));
        if (z > -16) {
            const bend = p.clone().lerp(q, .51);
            bend.y += .075 * l * sin(a * 3);
            bend.z -= .089 * l * cos(x * a);
            limb(wood, [[...p, h * .009], [...bend, h * .0063], [...q, h * .002]], 5, .52);
        } else {
            limb(wood, [[...p, h * .009], [...q, h * .002]], 3, .52);
        }
        for (let k = -1; k <= 1; ++k) {
            const size = h * (.18 + rand() * .18);
            spray(leaf, q, a + k * 1.18, size * .87, size * (.13 + .71 * rand()), size * .53, size * .94,
                rand() * 2.1 - 1.05, .52 + rand() * .92, z > -20 ? 3 : 2);
        }
    }
    limb(wood, trunk, z > -20 ? 6 : 4, .59);
}

function canopy(wood, needles, [x, z, r], rand) {
    const y = height(x, z);
    const n = z > -24 ? 16 : 8;
    const start = r > 1 ? 8 : 3.7 + rand() * 3;
    for (let j = 0; j < n; ++j) {
        const a = j * 2.4 + rand() * .66;
        const h = start + j * (z > -24 ? .78 : 2.42) + rand() * .65;
        const length = 1.37 + r + rand() * 2.78;
        const origin = v3(x, y + h, z);
        const end = origin.clone().add(v3(length * cos(a), (rand() - .65) * 1.3, length * sin(a)));
        const mid = origin.clone().lerp(end, .57);
        mid.y += rand() * .92 - .51;
        const size = length * .35;
        if (z > -30) limb(wood, [[...origin, size * .082], [...mid, size * .05], [...end, .02]], 5, .56);
        for (let k = 0; k < 5; k++) {
            const base = mid.clone().lerp(end, k / 5);
            const spread = size * (.95 + rand() * .86);
            spray(needles, base, a + (k % 2 ? 1 : -1) * (1.32 - k * .21), spread, spread * (rand() - .71),
                spread * .36, spread * 1.33, (rand() - .5) * 1.83, .63 + rand() * .88, 2, .34);
        }
    }
}

export function foliage(group, mat, trees, posts) {
    const rand = random(9749);
    understory(group, mat, posts, rand);
    const wood = new Surface(), leaf = new Surface(), needles = new Surface();
    for (const [x, z, h] of [[3.06, -4.42, 4.61], [-3.89, -7.06, 3.40], [-3.1, -9.2, 2.2],
        [4.08, -8.92, 3.42], [.25, -12.78, 2.86]]) sapling(wood, leaf, x, z, h, rand);
    for (let i = 0; i < 395; i++) {
        const z = -5.8 - rand() * 40, x = (rand() - .5) * (-2 * z + 5);
        const h = .8 + rand() ** 2 * 6;
        if (margin(x, z) < .6 + .28 * h) continue;
        sapling(wood, leaf, x, z, h, rand);
    }
    for (const tree of trees) {
        if (hypot(tree[0], tree[1]) < 28) canopy(wood, needles, tree, rand);
    }
    const tip = v3(-1.45, 2.29, -2.43);
    limb(wood, [[-3.27, 3.67, -4.3, .071], [-2.69, 3.18, -3.8, .049], [-2.41, 3.08, -3.34, .03],
        [-1.86, 2.64, -3.09, .021], [...tip, .009]], 8);
    spray(leaf, tip, .84, .72, -.29, .32, .61, -.79, 1, 6);
    spray(leaf, tip, -1.23, .61, .075, .031, .56, .52, 1, 5);
    spray(leaf, v3(-1.86, 2.64, -3.09), 1.36, .59, -.61, .18, .73, -.95, .9, 5);
    spray(leaf, v3(-2.41, 3.08, -3.34), 1.13, .64, -.52, .36, .69, .34, .88, 5);
    spray(leaf, v3(-1.82, 2.63, -3.09), -.01, .61, -.35, .2, .63, 1.13, 1.14, 5);
    spray(leaf, tip, 1.73, .41, -.43, .136, .47, -.49, .89, 5);
    wood.build(group, mat.branch);
    leaf.build(group, mat.oak);
    needles.build(group, mat.needles);
}
