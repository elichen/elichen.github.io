import { clamp } from '../../view.js';
import { random, v3, TAU } from '../../geometry.js';
import { Surface, limb } from './surface.js';

const { abs, sin, cos, exp } = Math;
export const path = z => .32 * sin(z * .56) + .3 + 3.9 * exp(-(((z + 15.8) / 5.85) ** 2)) - 2.8 * exp(-(((z + 28) / 6.3) ** 2));
export const width = z => 1.29 + .11 * sin(z * .62) + .07 * cos(z * 1.1);
export const margin = (x, z) => abs(x - path(z)) - width(z);

// Every grounded feature samples this height, including the bottom-most
// ring of each trunk. The walking surface is a little hollow from use.
export function height(x, z) {
    const outside = Math.max(margin(x, z) + .28, 0);
    const bank = clamp(outside * .74, 0, 1);
    const coarse = .28 * sin(.71 * x + .23 * z) + .21 * sin(.4 * x - .84 * z) + .11 * cos(2.15 * x + 1.24 * z);
    const fine = sin(4.71 * x + 1.1 * z) * cos(3.53 * z - .3 * x) + .42 * sin(8 * x + 9 * z);
    return .045 * sin(z * .86) - .017 * z + .01 * fine
        + bank * (.26 + coarse + .035 * fine) + Math.min(outside, 14) * (.069 + .04 * sin(.4 * z));
}

export function forestFloor(root, mat) {
    const surface = new Surface();
    // Fine grid by the trail, much coarser on the distant slopes.
    const coords = (size, scale) => {
        const v = [0];
        while (v.at(-1) < size) {
            const t = v.at(-1);
            v.push(t + .14 + Math.max(0, t - scale) * .072);
        }
        return v;
    };
    const side = coords(72, 6);
    const xs = side.slice(1).reverse().map(x => -x).concat(side);
    const zs = coords(23, 6).slice(1).reverse().concat(coords(90, 14).map(z => -z));
    const n = xs.length;
    zs.forEach((z, i) => {
        const center = path(z);
        const radius = width(z);
        xs.forEach((x, j) => {
            const k = surface.count;
            surface.point(x, height(x, z), z, x - center, radius, 1);
            if (i && j) surface.quad(k - n - 1, k - n, k, k - 1);
        });
    });
    surface.build(root, mat.soil);
}

// Broken chips with random tilt and ochre, gray and russet variations.
function gravel(root, mat, rand) {
    const chips = new Surface();
    for (let i = 0; i < 3600; ++i) {
        const z = 1 - 17 * rand();
        const offset = (rand() < .5 ? -1 : 1) * (1.7 - 1.7 * rand() ** 2.6);
        const x = path(z) + offset;
        const size = (.009 + .045 * rand() ** 4) * (.51 + abs(offset) * .48);
        const y = height(x, z) + .004;
        const first = chips.count;
        const phase = rand() * TAU, lift = size * (.22 + .56 * rand());
        const tone = .096 + .51 * rand();
        const green = tone * (.45 + .46 * rand());
        const blue = green * (.53 + .45 * rand());
        chips.point(x + .23 * size, y + lift, z + size * .1, 0, 0, tone, green, blue);
        for (let j = 0; j < 5; j++) {
            const a = phase + j * TAU / 5;
            const r = size * (.56 + .61 * rand());
            chips.point(x + cos(a) * r, y - r * .36, z + sin(a) * r, 0, 0, tone * .44, green * .44, blue * .44);
            chips.indices.push(first, first + (j + 1) % 5 + 1, first + j + 1);
        }
    }
    chips.build(root, mat.stone);
}

// Little curled tanoak leaves, blown mostly towards the edges of the path.
function litter(root, mat) {
    const leaves = new Surface(), rand = random(605);
    for (let i = 0; i < 980; i++) {
        const z = 5 - 21 * rand();
        const x = path(z) + (rand() < .5 ? -1 : 1) * (width(z) + .46 - rand() ** 2 * 1.65);
        const a = TAU * rand(), length = .033 + .087 * rand();
        const y = height(x, z) + .009;
        const tone = .11 + .65 * rand(), hue = .31 + rand() * .27;
        for (let j = 0; j <= 4; ++j) {
            const s = j / 4, w = sin(s * Math.PI) * length * .19;
            for (const side of [-1, 0, 1]) {
                const k = leaves.count;
                const col = tone * (side === 1 ? .62 : 1);
                leaves.point(x + s * length * cos(a) - side * w * sin(a), y + .29 * abs(w * side) + .27 * length * s ** 3,
                    z + s * length * sin(a) + side * w * cos(a), 0, 0, col, col * hue, col * .093);
                if (j && side !== -1) leaves.quad(k - 4, k - 3, k, k - 1);
            }
        }
    }
    leaves.build(root, mat.stone);
}

// Hand-split rails. Each face has its own grain coordinates and hard edge.
// Unequal widths, a gentle bow and a bevel keep the silhouette irregular.
function timber(wood, a, b, w, h, rand) {
    const along = b.clone().sub(a);
    const length = along.length();
    along.normalize();
    const right = v3().crossVectors(along, abs(along.y) > .8 ? v3(0, 0, 1) : v3(0, 1, 0)).normalize();
    const up = v3().crossVectors(along, right);
    const tint = .72 + .46 * rand(), phase = rand() * TAU;
    const halfW = w / 2, halfH = h / 2;
    const outline = [[-.76, -1], [.84, -1], [1, -.87], [1, .78], [.79, 1], [-.88, 1], [-1, .84], [-1, -.78]];
    const rings = Array.from({ length: 7 }, (_, i) => {
        const p = a.clone().lerp(b, i / 6);
        p.y += sin(i * Math.PI / 6) * sin(phase) * .025;
        const twist = .098 * sin(phase + i * .36);
        return outline.map(([x, y]) => p.clone()
            .addScaledVector(right, halfW * (x + y * twist) * (.88 + rand() * .23))
            .addScaledVector(up, halfH * (y - x * twist) * (.91 + rand() * .2))
            .addScaledVector(along, (rand() - .5) * .014));
    });
    for (let j = 0; j < 8; ++j) {
        const color = tint * (.85 + .25 * rand());
        for (let i = 0; i < rings.length; i++) {
            const k = wood.count;
            for (const side of [j, j + 1]) {
                const p = rings[i][side % 8];
                wood.point(p.x, p.y, p.z, phase + side * .276, phase + length * i / 6.6, color);
            }
            if (i) wood.quad(k - 2, k - 1, k + 1, k);
        }
    }
    for (const ring of [rings[0], rings.at(-1)]) {
        const k = wood.count;
        for (const [i, p] of ring.entries()) {
            wood.point(p.x, p.y, p.z, .32 * outline[i][0], .36 * outline[i][1], tint * 1.1);
        }
        for (let i = 1; i < 7; ++i) wood.indices.push(k, k + i, k + i + 1);
    }
}

export function trail(root, mat) {
    const rand = random(3625);
    gravel(root, mat, rand);
    litter(root, mat);
    const wood = new Surface();
    const posts = [];
    for (const sign of [-1, 1]) {
        const first = sign === 1 ? .08 : -.84;
        const extra = random(567 + sign);
        function post(z, i, prev, roll) {
            const x = path(z) + sign * (width(z) + .12 + roll() * .14);
            const p = v3(x, height(x, z), z);
            posts.push(p);
            const top = p.clone().add(v3((roll() - .5) * .087, .73 + roll() * .24, roll() * .06));
            const base = p.clone().add(v3(0, -.22, 0));
            timber(wood, base, top, .145, .146, roll);
            if (sign < 0 && i === 1 && z < 0) bananaSlug(root, mat, top);
            if (prev) {
                for (const h of [.215, .575]) {
                    const off = v3(.096 * sign, h + .042 * (i % 2), 0);
                    const delta = prev.clone().sub(p).normalize().multiplyScalar(.095);
                    timber(wood, prev.clone().add(off).add(delta), p.clone().add(off).sub(delta), .083, .13 + roll() * .03, roll);
                }
            }
            return p;
        }
        const near = post(first, 0, null, rand);
        let prev = near;
        for (let i = 1, z = first - 1.83 - rand() * .47; z > -31; i++, z -= 1.83 + rand() * .47) {
            prev = post(z, i, prev, rand);
        }
        // A physically narrower window places the viewer farther back.
        prev = near;
        for (let i = 1; i <= 7; i++) {
            prev = post(first + 2.11 * i, i, prev, extra);
        }
    }
    wood.build(root, mat.rail);
    return posts;
}

// A banana slug peering over the post. The tail follows the split edge
// down to the far side, while the mantle rises above the wet foot.
function bananaSlug(root, mat, top) {
    const skin = new Surface();
    const point = (x, y, z, r) => [top.x + x, top.y + y, top.z + z, r];
    limb(skin, [
        point(-.08, -.033, -.031, .002), point(-.081, -.011, -.028, .007),
        point(-.076, .003, -.023, .009), point(-.065, .008, -.015, .012),
        point(-.046, .011, -.005, .014), point(-.021, .013, .004, .016),
        point(.006, .014, .008, .017), point(.024, .017, .009, .021),
        point(.045, .019, .008, .022), point(.064, .019, .004, .018),
        point(.078, .024, .002, .014), point(.093, .033, .002, .015),
        point(.104, .035, .002, .011), point(.109, .034, .002, .003),
    ], 16);
    for (const side of [-1, 1]) {
        const eye = point(.118, .078, side * .022, .0032);
        limb(skin, [point(.094, .041, side * .006, .005), point(.106, .063, side * .015, .002), eye], 7, .69);
        limb(skin, [eye, point(.119, .081, side * .023, .0018)], 7, .012);
        limb(skin, [point(.097, .031, side * .007, .0035), point(.124, .034, side * .015, .0012)], 6, .82);
    }
    for (let i = 0; i < skin.count; i++) {
        // Softly flex the neck and upper tentacles in the vertex shader.
        skin.uvs[i * 2] = skin.positions[i * 3] - top.x;
        skin.uvs[i * 2 + 1] = skin.positions[i * 3 + 1] - top.y;
    }
    skin.build(root, mat.slug);
}
