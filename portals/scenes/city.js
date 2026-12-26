import * as T from '../vendor/three/three.module.min.js';
import {
    basic, lit, group, mesh, box, ball, panel, cylinder, rod, curve, batch, backdrop,
    glow, paint, random, TAU, loadTextures,
} from '../geometry.js';
import { precipitation, steam, wetDeck } from '../weather.js';

const pink = 0xff1243, ice = 0x5efcff, amber = 0xff7736;
const iron = lit(0x192631, 35, 0x637686);
const black = lit(0x060e1a, 32, 0x354751);
const cable = basic(0x050c15);
const redLight = basic(pink, 5), blueLight = basic(ice, 3.5);
const orangeLight = basic(amber, 4.8);

export default async function city() {
    const [maps] = await Promise.all([
        loadTextures('sky', 'stores', 'mirai', 'steel'), document.fonts.load('700 64px Neon'),
    ]);
    const world = new T.Scene();
    world.fog = new T.Fog(0x326b82, 11, 88);
    const sky = backdrop(world, maps.sky, .79, .268, 1.04);
    world.add(new T.HemisphereLight(0xb8e9ff, 0x734662, .72));
    const skyLight = new T.DirectionalLight(0x74ebff, 2.4);
    skyLight.position.set(3, 4, -5);
    world.add(skyLight);
    const neon = new T.PointLight(0xff1450, 48, 10);
    neon.position.set(-3.2, 3.5, -6.4);
    world.add(neon);
    const cold = new T.PointLight(0x36dfff, 43, 9);
    cold.position.set(3.6, 3, -5.6);
    world.add(cold);

    const plate = basic(0x8196b0, .64, maps.steel);
    const floor = wetDeck(world);
    towers(world, maps.steel);
    const block = group(world);
    market(block, maps, plate);
    railing(block, plate);
    wires(block);
    batch(block);

    const sign = billboard(world, maps.mirai, plate);
    const person = traveler(world);
    const traffic = airTraffic(world);
    const rain = precipitation(world, false);
    const vents = [
        steam(world, -3.14, .06, -5.68, 1.05, 0xff7176, .23),
        steam(world, 3.5, .03, -7.4, 1.4, 0x50c6ff, .27),
        steam(world, -4.2, 2.98, -8.4, .78, 0xacdcff, .22),
    ];

    return {
        world, floor, bloom: .49, elevation: 1.53, horizon: .61, scale: 1.22,
        update({ time, weather, shape: { narrow, height }, pixels, camera }) {
            const zOff = Math.max(0, camera.position.z);
            world.fog.near = 11 + zOff;
            world.fog.far = 88 + zOff;
            sky.size.value = 1.05 + narrow * .34;
            sky.middle.value = .264 + narrow * .105;
            sign.position.x = 5.46 - 2.47 * narrow;
            sign.position.y = .18 + narrow * 1.27;
            person.position.x = -.81 + .4 * narrow;
            person.rotation.y = -.13 + Math.sin(time * .7) * .016;
            floor.material.uniforms.clock.value = time;
            floor.material.uniforms.raining.value = weather ? 1 : 0;
            rain(time, weather, pixels / height);
            traffic(time);
            for (const vent of vents) vent(time);
        },
    };
}

// Characters are baked to the sign face once. The tubes, frames, standoffs
// and light spilling onto the wall have their own positions in the scene.
function neonSign(parent, x, y, z, w, h, text, color, angle, vertical = true) {
    const root = group(parent, x, y, z);
    root.rotation.y = angle;
    const ink = '#' + color.toString(16).padStart(6, '0');
    const map = paint(vertical ? 220 : 860, vertical ? 860 : 220, (ctx, width, height) => {
        ctx.fillStyle = '#070d1b';
        ctx.fillRect(0, 0, width, height);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 5;
        ctx.shadowBlur = 15;
        ctx.shadowColor = ink;
        ctx.beginPath();
        ctx.roundRect(12, 12, width - 24, height - 24, 20);
        ctx.stroke();
        ctx.stroke();
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.font = '700 166px Neon, sans-serif';
        for (let i = 0; i < text.length; i++) {
            ctx.save();
            const offset = 45 + (i + .5) * 770 / text.length;
            ctx.translate(vertical ? 110 : offset, vertical ? offset : 110);
            if (vertical && text[i] === 'ー') ctx.rotate(Math.PI / 2);
            ctx.fillStyle = ink;
            ctx.shadowBlur = 27;
            ctx.globalAlpha = .86;
            ctx.fillText(text[i], 0, 4);
            ctx.shadowBlur = 7;
            ctx.globalAlpha = 1;
            ctx.strokeStyle = '#ffffffce';
            ctx.lineWidth = 2.7;
            ctx.strokeText(text[i], 0, 4);
            ctx.restore();
        }
    });
    box(root, iron, 0, 0, -.115, w + .12, h + .13, .21);
    panel(root, basic(0xffffff, 2.56, map), 0, 0, 0, w, h);
    glow(root, color, 0, 0, .15, w * 2.65, h * 1.7, .19);
    return root;
}

function market(parent, maps, plate) {
    const paper = paint(256, 256, ctx => {
        const g = ctx.createLinearGradient(0, 0, 0, 256);
        g.addColorStop(0, '#39080c');
        g.addColorStop(.22, '#be1d08');
        g.addColorStop(.5, '#ff7236');
        g.addColorStop(.78, '#ce1c0b');
        g.addColorStop(1, '#180820');
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, 256, 256);
        ctx.fillStyle = '#4507007f';
        for (let i = 0; i < 32; i++) ctx.fillRect(0, i * 8, 256, 1.7);
        ctx.font = '700 77px Neon';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#34080d';
        for (let i = 0; i < 3; i++) ctx.fillText('酒', 43 + i * 85, 153);
    });
    const lantern = basic(0xffffff, 1.83, paper);
    const left = group(parent, -4.8, 0, -6.21);
    left.rotation.y = Math.PI / 2;
    const right = group(parent, 4.85, 0, -3.24);
    right.rotation.y = -Math.PI / 2;
    for (const side of [left, right]) {
        const span = side === left ? 10.8 : 9.5;
        box(side, plate, 0, 3.36, -1.61, span, 6.72, 3.2);
        panel(side, basic(0xffffff, side === left ? 1.12 : .66, maps.stores), 0, 3.36, 0, span, 6.72);
        box(side, plate, 0, 7.56, -2.15, span, 2.42, 4.3);
        box(side, black, 0, .078, .47, span, .156, 1.1);
        box(side, iron, 0, .14, 1.02, span, .04, .05);
        for (const h of [3.5, 3.68, 6.53]) box(side, black, 0, h, .18, span + .1, .11, .47);
        for (const px of [-.49, -.173, .151, .49]) {
            cylinder(side, iron, px * span, 3.4, .14, .102, 6.8);
            for (const h of [.62, 2.8, 4.45, 5.23]) cylinder(side, black, px * span, h, .14, .133, .08);
            box(side, black, px * span, 3.06, .54, .074, .1, 1.25);
        }
        for (const px of [-.32, 0, .32]) {
            box(side, plate, px * span, 3.19, .54, .314 * span, .137, 1.27).rotation.x = .18;
            box(side, side === left ? orangeLight : blueLight, px * span, 3.01, .83, .29 * span, .026, .04);
        }
        for (let i = 0; i < 4; i++) {
            const px = -span * .42 + i * .64;
            const obj = group(side, px, 2.57, .86);
            cylinder(obj, cable, 0, .31, 0, .014, .4);
            ball(obj, lantern, 0, 0, 0, .188, .314, .188).rotation.y = .46;
            for (const y of [-.282, .282]) cylinder(obj, iron, 0, y, 0, .134, .064);
            glow(obj, 0xff3616, 0, -.05, .22, 1.3, 1.43, .27);
        }
    }
    neonSign(left, -3.6, 3.33, 1.22, 3.32, .75, 'ラーメン', 0xff6b30, 0, false);
    neonSign(left, .02, 3.33, 1.22, 3.25, .58, '未来市場', 0x36c9ff, 0, false);
    neonSign(right, .7, 3.32, 1.22, 3.31, .77, 'ロボット', 0x5ecfff, 0, false);

    for (const [x, y, z, w, h, text, color, angle] of [
        [-3.2, 3.74, -6.73, .756, 3.02, '電脳市場', 0xff1432, .24],
        [-3.82, 3.22, -10.65, .55, 2.14, 'ホテル', ice, .34],
        [3.13, 3.02, -4.4, .465, 1.81, '夜空バー', ice, -.29],
    ]) {
        neonSign(parent, x, y, z, w, h, text, color, angle);
        for (const dy of [-h * .42, h * .42]) {
            const wall = Math.sign(x) * 4.86;
            box(parent, iron, (wall + x) * .5, y + dy, z - .16, Math.abs(wall - x), .095, .12);
        }
    }
    // Corner utility boxes and bollards break up the slab of wet pavement.
    for (const s of [-1, 1]) {
        for (const z of [-3.65, -5.58, -8.41, -10.27]) {
            const x = 3.31 * s;
            cylinder(parent, black, x, .43, z, .103, .86);
            cylinder(parent, iron, x, .116, z, .177, .232);
            cylinder(parent, s > 0 ? blueLight : orangeLight, x, .727, z, .106, .043);
        }
        for (let i = 0; i < 3; i++) box(parent, plate, s * 3.73, .44, -8.84 - i * .86, 1.14, .88, .84);
        box(parent, plate, s * 3.63, 1.27, -9.61, 1.23, .82, .97);
        const crate = group(parent, s * 2.93, 0, -3.55);
        box(crate, plate, 0, .44, 0, 1.18, .88, 1.4);
        box(crate, black, 0, .84, 0, 1.236, .088, 1.48);
        box(crate, plate, 0, .89, 0, 1.171, .069, 1.376);
        for (const end of [-.6, .6]) {
            box(crate, iron, 0, .929, end, 1.213, .051, .093);
            box(crate, black, -.583 * s, .48, end, .089, .77, .087);
            box(crate, orangeLight, -.621 * s, .753, end, .023, .043, .098);
        }
        for (let i = 0; i < 10; ++i) box(crate, black, 0, .923, -.39 + .09 * i, .875, .032, .042);
    }
}

function billboard(world, map, plate) {
    const root = group(world, 5.55, .34, -12.25);
    root.rotation.y = -.27;
    box(root, plate, 0, 4.36, -.82, 3.76, 12.5, 1.27);
    box(root, black, 0, 4.83, -.171, 3.27, 6.55, .33);
    const ad = panel(root, basic(0xffffff, 1.11, map), 0, 4.83, 0, 3.13, 6.28);
    ad.material.onBeforeCompile = shader => {
        shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>',
            '#include <map_fragment>\n diffuseColor.rgb *= .91 + .09 * sin(1450. * vMapUv.y);');
    };
    for (const s of [-1, 1]) {
        box(root, iron, s * 1.68, 4.83, .03, .11, 6.7, .32);
        box(root, basic(0xff2f84, 2.4), s * 1.591, 4.83, .048, .019, 6.35, .086);
        glow(root, 0xff1676, s * 1.4, 4.5, .19, 2.9, 7.8, .22);
    }
    for (const y of [1.45, 8.19]) box(root, iron, 0, y, .1, 3.85, .16, .91);
    for (let i = -1; i <= 1; i++) {
        box(root, black, .93 * i, 1.17, .13, .41, .15, .35);
        box(root, blueLight, .93 * i, 1.17, .316, .34, .057, .04);
    }
    glow(root, 0xfd1073, -.63, 4.89, .55, 9, 11, .115);
    batch(root);
    return root;
}

function railing(parent, plate) {
    box(parent, plate, 0, .144, -12.19, 30, .288, .49);
    for (let i = -9; i <= 9; i++) {
        const x = i * 1.48;
        box(parent, black, x, .62, -12.04, .08, 1.16, .12);
        box(parent, iron, x, .36, -12.04, .18, .38, .2);
        if (i % 3 === 0) {
            box(parent, orangeLight, x, 1.16, -11.91, .13, .055, .14);
            glow(parent, 0xff3b0e, x, 1.16, -11.8, 1.23, .58, .96);
        }
    }
    for (const h of [.43, .65, 1.11]) box(parent, black, 0, h, -12.08, 30, h > 1 ? .09 : .035, .078);
    for (const x of [-4.65, -2.32, 2.32, 4.65]) {
        box(parent, blueLight, x, .18, -11.924, .84, .035, .04);
        glow(parent, 0x60faff, x, .178, -11.8, 2.12, .39, .53);
    }
}

function wires(parent) {
    const rand = random(7298);
    for (let i = 0; i < 8; i++) {
        const x = i > 4 ? 1 : -1;
        const y = i > 4 ? 5.91 : 5.62;
        const z = (i > 4 ? -6.9 : -5.35) + rand() * .42;
        const slack = rand() * .7;
        curve(parent, cable, [
            [-x * 6, y + .32, z + 2.4], [-x * 2.64, y + .12 - slack, z + .31],
            [x * 1.24, y - .48 - slack, z - .42], [x * 5.8, y + 1.12, z - 1.66],
        ], .009 + .015 * rand());
    }
    for (let i = 0; i < 3; i++) {
        curve(parent, cable, [[-4.4, 4.72, -11.01], [-2.52, 5.26 + i * .13, -8.41],
            [-2.14, 5.32 + i * .24, -6.01], [-2.69, 4.18, -1.83]], .024);
    }
}

function towers(world, steel) {
    const root = group(world);
    const rand = random(3025);
    const concrete = basic(0x576682, .73, steel);
    const maps = Array.from({ length: 3 }, () => {
        const windows = paint(256, 768, (ctx, w, h) => {
            ctx.drawImage(steel.image, 0, 0, w, h);
            ctx.fillStyle = '#041324b8';
            ctx.fillRect(0, 0, w, h);
            for (let y = 8; y < h; y += 17) {
                ctx.fillStyle = '#021223';
                ctx.fillRect(0, y - 3, w, 14);
                const p = rand() * .61;
                for (let x = 4; x < w; x += 14) {
                    ctx.fillStyle = rand() > p ? '#0b1824' : rand() > .45 ? '#82ddeb' : '#ffbb74';
                    ctx.globalAlpha = .3 + rand() * .68;
                    ctx.fillRect(x, y, 10, 8);
                    ctx.fillStyle = '#132233';
                    ctx.fillRect(x, y + 3, 10, 1);
                }
            }
        });
        return basic(0xffffff, 1.34, windows);
    });
    for (const s of [-1, 1]) {
        for (let i = 0; i < 10; i++) {
            const z = 19 + 3.2 * i + rand() * 4;
            const x = s * z * (i === 0 ? .32 : .178 + rand() * .59);
            const w = (2.7 + rand() * 3.75);
            const top = i === 0 ? (s > 0 ? 6 : 8.05) : 4 + rand() * 19;
            const floor = top - 25;
            const mat = maps[i % maps.length];
            box(root, mat, x, floor + 12, -z, w, 24, w * .67);
            box(root, concrete, x, top - .61, -z, w * .92, 1.25, w * .61);
            box(root, concrete, x - s * w * .48, floor + 11.8, -z + w * .32, .38, 24, .77);
            const corner = x + s * w * .38;
            box(root, black, corner, top + .17, -z, .35, 1.74, .35);
            rod(root, black, [corner, top, -z], [corner, top + 2.4, -z], .078);
            box(root, redLight, corner, top + 2.45, -z, .092, .164, .082);
            glow(root, 0xff1732, corner, top + 2.48, -z, .96, .96, .86);
            if (i % 3 !== 2) {
                box(root, i % 2 ? redLight : blueLight, corner, top - 4.7, -z + w * .35, .078, 6.72, .083);
            }
            for (let j = 0; j < 3; j++) {
                box(root, concrete, x, top - 1.1 - j * 6.3, -z, w + .1, .43, w * .72);
            }
        }
    }
    batch(root);
}

// A raincoat built from elliptical cross sections, with fluted folds in the
// lower panels, a standing collar and a curved, ribbed umbrella canopy.
function traveler(world) {
    const root = group(world, -.81, 0, -7.27);
    const fabric = lit(0x0d0c17, 17, 0x20283a);
    const boots = lit(0x070913, 38, 0x536389);
    const rows = [
        [.48, .309, .196, .04], [.63, .29, .18, .025], [.98, .217, .128, 0],
        [1.03, .211, .127, 0], [1.18, .225, .153, 0], [1.39, .247, .148, 0],
        [1.46, .217, .132, 0], [1.515, .113, .089, 0],
    ];
    const positions = [], indices = [];
    rows.forEach(([y, w, d, z], i) => {
        for (let j = 0; j < 48; j++) {
            const a = TAU * j / 48;
            const f = 1 + .07 * Math.cos(9 * a) * (i < 3 ? 1 : .2);
            positions.push(w * Math.cos(a) * f, y + (i ? 0 : Math.sin(a * 3) * .028), z + d * Math.sin(a) * f);
            if (i) {
                const b = (i - 1) * 48 + j, c = (i - 1) * 48 + (j + 1) % 48;
                indices.push(b, b + 48, c, c, b + 48, c + 48);
            }
        }
    });
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    mesh(root, geo, fabric);
    for (const s of [-1, 1]) {
        const x = .145 * s;
        rod(root, fabric, [x, .1, .055 * s], [.104 * s, .81, 0], .076, .099);
        ball(root, boots, x, .065, .05 * s - .044, .085, .067, .158).rotation.y = -s * .26;
        cylinder(root, boots, x, .173, .055 * s, .079, .25, .085);
        const elbow = [.286 * s, 1.124, s > 0 ? -.112 : .036];
        const hand = s > 0 ? [.17, 1.272, -.204] : [-.286, .89, -.055];
        rod(root, fabric, [.192 * s, 1.409, 0], elbow, .102, .072);
        ball(root, fabric, .198 * s, 1.392, 0, .092, .091, .123);
        rod(root, fabric, elbow, hand, .077, .062);
        ball(root, boots, ...hand, .064, .092, .063);
    }
    cylinder(root, boots, 0, 1.047, .003, .219, .043, .222).scale.z = .145;
    ball(root, fabric, 0, 1.615, -.01, .13, .167, .146);
    cylinder(root, boots, 0, 1.482, .019, .144, .129, .171).scale.z = .142;
    rod(root, black, [.178, 1.167, -.204], [.092, 2.134, -.043], .013);
    const umbrella = group(root, .089, 2.143, -.044);
    umbrella.rotation.z = -.125;
    umbrella.rotation.x = .088;
    const canopy = lit(0xce0821, 38, 0xff7670);
    canopy.emissive.set(0x720118);
    canopy.side = T.DoubleSide;
    const seam = basic(0x680418);
    const border = basic(0xff283c, 1.82);
    const pos = [], index = [];
    const surface = (s, t) => {
        const a = s * TAU;
        const fold = Math.pow(Math.abs(Math.sin(10 * a / 2)), 1.8);
        const r = (.795 - .033 * fold) * t;
        return [Math.cos(a) * r, -.309 * t * t + fold * .037 * t, Math.sin(a) * r];
    };
    for (let i = 0; i <= 12; i++) {
        for (let j = 0; j <= 100; j++) {
            pos.push(...surface(j / 100, i / 12));
            if (i && j) {
                const k = i * 101 + j;
                index.push(k - 102, k - 101, k - 1, k - 1, k - 101, k);
            }
        }
    }
    const cover = new T.BufferGeometry();
    cover.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    cover.setIndex(index);
    cover.computeVertexNormals();
    mesh(umbrella, cover, canopy);
    for (let j = 0; j < 10; j++) {
        curve(umbrella, seam, Array.from({ length: 8 }, (_, i) => surface(j / 10, i / 7)), .004, 10);
    }
    curve(umbrella, border, Array.from({ length: 101 }, (_, i) => surface(i / 100, 1)), .005, 100);
    cylinder(umbrella, boots, 0, .018, 0, .017, .07);
    batch(root);
    return root;
}

function airTraffic(world) {
    const rand = random(5);
    const ships = [];
    const windowMat = basic(0x306981, .78);
    const trim = basic(0x435466, .57);
    const lanes = [
        // Distance, height, horizontal phase and fraction crossed per second.
        [18, 4.95, .5, .022], [29, 9.3, .67, .039], [42, 6.9, .24, .03],
        [38, 3.4, .48, .056], [48, 16.4, .62, .045], [52, 4.5, .56, .032],
        [56, 1.8, .34, .034], [48, 21.5, .12, .032], [27, 7.2, .9, .027],
    ];
    for (let i = 0; i < lanes.length; ++i) {
        const s = i % 2 ? -1 : 1;
        const [depth, altitude, start, speed] = lanes[i];
        const root = group(world, 0, 0, -depth);
        root.rotation.y = s < 0 ? Math.PI - .33 : -.43;
        root.scale.setScalar(i === 0 ? .98 : .42 + rand() * .37);
        const wings = new T.Shape();
        wings.moveTo(-1.7, .04);
        wings.lineTo(-1.51, .42);
        wings.lineTo(.21, .36);
        wings.lineTo(1.67, .145);
        wings.lineTo(1.35, -.13);
        wings.lineTo(-1.13, -.16);
        wings.closePath();
        mesh(root, new T.ExtrudeGeometry(wings, {
            depth: .94, bevelThickness: .11, bevelSize: .078, bevelSegments: 1,
        }), iron, 0, 0, -.47);
        ball(root, black, -.11, .338, 0, 1.078, .419, .507);
        ball(root, windowMat, .197, .522, 0, .69, .225, .496);
        box(root, black, -.18, .52, 0, .083, .402, 1.019);
        for (const side of [-1, 1]) {
            const z = side * .657;
            box(root, black, -.83, .04, z, 1.72, .44, .39);
            box(root, redLight, -1.72, .066, z, .044, .153, .331);
            box(root, redLight, -1.37, .11, z * 1.31, .63, .046, .022);
            box(root, blueLight, .83, .055, z * .94, 1.04, .043, .024);
            box(root, blueLight, 1.619, .109, z * .65, .09, .073, .252);
            box(root, black, -1.328, .41, z, .53, .52, .055).rotation.z = .49;
            if (i === 0) {
                for (let j = 0; j < 6; j++) {
                    box(root, trim, -.88 + .089 * j, .033, z * 1.31, .046, .14, .036).rotation.z = -.29;
                }
                box(root, iron, .2, -.113, z, 1.21, .097, .26);
                box(root, black, 1.02, -.149, z, .61, .17, .31);
                box(root, blueLight, 1.02, -.231, z, .452, .05, .24);
                box(root, orangeLight, 1.48, .111, z, .09, .042, .076);
                box(root, trim, -1.113, .41, z, .28, .05, .105).rotation.z = .49;
                rod(root, trim, [-1.22, .404, z], [-1.69, .901, z], .021);
                glow(root, 0x167bff, 1.02, -.282, z, 1.26, 1.13, .46);
                glow(root, 0xee2713, -2, .093, z, 3.94, .185, .53);
            }
            glow(root, 0xff1f14, -1.79, .12, z * 1.21, 1.42, .63, 1.27);
            glow(root, ice, 1.68, .122, z * .8, 2.17, .44, .94);
        }
        box(root, blueLight, -.433, .794, 0, .202, .076, .26);
        batch(root);
        ships.push({ root, speed: s * speed, start, altitude, depth });
    }
    return time => {
        for (const { root, speed, start, altitude, depth } of ships) {
            const t = (start + speed * time) % 1;
            root.position.x = ((t + 1) % 1 - .5) * depth * 1.84;
            root.position.y = altitude + Math.sin(time * 1.58 + depth) * .074;
        }
    };
}
