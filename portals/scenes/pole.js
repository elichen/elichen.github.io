import * as T from '../vendor/three/three.module.min.js';
import {
    basic, lit, group, mesh, box, ball, panel, cylinder, rod, curve, batch, backdrop,
    glow, paint, random, TAU, loadTextures,
} from '../geometry.js';
import { precipitation, steam, noiseMap } from '../weather.js';
import { sleigh } from './sleigh.js';

const snow = lit(0xe2edff, 12, 0x0f0e0c);
const bark = lit(0x5b2b25);
const trim = lit(0xb85c32);
const cream = lit(0xffe3b1);
const red = lit(0xc8142c, 24, 0x382017);
const green = lit(0x063e3b);
const brass = lit(0xf1a32b, 30, 0xffdb82);
const metal = lit(0x1b1b2a, 41, 0x696874);
const lamp = basic(0xffb654, 4);
const warm = basic(0xffa330, 2.64);

export default async function pole() {
    const maps = await loadTextures('winter', 'chalet', 'bough');
    const world = new T.Scene();
    const rand = random(537);
    world.fog = new T.Fog(0x6395d4, 10.8, 45);
    const sky = backdrop(world, maps.winter, .92, .309, 1.11);
    const hemi = new T.HemisphereLight(0x9cc6ff, 0x7867b0, 1.37);
    const moon = new T.DirectionalLight(0x9cbeff, 1.22);
    moon.position.set(-5, 8, -9);
    world.add(hemi, moon);
    const key = new T.PointLight(0xffb567, 16, 9);
    key.position.set(1, 2.52, -8.34);
    const fill = new T.PointLight(0xffc674, 8.5, 8);
    fill.position.set(-3.8, 2.36, -4.98);
    world.add(key, fill);

    const scenery = group(world);
    const garden = group(world);
    const lights = [];
    const chimneys = [];
    const { paint: snowLight, fog: snowFog } = snowField(world);
    const branches = [], forest = [];
    const cores = group(scenery);
    const snowing = precipitation(world, true);
    const flight = sleigh(world);

    for (const [x, z, yaw, scale] of [
        [-7.3, -14.2, .36, 1.06], [8.33, -15.6, -.44, .93],
        [-4.3, -24.6, .17, .79], [5.31, -23.5, -.23, .74],
        [-15.7, -19.9, .54, 1.02], [16.3, -21.2, -.34, 1.22],
    ]) {
        const home = group(scenery, x, groundY(x, z) - .08, z);
        home.scale.setScalar(scale);
        home.rotation.y = yaw;
        chalet(home, maps.chalet, lights, chimneys, rand);
        snowLight(x, z, 6.8, 5, '#0b174d');
        snowLight(x + 1.8 * yaw, z + 2, 5.1, 3.4, '#ffb873');
    }
    for (const [x, z, size] of [
        [-11, -9.5, 7.23], [-10, -10, 5.7], [-4.25, -17, 5.64],
        [-3.23, -16, 3.97], [4.53, -17, 6.81], [10.7, -10, 6.18],
        [11.87, -11, 8.13], [9.21, -12, 3.87],
        [-6.8, -5.34, 5.65], [7.38, -6.19, 5.65],
    ]) {
        fir(cores, branches, x, groundY(x, z), z, size, false, rand);
        snowLight(x, z, size * .44, size * .41, '#0f255a');
    }
    for (let i = 0; i < 27; i++) {
        const x = i % 2 ? 10 + rand() * 17 : -10 - rand() * 17;
        const z = -15 - rand() * 15;
        fir(cores, forest, x, groundY(x, z), z, 3.6 + rand() * 8, false, rand);
    }

    const treeX = .74, treeZ = -11.88;
    fir(cores, branches, treeX, 0, treeZ, 6.72, true, rand);
    renderFirs(world, branches, maps.bough, 3);
    renderFirs(world, forest, maps.bough, 1);
    const tree = group(scenery, treeX, 0, treeZ);
    const star = decorate(tree, lights, rand);
    snowLight(treeX, treeZ, 5.5, 5.1, '#fbbe71');
    snowLight(treeX, treeZ, 3.28, 3.06, '#091240');
    for (let i = 0; i < 19; i++) {
        const a = i * TAU / 19, r = 2.02 + rand() * .51;
        const x = r * Math.cos(a), z = r * Math.sin(a);
        const size = .32 + rand() * .34;
        const parcel = gift(tree, x, z, size, i, rand);
        parcel.position.y = groundY(x + treeX, z + treeZ) - .038;
        snowLight(x + treeX, z + treeZ + .136, size * 1.56, size * 1.37, '#152247');
    }

    for (const s of [-1, 1]) {
        for (const [x, z, scale] of [[5.18, -7.65, 1], [3.07, -15.95, .8]]) {
            const post = group(scenery, s * x, groundY(s * x, z), z);
            post.scale.setScalar(scale);
            lamppost(post);
            snowLight(s * x, z, 3.41 * scale, 3.41 * scale, '#ffb865');
        }
        fence(scenery, s, lights);
        for (let n = 0; n < 35; n++) {
            const x = s * (4.2 + rand() * 10), z = -3.3 - rand() * 9;
            const r = .49 + rand() * .82;
            ball(scenery, snow, x, groundY(x, z) - .14, z, r * 1.2, r * .33, r);
        }
    }
    const frosty = group(garden, -2.73, 0, -6.5);
    snowman(frosty);
    const post = group(garden, 3.36, 0, -6.42);
    signpost(post);
    snowLight(-3.01, -7.04, 1.44, 1.16, '#142557');
    snowLight(3.24, -6.64, 1.04, .89, '#223163');
    snowLight(-4.6, -4.6, 4, 4.8, '#ffc288');
    batch(scenery);
    batch(frosty);
    batch(post);
    const sparkle = stringLights(world, lights);
    return {
        world, bloom: .43, elevation: 2.2, horizon: .72, scale: 1.85,
        update({ time, weather, shape: { narrow, height }, pixels, camera }) {
            const zOff = Math.max(0, camera.position.z);
            world.fog.near = 10.8 + zOff;
            world.fog.far = 45 + zOff;
            snowFog.value = zOff;
            sky.size.value = 1.11 + narrow * .265;
            sky.middle.value = .309 + narrow * .118;
            frosty.position.x = -3.01 + 1.47 * narrow;
            frosty.position.z = -7.04 - .87 * narrow;
            post.position.x = 3.24 - 1.34 * narrow;
            post.position.z = -6.64 - 1.54 * narrow;
            post.scale.setScalar(.924 - narrow * .185);
            const scale = pixels / height;
            sparkle(time, scale);
            snowing(time, weather, scale);
            flight(time);
            star.material.opacity = .58 + .09 * Math.sin(time * 1.95);
            for (const puff of chimneys) puff(time);
        },
    };
}

function groundY(x, z) {
    const edge = Math.min(1, Math.max(0, (-z - 12) * .11));
    return edge * (.54 * Math.sin(x * .46) + .7 * Math.cos(z * .45)) -
        Math.max(0, -z - 16) * .093 + Math.sin(z * 1.33 + x * .89) * .044 +
        Math.min(1, Math.max(0, Math.abs(x) - 2.9)) * (.135 + .046 * Math.cos(z * 2));
}

// Bake warm pools and soft contact shadows onto the rolling snow field.
function snowField(world) {
    const geo = new T.PlaneGeometry(80, 56, 128, 92);
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, 0, -23);
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; ++i) p.setY(i, groundY(p.getX(i), p.getZ(i)));
    geo.computeVertexNormals();
    const map = paint(1536, 1075, (ctx, w, h) => {
        ctx.fillStyle = '#80a5f4';
        ctx.fillRect(0, 0, w, h);
    });
    const ctx = map.image.getContext('2d');
    ctx.scale(map.image.width / 80, map.image.height / 56);
    ctx.translate(40, 51);
    // A little trail of footprints leading from the front gate to the left
    // cottage. The cold inner shadows and sunken heels follow the same curve.
    for (let i = 0; i < 28; ++i) {
        const t = i / 28, s = i % 2 ? 1 : -1;
        ctx.save();
        ctx.translate(.45 + s * .122 - 4.1 * t * t, -2.67 - 10.4 * t);
        ctx.rotate(-.67 * t + .1 * s);
        for (const [offset, tint] of [[-.026, '#d3f7ffa8'], [0, '#3e669494']]) {
            ctx.fillStyle = tint;
            ctx.beginPath();
            ctx.ellipse(0, -.061 + offset, .061, .094, 0, 0, TAU);
            ctx.fill();
            ctx.fillRect(-.048, .042 + offset, .096, .062);
        }
        ctx.restore();
    }
    const fog = { value: 0 };
    mesh(world, geo, new T.ShaderMaterial({
        uniforms: { light: { value: map }, grains: { value: noiseMap() }, fog },
        vertexShader: `
            varying vec3 p, n;
            varying vec2 v;
            void main() {
                p = position;
                n = normal;
                v = uv;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
            }`,
        fragmentShader: `
            varying vec3 p, n;
            varying vec2 v;
            uniform sampler2D light, grains;
            uniform float fog;
            void main() {
                vec3 base = texture2D(light, v).rgb;
                float d = max(0., length(cameraPosition - p) - fog);
                vec3 grit = texture2D(grains, p.xz * .28).rgb;
                float drift = texture2D(grains, p.xz / 90.).r;
                vec3 moon = normalize(vec3(-.32, .98, -.89));
                float diffuse = max(dot(n, moon), 0.);
                float flake = smoothstep(.87, 1., grit.x * grit.y);
                vec3 c = base * (.32 + .49 * diffuse + .15 * drift + .09 * grit.z);
                c += vec3(.66, .78, 1.) * (flake + .07 * pow(diffuse, 5.));
                gl_FragColor = vec4(mix(c, vec3(.14, .26, .57), smoothstep(14., 43., d)), 1.);
            }`,
    }));
    return {
        fog,
        paint(x, z, rx, rz, color) {
            ctx.save();
            ctx.translate(x, z);
            ctx.scale(rx, rz);
            const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
            g.addColorStop(0, color);
            g.addColorStop(.5, color + '79');
            g.addColorStop(1, color + '00');
            ctx.fillStyle = g;
            ctx.fillRect(-1, -1, 2, 2);
            ctx.restore();
        },
    };
}

// Curved evergreen boughs grow out from the trunk in overlapping whorls.
// Every branch in the village shares the same geometry and texture.
const darkFir = basic(0x09231e);
const blueFir = basic(0x0e2739);
function fir(cores, branches, x, y, z, size, decorated, rand) {
    const core = decorated ? darkFir : blueFir;
    cylinder(cores, bark, x, y + size * .47, z, .028 * size, .94 * size, .008 * size);
    cylinder(cores, core, x, y + size * .498, z, size * (decorated ? .286 : .157), size * .975, 0, 10);
    const tiers = decorated ? 24 : 15;
    for (let j = 0; j < tiers; j++) {
        const t = 1 - (1 - j / (tiers - 1)) ** 1.28;
        const level = (.07 + t * .925) * size;
        const radius = (.036 + (1 - t) * (decorated ? .391 : .238)) * size;
        const count = Math.ceil((1 - t) * (decorated ? 19 : 7) + (decorated ? 9 : 4));
        const phase = rand() * TAU;
        for (let i = 0; i < count; ++i) {
            const angle = (i + rand() * .42) * TAU / count + phase;
            const length = radius * (.84 + .21 * rand());
            const h = y + level + (.06 + rand() * .11) * length;
            const color = new T.Color(decorated ? 0xabbeba : 0x95b8e8).multiplyScalar(.55 + .66 * rand());
            branches.push({ x, y: h, z, angle, length, width: length * (decorated ? .76 : 1.09),
                roll: rand() * .93 - .465, slope: (.27 + rand() * .42) * (1 - t * .29), color });
        }
    }
}

function renderFirs(world, branches, map, segments) {
    const geometry = new T.PlaneGeometry(1, 1, 2, segments);
    const pos = geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i), t = pos.getY(i) + .5;
        pos.setXYZ(i, x, .19 - .38 * t + .188 * t * t - x * x * .62, t);
    }
    const material = new T.MeshBasicMaterial({ map, alphaTest: .37, side: T.DoubleSide });
    const trees = new T.InstancedMesh(geometry, material, branches.length);
    const obj = new T.Object3D();
    branches.forEach((part, i) => {
        obj.position.set(part.x, part.y, part.z);
        obj.rotation.set(part.slope, part.angle, part.roll, 'YXZ');
        obj.scale.set(part.width, part.length, part.length);
        obj.updateMatrix();
        trees.setMatrixAt(i, obj.matrix);
        trees.setColorAt(i, part.color);
    });
    world.add(trees);
}

function addLight(list, parent, x, y, z, color, size) {
    const p = parent.localToWorld(new T.Vector3(x, y, z));
    list.push([p, color, size]);
}

function stringLights(world, lights) {
    const pos = [], colors = [], radius = [];
    for (const [p, color, s] of lights) {
        pos.push(...p.toArray());
        colors.push(...new T.Color(color).toArray());
        radius.push(s);
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geo.setAttribute('tint', new T.Float32BufferAttribute(colors, 3));
    geo.setAttribute('size', new T.Float32BufferAttribute(radius, 1));
    const material = new T.ShaderMaterial({
        uniforms: { clock: { value: 0 }, scale: { value: 0 } },
        transparent: true, depthWrite: false, blending: T.AdditiveBlending,
        vertexShader: `
            attribute vec3 tint;
            attribute float size;
            varying vec3 hue;
            uniform float clock, scale;
            void main() {
                vec4 p = modelViewMatrix * vec4(position, 1.);
                gl_Position = projectionMatrix * p;
                float phase = dot(position, vec3(4.1, 3.3, 7.5));
                float shine = .78 + .26 * sin(clock * 1.55 + phase) + .54 * pow(abs(sin(clock + phase * .31)), 12.);
                hue = tint * shine;
                gl_PointSize = clamp(size * scale / -p.z, 5., 110.);
            }`,
        fragmentShader: `
            varying vec3 hue;
            void main() {
                float r = 2. * length(gl_PointCoord - .5);
                float core = 1. - smoothstep(.066, .213, r);
                float halo = pow(max(1. - r, 0.), 4.);
                gl_FragColor = vec4(hue * (halo + 5. * core), 1.);
            }`,
    });
    const points = new T.Points(geo, material);
    points.renderOrder = 3;
    world.add(points);
    return (time, scale) => {
        material.uniforms.clock.value = time;
        material.uniforms.scale.value = scale;
    };
}

function decorate(tree, lights, rand) {
    const gold = lit(0xffa034, 31, 0xffdb8f);
    gold.emissive.setHex(0x502000);
    const berry = lit(0xa90927, 38, 0xfaa090);
    berry.emissive.setHex(0x300012);
    const glass = lit(0x0acbd8, 26, 0x9fffff);
    const cord = basic(0x8b682c);
    cylinder(tree, bark, 0, 3.24, 0, .25, 6.48, .04);
    const palette = [0xffb01a, 0xff5130, 0xffd579, 0xffbd43, 0x44ccff, 0xffe39e];
    for (let i = 0; i < 132; ++i) {
        const t = (rand() * .95) ** 1.36;
        const h = .61 + t * 5.79;
        const a = i * 2.39996;
        const r = .18 + 2.055 * (1 - t);
        const x = Math.sin(a) * r, z = Math.cos(a) * r;
        const size = (.084 + rand() * .078) * (1 - t * .39);
        const mat = i % 7 === 2 ? glass : i % 2 ? gold : berry;
        ball(tree, mat, x, h, z, size);
        cylinder(tree, gold, x, h + size, z, size * .29, .053);
        ball(tree, warm, x - .33 * size, h + .47 * size, z + .823 * size, size * .13);
    }
    for (let j = 0; j < 7; j++) {
        const points = [];
        const steps = 66 - j * 6;
        for (let i = 0; i <= steps; i++) {
            const a = (i / steps + j * .11) * TAU;
            const h = .97 + j * .836 - .194 * Math.cos(a * 4 + j * 1.7) - .166 * Math.sin(a + j);
            const r = (6.78 - h) * .367 + .084;
            const x = Math.sin(a) * r, z = Math.cos(a) * r;
            points.push([x, h, z]);
            addLight(lights, tree, x, h, z, i % 6 ? 0xffac2c : 0xff6432, .36);
        }
        curve(tree, cord, points, .011, steps, 4);
    }
    for (let i = 0; i < 410; i++) {
        const a = rand() * TAU;
        const h = .55 + 5.99 * rand() ** 1.33;
        const r = (6.74 - h) * (.27 + .12 * rand()) + .051;
        addLight(lights, tree, Math.sin(a) * r, h, Math.cos(a) * r, palette[i % palette.length], .217 + rand() * .21);
    }
    const shape = new T.Shape();
    for (let i = 0; i < 10; ++i) {
        const a = i * TAU / 10;
        const r = i % 2 ? .203 : .508;
        const x = Math.sin(a) * r, y = Math.cos(a) * r;
        if (i === 0) shape.moveTo(x, y);
        else shape.lineTo(x, y);
    }
    shape.closePath();
    cylinder(tree, brass, 0, 6.66, 0, .033, .8);
    mesh(tree, new T.ExtrudeGeometry(shape, { depth: .087, bevelSize: .029, bevelThickness: .029, bevelSegments: 2 }),
        warm, 0, 6.94, -.034);
    mesh(tree, new T.ShapeGeometry(shape), lamp, 0, 6.94, .099).scale.setScalar(.84);
    glow(tree, 0xffaa21, 0, 6.94, .1, 4.5, 4.5, .46);
    return glow(tree, 0xffcf54, 0, 6.94, .24, 2.41);
}

function gift(tree, x, z, size, i, rand) {
    const root = group(tree, x, 0, z);
    root.rotation.y = rand() * TAU;
    const wrap = [red, cream, green, trim][i % 4];
    const bow = [brass, red, brass, cream][i % 4];
    const h = size * (.7 + rand() * .72);
    box(root, wrap, 0, h * .5, 0, size, h, size);
    box(root, wrap, 0, h, 0, size + .025, h * .184, size + .025);
    box(root, bow, 0, h * .533, 0, size * .17, h * 1.13, size + .033);
    box(root, bow, 0, h * .533, 0, size + .033, h * 1.13, size * .17);
    for (const s of [-1, 1]) {
        ball(root, bow, s * .111 * size, h * 1.17, 0, size * .169, size * .077, size * .086).rotation.z = s * .46;
    }
    return root;
}

const cranberry = basic(0x6b1d2a);
const cinnamon = basic(0x392124);
function chalet(home, texture, lights, chimneys, rand) {
    const ginger = rand() > .5 ? cranberry : cinnamon;
    box(home, ginger, 0, 1.51, -2.13, 6, 3.1, 4.2);
    panel(home, basic(0xfff5dc, .83, texture), 0, 1.53, 0, 6, 3.06);
    const triangle = new T.Shape();
    triangle.moveTo(-3, 0);
    triangle.lineTo(0, 2.76);
    triangle.lineTo(3, 0);
    triangle.closePath();
    mesh(home, new T.ExtrudeGeometry(triangle, { depth: 4.15, bevelEnabled: false }), ginger, 0, 3.04, -4.19);
    for (let j = 0; j < 12; ++j) {
        box(home, bark, 0, j * .213 + 3.14, -.011, 5.82 - j * .459, .048, .052);
    }
    for (const s of [-1, 1]) {
        box(home, cream, s * 2.955, 1.54, -.025, .162, 3.08, .22);
        box(home, cream, s * 2.955, 1.54, -4.09, .162, 3.08, .22);
        box(home, trim, s * 2.037, 1.045, .077, 1.288, .105, .154);
        ball(home, snow, s * 2, 1.127, .134, .647, .09, .158);
        glow(home, 0xff8917, s * 1.984, 1.643, .37, 3.25, 2.58, .47);
        glow(home, 0xff9e24, s * .924, 1.742, .12, 1.48, 1.48, .59);
        const roof = group(home, 1.724 * s, 4.36, -2.07);
        roof.rotation.z = -s * .735;
        box(roof, bark, 0, 0, 0, 4.91, .271, 5.67);
        box(roof, snow, 0, .228, 0, 4.93, .308, 5.65);
        box(roof, trim, 0, -.031, 2.816, 4.95, .224, .16);
        for (let j = 0; j <= 21; j++) {
            const u = -2.389 + .228 * j;
            ball(roof, snow, u, .269, 2.771, .21, .116 + rand() * .099, .184);
            addLight(lights, roof, u, -.14, 2.976, j % 6 ? 0xffba47 : 0xff6c32, .54);
        }
        for (let j = 0; j <= 21; ++j) {
            const z = .2 - j * .246;
            addLight(lights, home, s * 3.52, 2.71, z, 0xffad37, .48);
        }
        for (let i = 0; i < 2; ++i) {
            const z = -1.29 - i * 1.82;
            box(home, trim, s * 3.017, 1.63, z, .158, 1.48, 1.31);
            box(home, warm, s * 3.119, 1.63, z, .022, 1.22, 1.05);
            box(home, bark, s * 3.154, 1.63, z, .065, 1.39, .08);
            box(home, bark, s * 3.154, 1.63, z, .065, .08, 1.15);
        }
    }
    // Gable window and the brick chimney.
    cylinder(home, trim, 0, 4.016, .05, .66, .175, .66, 28).rotation.x = Math.PI / 2;
    cylinder(home, warm, 0, 4.016, .155, .504, .055, .504, 28).rotation.x = Math.PI / 2;
    box(home, bark, 0, 4.016, .211, .067, 1.04, .108);
    box(home, bark, 0, 4.016, .211, 1.04, .087, .108);
    glow(home, 0xff8421, 0, 4.016, .336, 2.64, 2.64, .57);
    const x = rand() > .5 ? 1.71 : -1.71;
    box(home, bark, x, 5.12, -2.67, .62, 2.48, .62);
    box(home, trim, x, 6.24, -2.67, .806, .218, .79);
    box(home, snow, x, 6.416, -2.67, .826, .18, .83);
    chimneys.push(steam(home, x, 6.378, -2.67, 1.57, 0xbbd7ff, .28));
    for (const s of [-1, 1]) {
        ball(home, snow, s * 2.42, .08, .045, 1.4, .27, .581);
        for (let i = 0; i <= 16; ++i) {
            const r = (i + .5) / 17;
            addLight(lights, home, s * r * 3, 3.033 - .24 * Math.sin(r * Math.PI * 1.39), .14, i % 4 ? 0xffbf5e : 0xff3245, .42);
        }
    }
}

function lamppost(post) {
    cylinder(post, metal, 0, 1.531, 0, .101, 3.05, .054);
    cylinder(post, metal, 0, .34, 0, .19, .68, .133);
    for (const y of [.119, .58, .721, 2.69, 2.874]) cylinder(post, brass, 0, y, 0, y < 1 ? .173 : .141, .07);
    cylinder(post, metal, 0, 2.97, 0, .121, .267, .32, 6);
    cylinder(post, lamp, 0, 3.374, 0, .29, .563, .364, 6);
    for (let j = 0; j < 6; ++j) {
        const a = TAU * j / 6, x = Math.cos(a), z = Math.sin(a);
        rod(post, metal, [x * .295, 3.07, z * .295], [x * .37, 3.676, z * .37], .024);
    }
    cylinder(post, metal, 0, 3.763, 0, .463, .28, .089, 6);
    cylinder(post, snow, 0, 3.857, 0, .434, .271, .082, 6);
    ball(post, brass, 0, 4.002, 0, .084);
    glow(post, 0xff8721, 0, 3.375, .406, 3.93, 3.93, .33);
    glow(post, 0xffb746, 0, 3.375, .412, 1.78, 1.78, .64);
    ball(post, snow, 0, .012, 0, .673, .21, .476);
}

function fence(root, sign, lights) {
    const path = group(root, sign * 3.14, -.08, -3.43);
    path.rotation.y = -sign * .125;
    for (let i = 0; i < 4; i++) {
        const z = -i * 1.94;
        box(path, bark, 0, .61, z, .231, 1.223, .24);
        box(path, trim, 0, 1.162, z, .341, .12, .332);
        ball(path, snow, 0, 1.24, z, .236, .11, .227);
        if (i === 3) break;
        for (const y of [.51, .884]) {
            box(path, trim, 0, y, z - .971, .136, .165, 1.914);
            ball(path, snow, 0, y + .1, z - .971, .137, .091, 1.14);
        }
        for (let j = 0; j < 11; j++) {
            const t = j / 11;
            const y = 1.1 - .312 * Math.sin(t * Math.PI);
            ball(path, green, -.142 * sign, y, z - t * 1.94, .125, .132, .174);
            addLight(lights, path, -.29 * sign, y, z - t * 1.94, j % 3 === 0 ? 0xff3823 : 0xffbb38, .266);
        }
    }
}

function snowman(root) {
    root.rotation.y = .43;
    ball(root, snow, 0, .409, 0, .533, .524, .51);
    ball(root, snow, 0, .978, 0, .422, .435, .422);
    const head = group(root, 0, 1.518, 0);
    head.rotation.z = -.076;
    ball(head, snow, 0, 0, 0, .34, .338, .349);
    for (const s of [-1, 1]) {
        ball(head, metal, .123 * s, .061, .317, .036, .046, .038);
        ball(head, cream, .123 * s + .013, .077, .349, .009);
        ball(head, lit(0xf69d8f), .217 * s, -.054, .263, .066, .042, .024).rotation.y = s * .795;
        const base = [.316 * s, 1.01, .012];
        const mid = [.675 * s, 1.176, .08];
        const tip = [.962 * s, 1.413 + s * .14, .165];
        rod(root, bark, base, mid, .043, .033);
        rod(root, bark, mid, tip, .036, .014);
        rod(root, bark, mid, [.741 * s, 1.461, .043], .029, .009);
        rod(root, bark, [.818 * s, 1.295 + .074 * s, .128], [1.001 * s, 1.25 + s * .12, .129], .023, .006);
    }
    for (let i = -3; i <= 3; i++) {
        ball(head, metal, i * .05, -.133 + i * i * .0064, .3195 - .0026 * i * i, .0156);
    }
    cylinder(head, lit(0xff7213), 0, -.012, .451, .067, .284, .004).rotation.x = 1.503;
    const hat = group(head, 0, .25, 0);
    hat.rotation.z = -.147;
    cylinder(hat, metal, 0, 0, 0, .402, .067, .409, 28);
    cylinder(hat, metal, 0, .207, 0, .231, .382, .282, 28);
    cylinder(hat, red, 0, .1, 0, .251, .111, .262, 28);
    ball(hat, snow, 0, .401, 0, .29, .046, .285);
    for (let i = 0; i < 3; i++) ball(hat, red, -.192 + i * .04, .142 + (i % 2) * .038, .211, .036);
    for (const s of [-1, 1]) ball(hat, green, -.2 + s * .062, .18, .188, .049, .093, .031).rotation.z = -s;
    for (let i = 0; i < 3; ++i) ball(root, metal, 0, 1.11 - .17 * i, i === 1 ? .412 : .397, .043);
    const scarf = mesh(root, new T.TorusGeometry(.271, .092, 12, 28), red, 0, 1.258, 0);
    scarf.rotation.x = Math.PI * .514;
    curve(root, red, [[-.153, 1.285, .267], [-.18, 1.129, .331], [-.17, .93, .41], [-.19, .721, .414]], .082);
    curve(root, red, [[-.14, 1.25, .279], [-.273, 1.083, .277], [-.285, .886, .288]], .067);
    for (const y of [.746, .819]) cylinder(root, cream, -.185, y, .414, .084, .029);
    ball(root, snow, 0, 0, 0, .86, .133, .657);
}

function signpost(root) {
    root.rotation.y = -.34;
    const stripe = paint(128, 128, ctx => {
        ctx.fillStyle = '#faf3de';
        ctx.fillRect(0, 0, 128, 128);
        ctx.strokeStyle = '#d51525';
        ctx.lineWidth = 44;
        for (let k = 0; k <= 2; k++) {
            ctx.beginPath();
            ctx.moveTo(0, k * 128);
            ctx.lineTo(128, k * 128 - 128);
            ctx.stroke();
        }
    });
    stripe.wrapT = T.RepeatWrapping;
    stripe.repeat.y = 6;
    const mat = lit(0xffffff);
    mat.map = stripe;
    cylinder(root, mat, 0, 1.477, 0, .106, 2.95, .106, 20);
    cylinder(root, brass, 0, 2.9, 0, .157, .16);
    ball(root, red, 0, 3.098, 0, .216);
    ball(root, snow, -.021, 3.214, .016, .203, .126, .203);
    ball(root, snow, 0, .084, 0, .64, .159, .53);
    for (const [h, s, label] of [[2.51, -1, 'WORKSHOP'], [1.898, 1, 'POST OFFICE']]) {
        const arrow = group(root, 0, h, .164);
        arrow.rotation.z = s * .082;
        const shape = new T.Shape();
        shape.moveTo(-.796 * s, .24);
        shape.lineTo(.694 * s, .24);
        shape.lineTo(.962 * s, 0);
        shape.lineTo(.694 * s, -.24);
        shape.lineTo(-.796 * s, -.24);
        shape.closePath();
        mesh(arrow, new T.ExtrudeGeometry(shape, { depth: .107, bevelThickness: .019, bevelSize: .02, bevelSegments: 2 }), s > 0 ? green : red);
        const lettering = paint(512, 128, ctx => {
            ctx.font = '800 62px Manrope, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillStyle = '#fff0c4';
            ctx.fillText(label, 256, 66);
            ctx.strokeStyle = '#ffd881';
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.moveTo(8, 7); ctx.lineTo(504, 7);
            ctx.moveTo(8, 121); ctx.lineTo(504, 121);
            ctx.stroke();
        });
        const letters = basic(0xffffff, 1.12, lettering);
        letters.alphaTest = .42;
        panel(arrow, letters, -.045 * s, .003, .133, 1.428, .387);
        ball(arrow, snow, -.051 * s, .25, .047, .757, .076, .119);
    }
}
