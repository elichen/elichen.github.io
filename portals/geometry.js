import * as T from './vendor/three/three.module.min.js';

export const TAU = Math.PI * 2;
export const v3 = (x, y, z) => new T.Vector3(x, y, z);
export function random(seed) {
    return () => ((seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296);
}

export async function loadTextures(...names) {
    const loader = new T.TextureLoader();
    const maps = {};
    await Promise.all(names.map(async name => {
        const map = await loader.loadAsync(new URL('./assets/' + name + '.webp', import.meta.url).href);
        map.colorSpace = T.SRGBColorSpace;
        map.anisotropy = 4;
        maps[name] = map;
    }));
    return maps;
}

export function paint(width, height, draw) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    draw(canvas.getContext('2d'), width, height);
    const map = new T.CanvasTexture(canvas);
    map.colorSpace = T.SRGBColorSpace;
    map.anisotropy = 4;
    return map;
}

export function basic(color, intensity = 1, map = null) {
    return new T.MeshBasicMaterial({ color: new T.Color(color).multiplyScalar(intensity), map });
}

export function lit(color, shine = 16, specular = 0x24242d) {
    return new T.MeshPhongMaterial({ color, shininess: shine, specular });
}

export function group(parent, x = 0, y = 0, z = 0) {
    const obj = new T.Group();
    obj.position.set(x, y, z);
    parent.add(obj);
    return obj;
}

const cube = new T.BoxGeometry();
const quad = new T.PlaneGeometry();
const sphere = new T.SphereGeometry(1, 16, 10);
const bead = new T.SphereGeometry(1, 9, 6);
const tubes = new Map();
const yAxis = v3(0, 1, 0);

export function mesh(parent, geometry, material, x = 0, y = 0, z = 0) {
    const obj = new T.Mesh(geometry, material);
    obj.position.set(x, y, z);
    parent.add(obj);
    return obj;
}
export function box(parent, mat, x, y, z, w, h, d) {
    const obj = mesh(parent, cube, mat, x, y, z);
    obj.scale.set(w, h, d);
    return obj;
}
export function panel(parent, mat, x, y, z, w, h, angle = 0) {
    const obj = mesh(parent, quad, mat, x, y, z);
    obj.scale.set(w, h, 1);
    obj.rotation.y = angle;
    return obj;
}
export function ball(parent, mat, x, y, z, radius, ry = radius, rz = radius) {
    const obj = mesh(parent, Math.max(radius, ry, rz) < .25 ? bead : sphere, mat, x, y, z);
    obj.scale.set(radius, ry, rz);
    return obj;
}
export function cylinder(parent, mat, x, y, z, radius, h, top = radius, segments = 12) {
    const taper = top / radius;
    const key = segments + ':' + taper;
    if (!tubes.has(key)) tubes.set(key, new T.CylinderGeometry(taper, 1, 1, segments));
    const obj = mesh(parent, tubes.get(key), mat, x, y, z);
    obj.scale.set(radius, h, radius);
    return obj;
}
export function rod(parent, mat, from, to, radius, top = radius, segments = 8) {
    const a = v3(...from), b = v3(...to);
    const mid = a.clone().lerp(b, .5);
    const obj = cylinder(parent, mat, mid.x, mid.y, mid.z, radius, a.distanceTo(b), top, segments);
    obj.quaternion.setFromUnitVectors(yAxis, b.sub(a).normalize());
    return obj;
}
export function curve(parent, mat, points, radius, cuts = 24, sides = 6) {
    const path = new T.CatmullRomCurve3(points.map(p => v3(...p)));
    return mesh(parent, new T.TubeGeometry(path, cuts, radius, sides), mat);
}

// Combine repeated static parts such as railing posts, baubles and bulbs.
export function batch(root) {
    root.updateWorldMatrix(true, true);
    const inv = root.matrixWorld.clone().invert();
    const sets = new Map();
    root.traverse(obj => {
        if (!obj.isMesh || obj.isInstancedMesh || obj.material.transparent || obj.children.length) return;
        const key = obj.geometry.id + ':' + obj.material.id;
        if (!sets.has(key)) sets.set(key, []);
        sets.get(key).push(obj);
    });
    const matrix = new T.Matrix4();
    for (const list of sets.values()) {
        if (list.length < 2) continue;
        const { geometry, material } = list[0];
        const instances = new T.InstancedMesh(geometry, material, list.length);
        list.forEach((part, i) => {
            instances.setMatrixAt(i, matrix.multiplyMatrices(inv, part.matrixWorld));
            part.removeFromParent();
        });
        root.add(instances);
    }
}

let gradient;
export function radialMap() {
    if (!gradient) gradient = paint(128, 128, ctx => {
        const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
        for (const [pos, alpha] of [[0, 1], [.13, .62], [.3, .24], [.57, .072], [1, 0]]) {
            g.addColorStop(pos, 'rgba(255,255,255,' + alpha + ')');
        }
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, 128, 128);
    });
    return gradient;
}
export function glow(parent, color, x, y, z, width, height = width, alpha = .5) {
    const obj = new T.Sprite(new T.SpriteMaterial({
        map: radialMap(), color, opacity: alpha, blending: T.AdditiveBlending,
        depthWrite: false, fog: false, transparent: true,
    }));
    obj.position.set(x, y, z);
    obj.scale.set(width, height, 1);
    parent.add(obj);
    return obj;
}

// A far skyline with extra space outside the window for leaning and for
// portrait screens. A smooth roll-off at grazing angles avoids visible seams.
export function backdrop(world, map, brightness, center, span) {
    const material = new T.ShaderMaterial({
        uniforms: { sky: { value: map }, intensity: { value: brightness },
            middle: { value: center }, size: { value: span } },
        vertexShader: `
            varying vec2 slope;
            void main() {
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
                slope = (modelMatrix * vec4(position, 1.)).xy / 120.;
            }`,
        fragmentShader: `
            varying vec2 slope;
            uniform float middle, size, intensity;
            uniform sampler2D sky;
            void main() {
                vec2 coord = (slope - vec2(0., middle)) / vec2(size * 2., size);
                vec2 edge = max(abs(coord) - .39, 0.);
                coord = sign(coord) * (min(abs(coord), .39) + .108 * (1. - exp(-edge * 9.2)));
                vec3 col = texture2D(sky, .5 + coord).rgb * intensity;
                float fade = smoothstep(.04, .35, max(edge.x, edge.y));
                gl_FragColor = vec4(mix(col, vec3(.002, .008, .024), fade), 1.);
            }`,
        depthWrite: false,
    });
    const obj = panel(world, material, 0, 0, -120, 540, 480);
    obj.renderOrder = -10;
    return material.uniforms;
}
