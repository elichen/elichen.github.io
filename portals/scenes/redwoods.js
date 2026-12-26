import * as T from '../vendor/three/three.module.min.js';
import { group, loadTextures, random } from '../geometry.js';
import { forestFloor, trail } from './redwoods/ground.js';
import { trees } from './redwoods/trees.js';
import { foliage } from './redwoods/foliage.js';
import { sunlight } from './redwoods/lighting.js';

export default async function redwoods() {
    const maps = await loadTextures('duff', 'footpath', 'sequoia', 'swordfern', 'coastbough', 'tanoak', 'splitwood');
    const world = new T.Scene();
    const grove = group(world);
    const { mat, shared, prepare, scatter, dispose } = sunlight(world, grove, maps);
    forestFloor(grove, mat);
    const forest = trees(grove, mat);
    const posts = trail(grove, mat);
    foliage(grove, mat, forest, posts);
    const motes = pollen(world, shared);
    return {
        world, elevation: 1.54, horizon: .54, bloom: .29, prepare, scatter, dispose,
        // A deep crouch is possible on the trail, less so over the ferns.
        eyeFloor: x => .62 + .79 * T.MathUtils.smoothstep(Math.abs(x), 1.24, 2.36),
        update({ time, weather, pixels }) {
            shared.time.value = time;
            motes.visible = weather;
            motes.material.uniforms.pixels.value = pixels;
        },
    };
}

function pollen(world, shared) {
    const rand = random(385);
    const points = new T.BufferGeometry();
    const seeds = [];
    for (let i = 0; i < 960; ++i) seeds.push(rand() * 18 - 9, rand() * 8, -1.5 - rand() * 16);
    points.setAttribute('position', new T.Float32BufferAttribute(seeds, 3));
    const mat = new T.ShaderMaterial({
        transparent: true, blending: T.AdditiveBlending, depthWrite: false,
        uniforms: { ...shared, pixels: { value: 1 } },
        vertexShader: `
            uniform highp sampler2DShadow depths;
            uniform mat4 sunMatrix;
            uniform float time, pixels;
            varying float glow;
            void main() {
                vec3 p = position;
                p.x += sin(time * .26 + p.y) * .47;
                p.y = mod(p.y - time * .044 + .18 * cos(p.x + time * .67), 8.);
                vec3 s = (sunMatrix * vec4(p, 1.)).xyz;
                glow = .036 + .71 * texture(depths, s);
                gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.);
                gl_PointSize = clamp(.019 * pixels / gl_Position.w, 1., 8.);
            }`,
        fragmentShader: `
            varying float glow;
            void main() {
                float r = length(gl_PointCoord - .5);
                gl_FragColor = vec4(1., .85, .49, glow * (1. - smoothstep(0., .5, r)));
            }`,
    });
    const obj = new T.Points(points, mat);
    world.add(obj);
    return obj;
}
