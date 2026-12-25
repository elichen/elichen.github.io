import * as T from './vendor/three/three.module.min.js';
import { mesh, paint, random, TAU } from './geometry.js';

// World-space precipitation. The seed, drop speed and phase stay fixed as
// the eye moves, so the closest flakes have the strongest parallax.
export function precipitation(parent, snow) {
    const rand = random(640);
    const count = snow ? 3200 : 6400;
    const pos = [], phases = [];
    for (let i = 0; i < count; ++i) {
        const depth = 1.3 + rand() * (snow ? 25 : 19);
        const x = (rand() - .5) * (depth * 2.8 + 4), y = rand();
        for (let j = 0; j < (snow ? 1 : 2); ++j) {
            pos.push(x, y, -depth);
            phases.push(j);
        }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geo.setAttribute('end', new T.Float32BufferAttribute(phases, 1));
    const material = new T.ShaderMaterial({
        uniforms: { clock: { value: 0 }, scale: { value: 1 } },
        transparent: true, depthWrite: false, blending: T.AdditiveBlending,
        defines: snow ? { SNOW: 1 } : {},
        vertexShader: `
            attribute float end;
            varying float alpha;
            varying float blur;
            uniform float clock, scale;
            void main() {
                vec3 p = position;
                float seed = fract(p.x * 42.377 + p.z * 9.101);
                float range = 6. - p.z * 1.12;
                #ifdef SNOW
                    p.y = fract(p.y - clock * (.36 + seed * .64) / range) * range;
                    p.x += .42 * sin(clock * .83 + p.z) + .6 * sin(p.y * .72 + p.x) + .16 * cos(p.y * 2. - clock);
                    p.z += sin(p.y + p.x) * .31;
                #else
                    p.y = fract(p.y - clock * (8. + seed * 5.) / range) * range + end * (.12 + seed * .18);
                    p.x += p.y * .081;
                #endif
                vec4 view = modelViewMatrix * vec4(p, 1.);
                gl_Position = projectionMatrix * view;
                float dist = -view.z;
                float edge = smoothstep(.55, 2.6, dist);
                #ifdef SNOW
                    blur = 1. - smoothstep(1., 5., dist);
                    gl_PointSize = clamp((.012 + seed * .034 + .07 * blur) * scale / dist, 1.25, 64.);
                    alpha = (.44 + .52 * seed) * edge * (1. - .69 * blur);
                #else
                    alpha = (.022 + seed * .098) * edge * (1. - .73 * end);
                #endif
            }`,
        fragmentShader: `
            varying float alpha;
            varying float blur;
            void main() {
                #ifdef SNOW
                    float r = length(gl_PointCoord - .5) * 2.;
                    float a = 1. - smoothstep(.49 * (1. - blur), 1., r);
                    gl_FragColor = vec4(.80, .91, 1., a * alpha);
                #else
                    gl_FragColor = vec4(.3, .55, .81, alpha);
                #endif
            }`,
    });
    const obj = snow ? new T.Points(geo, material) : new T.LineSegments(geo, material);
    obj.frustumCulled = false;
    obj.renderOrder = 5;
    parent.add(obj);
    return (time, visible, scale) => {
        obj.visible = visible;
        material.uniforms.clock.value = time;
        material.uniforms.scale.value = scale;
    };
}

let plume;
export function steam(parent, x, y, z, size, color, opacity = .16) {
    if (!plume) {
        const rand = random(778);
        plume = paint(256, 256, ctx => {
            for (let i = 0; i < 180; i++) {
                const a = rand() * TAU, d = rand() * 88, r = rand() * 39 + 7;
                const px = 128 + d * Math.cos(a), py = 128 + d * Math.sin(a);
                const g = ctx.createRadialGradient(px, py, 0, px, py, r);
                g.addColorStop(0, '#ffffff38');
                g.addColorStop(1, '#ffffff00');
                ctx.fillStyle = g;
                ctx.fillRect(px - r, py - r, r * 2, r * 2);
            }
        });
    }
    const sprites = Array.from({ length: 7 }, () => {
        const obj = new T.Sprite(new T.SpriteMaterial({
            map: plume, color, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
        }));
        parent.add(obj);
        return obj;
    });
    return time => sprites.forEach((obj, i) => {
        const f = (time * .22 + i / sprites.length) % 1;
        const w = (.23 + f * 2.1) * size;
        obj.scale.set(w, w * 1.3, 1);
        obj.position.set(x + size * f * (.53 + .19 * Math.sin(i * 14.8 + time)), y + f * size * 2.4, z);
        obj.material.opacity = opacity * Math.sin(f * Math.PI) * (1 - f);
        obj.material.rotation = f + i * 1.9;
    });
}

// A stable repeating noise source sampled at independent scales on the ground.
export function noiseMap() {
    const rand = random(1944);
    const pixels = new Uint8Array(256 * 256 * 4);
    for (let i = 0; i < pixels.length; i++) pixels[i] = 256 * rand();
    const map = new T.DataTexture(pixels, 256, 256);
    map.magFilter = map.minFilter = T.LinearFilter;
    map.wrapS = map.wrapT = T.RepeatWrapping;
    map.needsUpdate = true;
    return map;
}

export function wetDeck(parent) {
    const floor = mesh(parent, new T.PlaneGeometry(35, 16), new T.ShaderMaterial({
        uniforms: {
            reflection: { value: null }, noise: { value: noiseMap() },
            clock: { value: 0 }, raining: { value: 1 },
        },
        vertexShader: `
            varying vec3 world;
            varying vec4 projected;
            void main() {
                world = (modelMatrix * vec4(position, 1.)).xyz;
                gl_Position = projected = projectionMatrix * viewMatrix * vec4(world, 1.);
            }`,
        fragmentShader: `
            varying vec3 world;
            varying vec4 projected;
            uniform sampler2D reflection, noise;
            uniform float clock, raining;

            vec4 grit(vec2 p) { return texture2D(noise, p / 256.) - .5; }
            vec2 ripple(vec2 p) {
                vec2 grid = floor(p);
                vec4 a = grit(grid + .5);
                vec2 center = fract(p) - .5 + a.xy * .6;
                float d = length(center);
                float t = fract(clock * 1.72 + a.z);
                float wave = sin(d * 60. - t * 31.) * (1. - t) * (1. - smoothstep(.16, .39, d));
                return wave * exp(-35. * abs(d - t * .46)) * center * 10.;
            }
            void main() {
                vec2 p = world.xz;
                vec2 cell = vec2(p.x / 2.1 + .5, p.y / 1.42);
                vec2 seam = abs(fract(cell + .5) - .5) * vec2(2.1, 1.42);
                float gap = min(seam.x, seam.y);
                float join = smoothstep(.003, .018, gap);
                float wet = smoothstep(-.28, .28, grit(p * 1.15).r + .5 * grit(p * 3.3).r
                                       + .26 * grit(p * 11.).r + .13 * grit(p * 25.).r);
                vec2 bump = grit(p * vec2(13., 32.)).xy * .54 + grit(p * 73.).xy
                          + grit(p * 116.).xy * .36 + grit(p * 4.).xy * .23;
                vec2 distortion = bump * (.61 - .52 * wet) + grit(p * 2.).yz * .14;
                distortion += raining * (ripple(p * 2.4) + ripple(p * 4.1 + .25)) * .58;
                vec2 uv = projected.xy / projected.w * .5 + .5;
                uv.y = 1. - uv.y;
                uv += distortion * vec2(.026, .097) * smoothstep(-13., -4., p.y);
                vec3 reflected = textureLod(reflection, uv, 2.45 - 1.85 * wet).rgb;
                vec3 eye = normalize(cameraPosition - world);
                float grazing = 1. - eye.y;
                float reflectance = .13 + .24 * wet + .35 * grazing * grazing;
                vec3 base = vec3(.009, .015, .026) * (.75 - .65 * wet + .44 * bump.x);
                // Broad reflected light from the overhead neon, outside the
                // mirror camera's field of view at grazing angles.
                float x = eye.x / eye.z + distortion.x * .17;
                float side = (cameraPosition.x + 3.2) / (cameraPosition.z + 6.7);
                float ad = (cameraPosition.x - 5.46) / (cameraPosition.z + 12.25);
                vec3 bounce = vec3(.73, .002, .063) * exp(-abs(x-side)*16.);
                bounce += vec3(.54, .003, .14) * exp(-abs(x-ad)*15.);
                bounce += vec3(.002, .39, .64) * exp(-abs(x+.64)*22.);
                base += bounce * (.27 + .63 * wet + bump.y * .46) * smoothstep(-10., -3., p.y);
                float stripe = 1. - smoothstep(.023, .028, abs(abs(p.x) - 3.05));
                base += vec3(.48, .22, .067) * step(-.06, grit(p * 28.).a) * stripe;
                vec3 col = (base + reflected * reflectance) * (.14 + .86 * join);
                gl_FragColor = vec4(col, 1.);
            }`,
    }), 0, 0, -5);
    floor.rotation.x = -Math.PI / 2;
    return floor;
}
