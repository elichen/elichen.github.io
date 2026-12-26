import * as T from './vendor/three/three.module.min.js';
import { estimateViewportCm, project } from './view.js';

const vertexShader = `
varying vec2 vUv;
void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0., 1.);
}`;

// Each reduction uses overlapping bilinear samples. The coarsest levels
// provide the broad halos around signs and lanterns, the first the tight glow.
const downsample = `
varying vec2 vUv;
uniform sampler2D source;
uniform vec2 delta;
uniform bool first;
void main() {
    vec2 d = delta;
    vec3 a = texture2D(source, vUv + d).rgb + texture2D(source, vUv - d).rgb;
    vec3 b = texture2D(source, vUv + vec2(-d.x, d.y)).rgb + texture2D(source, vUv + vec2(d.x, -d.y)).rgb;
    vec3 c = (a + b) * .2 + texture2D(source, vUv).rgb * .2;
    if (first) c *= smoothstep(.15, 1.15, max(c.r, max(c.g, c.b)));
    gl_FragColor = vec4(c, 1.);
}`;

// View-space contact shading, reconstructed from the actual off-axis
// projection (including its principal-point shift) and the depth buffer.
const occlusion = `
varying vec2 vUv;
uniform sampler2D depth;
uniform mat4 inverseProjection;
uniform vec2 focal;
uniform float maxDepth;
vec3 positionAt(vec2 uv) {
    float z = texture2D(depth, uv).x;
    vec4 v = inverseProjection * vec4(uv * 2. - 1., z * 2. - 1., 1.);
    return v.xyz / v.w;
}
void main() {
    vec3 p = positionAt(vUv);
    vec3 normal = normalize(cross(dFdx(p), dFdy(p)));
    float shade = 0.;
    if (p.z > -maxDepth) {
        float phase = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584)))) * 6.283;
        vec2 dir = vec2(cos(phase), sin(phase));
        vec2 radius = .52 * focal / -p.z;
        for (int i = 0; i < 12; i++) {
            float t = (float(i) + .65) / 12.;
            vec3 delta = positionAt(vUv + dir * radius * t * t) - p;
            float d = max(.0001, length(delta));
            shade += max(0., (dot(delta, normal) - .014) / d) * max(0., 1. - d);
            dir = mat2(-.7374, -.6755, .6755, -.7374) * dir;
        }
    }
    gl_FragColor = vec4(vec3(clamp(1. - shade * .247, .27, 1.)), 1.);
}`;

const composite = `
varying vec2 vUv;
uniform sampler2D source, glow0, glow1, glow2, glow3, glow4;
uniform sampler2D contact, shafts;
uniform vec2 pixel;
uniform bool shaded, scatter;
uniform float bloom;
void main() {
    vec3 c = texture2D(source, vUv).rgb;
    if (shaded) {
        vec2 d = pixel * vec2(1., -1.);
        float ao = texture2D(contact, vUv + pixel).x + texture2D(contact, vUv - pixel).x
                 + texture2D(contact, vUv + d).x + texture2D(contact, vUv - d).x;
        c *= mix(.25 * ao, 1., smoothstep(.37, 1.5, max(c.r, max(c.g, c.b))));
    }
    vec3 light = texture2D(glow0, vUv).rgb * .21 + texture2D(glow1, vUv).rgb * .21
               + texture2D(glow2, vUv).rgb * .24 + texture2D(glow3, vUv).rgb * .28
               + texture2D(glow4, vUv).rgb * .34;
    c += light * bloom;
    if (scatter) c += texture2D(shafts, vUv).rgb;
    // Soft shoulder for bright lights, leaving the shadows intact.
    vec3 high = max(c - .66, 0.);
    c = min(c, .66) + .34 * high / (.34 + high);
    gl_FragColor = vec4(c, 1.);
    #include <colorspace_fragment>
    float grain = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584))));
    gl_FragColor.rgb += (grain - .5) * .015;
}`;

function pass(fragmentShader, values) {
    const uniforms = {};
    for (const [k, value] of Object.entries(values)) uniforms[k] = { value };
    return new T.ShaderMaterial({ vertexShader, fragmentShader, uniforms, depthWrite: false, depthTest: false });
}

export class WindowRenderer {
    constructor(canvas) {
        this.screen = new T.WebGLRenderer({ canvas, powerPreference: 'high-performance' });
        const gl = this.screen.getContext();
        const support = gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES);
        this.msaa = support?.includes(4) && !navigator.maxTouchPoints;
        this.camera = new T.PerspectiveCamera(60, 1, .06, 250);
        this.mirror = this.camera.clone();
        const type = this.screen.extensions.has('EXT_color_buffer_float') ? T.HalfFloatType : T.UnsignedByteType;
        this.main = new T.WebGLRenderTarget(1, 1, { type, depthTexture: new T.DepthTexture(1, 1) });
        this.ao = new T.WebGLRenderTarget(1, 1, { depthBuffer: false });
        this.obscure = pass(occlusion, { depth: this.main.depthTexture,
            inverseProjection: this.camera.projectionMatrixInverse, focal: new T.Vector2(), maxDepth: 40 });
        this.reflection = new T.WebGLRenderTarget(1, 1, {
            type, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter,
        });
        this.levels = Array.from({ length: 5 }, () => new T.WebGLRenderTarget(1, 1, { type, depthBuffer: false }));
        this.reduce = pass(downsample, { source: null, delta: new T.Vector2(), first: false });
        const textures = {};
        this.levels.forEach((target, i) => { textures['glow' + i] = target.texture; });
        this.compose = pass(composite, { source: this.main.texture, bloom: .6, ...textures,
            contact: this.ao.texture, shaded: true, pixel: new T.Vector2(), shafts: null, scatter: false });
        this.quad = new T.Mesh(new T.PlaneGeometry(2, 2), this.reduce);
        this.quad.frustumCulled = false;
        this.flat = new T.Camera();
        this.resize();
    }

    resize(quality = 1) {
        const { clientWidth: w, clientHeight: h } = this.screen.domElement;
        if (!w || !h) return;
        this.viewport = estimateViewportCm(w, h, {
            screenW: window.screen.width,
            screenH: window.screen.height,
            dpr: window.devicePixelRatio || 1,
            coarse: matchMedia('(pointer: coarse)').matches,
        });
        const scale = quality * Math.min(window.devicePixelRatio, 2, Math.sqrt(3200000 / (w * h)));
        const width = Math.ceil(w * scale), height = Math.ceil(h * scale);
        this.screen.setSize(width, height, false);
        this.main.samples = quality === 1 && this.msaa && width * height < 2100000 ? 4 : 0;
        this.main.setSize(width, height);
        this.ao.setSize(Math.ceil(width / 2), Math.ceil(height / 2));
        this.compose.uniforms.shaded.value = quality > .8;
        this.compose.uniforms.pixel.value.set(1.2 / width, 1.2 / height);
        this.reflection.setSize(Math.ceil(width * .6), Math.ceil(height * .6));
        this.levels.forEach((rt, i) => rt.setSize(Math.ceil(width / (2 << i)), Math.ceil(height / (2 << i))));
    }

    draw(scene, eyeCm, time, weather) {
        const { camera, mirror, screen, main, reflection, quad, flat } = this;
        project(camera, this.viewport, eyeCm, scene);
        const p = camera.projectionMatrix.elements;
        const shape = {
            width: 2 / p[0],
            height: 2 / p[5],
            narrow: this.viewport.narrow,
        };
        scene.prepare?.(screen);
        scene.update?.({ time, weather, shape, pixels: main.height, camera });
        if (scene.floor) {
            // Reflect the eye and the asymmetric frustum in the plane y = 0.
            // The floor shader flips the image vertically and perturbs it.
            mirror.position.copy(camera.position);
            mirror.position.y *= -1;
            mirror.projectionMatrix.copy(camera.projectionMatrix);
            mirror.projectionMatrix.elements[9] *= -1;
            mirror.projectionMatrixInverse.copy(mirror.projectionMatrix).invert();
            scene.floor.visible = false;
            screen.setRenderTarget(reflection);
            screen.render(scene.world, mirror);
            scene.floor.visible = true;
            scene.floor.material.uniforms.reflection.value = reflection.texture;
        }
        screen.setRenderTarget(main);
        screen.render(scene.world, camera);

        const shafts = scene.scatter?.({ screen, main, camera, quad, flat });
        this.compose.uniforms.scatter.value = !!shafts;
        this.compose.uniforms.shafts.value = shafts ?? null;
        if (this.compose.uniforms.shaded.value) {
            this.obscure.uniforms.focal.value.set(p[0], p[5]);
            this.obscure.uniforms.maxDepth.value = camera.near + 32;
            screen.setRenderTarget(this.ao);
            quad.material = this.obscure;
            screen.render(quad, flat);
        }
        quad.material = this.reduce;
        const u = this.reduce.uniforms;
        let previous = main;
        for (const rt of this.levels) {
            u.first.value = previous === main;
            u.delta.value.set(1 / previous.width, 1 / previous.height);
            u.source.value = previous.texture;
            screen.setRenderTarget(rt);
            screen.render(quad, flat);
            previous = rt;
        }
        quad.material = this.compose;
        this.compose.uniforms.bloom.value = scene.bloom ?? .45;
        screen.setRenderTarget(null);
        screen.render(quad, flat);
    }
}
