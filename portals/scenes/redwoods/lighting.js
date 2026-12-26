import * as T from '../../vendor/three/three.module.min.js';
import { mesh, random, v3 } from '../../geometry.js';

const sun = v3(-.37, .47, -1).normalize();
const size = 3072;

const vertex = `
varying vec2 st;
varying vec3 pos, norm, tint;
uniform float time;
void main() {
    pos = position;
    norm = normal;
    st = uv;
    tint = color;
    #ifdef LEAF
        float wind = sin(time * 1.63 + pos.z * 1.6 + pos.x) + .52 * sin(time * 2.4 + pos.x * 3.7);
        pos.xz += vec2(1., .44) * (.009 * wind * uv.y * uv.y);
    #endif
    #ifdef SLUG
        float neck = smoothstep(.058, .12, uv.x);
        pos.z += .009 * neck * sin(time * .88);
        pos.y += neck * (.003 + .051 * uv.y) * sin(time * 1.05 + uv.x * 11.);
    #endif
    gl_Position = projectionMatrix * viewMatrix * vec4(pos, 1.);
}`;

const shadow = `
uniform highp sampler2DShadow depths;
uniform mat4 sunMatrix;
uniform vec3 sun;
float visibility(vec3 p) {
    vec2 edge = abs(p.xy - .5);
    float t = smoothstep(.42, .5, max(edge.x, edge.y));
    return mix(texture(depths, p), .23, t);
}`;

const haze = `
vec3 air(vec3 dir, float d) {
    float k = max(0., dot(dir, sun));
    float f = smoothstep(-.1, .54, dir.y);
    vec3 sky = mix(vec3(.047, .117, .12), vec3(.41, .65, .72), f);
    sky += vec3(.96, .69, .32) * pow(k, 16.) * (.29 + .94 * f);
    return sky * (1. - exp(-.00074 * d * d));
}`;

const fragment = `
varying vec2 st;
varying vec3 pos, norm, tint;
uniform sampler2D albedo, pathMap, grain;
${shadow}
${haze}
float noiseAt(vec2 q) { return texture2D(grain, q / 256.).r; }
float flecks(vec2 q) {
    return .49 * noiseAt(q) + .31 * noiseAt(q * 3.42) + .2 * noiseAt(q * 14.7);
}
float lightAt(vec3 p) {
    float phi = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584)))) * 6.283;
    vec2 a = vec2(cos(phi), sin(phi)) / ${size}.;
    vec2 b = vec2(a.y, -a.x);
    vec2 c = (a + b) * 2.51, d = (a - b) * 2.51;
    vec3 s = (sunMatrix * vec4(p, 1.)).xyz;
    s.z -= .00028;
    return .135 * (visibility(s + vec3(a, 0.)) + visibility(s - vec3(a, 0.))
        + visibility(s + vec3(b, 0.)) + visibility(s - vec3(b, 0.)))
        + .115 * (visibility(s + vec3(c, 0.)) + visibility(s - vec3(c, 0.))
        + visibility(s + vec3(d, 0.)) + visibility(s - vec3(d, 0.)));
}
// Perturb the surface in world space using the local relief of the material.
vec3 detail(vec3 n, float height) {
    vec3 a = cross(dFdy(pos), n), b = cross(n, dFdx(pos));
    float det = dot(dFdx(pos), a);
    vec3 gradient = a * dFdx(height) + b * dFdy(height);
    return normalize(n - gradient / (sign(det) * max(.0000001, abs(det)) + 1.e-10));
}
void main() {
    vec3 ray = pos - cameraPosition;
    float d = length(ray);
    vec3 dir = ray / d;
    vec3 n = normalize(norm);
    if (dot(n, dir) > 0.) n = -n;
    vec3 color = tint;
    float sheen = 0.;
    #ifdef LEAF
        vec4 blade = texture2D(albedo, st);
        if (blade.a < .355) discard;
        color *= blade.rgb;
        sheen = .08;
    #elif defined(SOIL)
        vec2 p = pos.xz;
        float variation = flecks(p * 1.8);
        float grit = flecks(p * 11.);
        float edge = abs(st.x) - st.y + variation * .56 + grit * .3 - .35;
        float litter = smoothstep(-.42, .22, edge);
        vec3 dirt = texture2D(pathMap, p * .45).rgb * vec3(.79, .76, .77);
        vec3 bed = texture2D(albedo, p * .71 + .052 * variation).rgb;
        color = mix(dirt, bed * vec3(.51, .69, .65), litter);
        color *= .58 + variation * .83 + (grit - .5) * .64;
        color *= mix(1., .53, smoothstep(0., .46, edge));
        n = detail(n, .016 * color.r + .007 * grit);
    #elif defined(BARK) || defined(WOOD)
        vec3 texel = texture2D(albedo, st).rgb;
        float luma = dot(texel, vec3(.42, .44, .14));
        vec2 cut = pos.xy + pos.zy * vec2(.64, .07);
        float mottling = flecks(cut * vec2(2.4, 1.82));
        float moss = flecks(cut * 16.) * .44 + mottling * .56;
        #ifdef WOOD
            float lines = flecks(st * vec2(107., 4.1));
            color *= texel * vec3(.84, .67, .55) * (.46 + lines * .91);
            moss += .13 * n.y - .078;
            n = detail(n, .014 * luma + .003 * lines);
        #else
            color *= texel * vec3(.84, .99, 1.12) * (.47 + 1.12 * mottling);
            moss += .149 * n.y + .17 * (1. - smoothstep(.16, 1.26, pos.y));
            n = detail(n, .025 * luma);
        #endif
        color = mix(color, vec3(.059, .099, .019) * (.32 + 7. * luma), smoothstep(.59, .75, moss));
        color += vec3(.15, .165, .11) * smoothstep(.72, .84, mottling) * (.39 + 4. * luma);
    #elif defined(SLUG)
        color *= vec3(.96, .69, .042) * (.91 + .16 * noiseAt(pos.xy * 376.));
        sheen = .21;
    #elif defined(FAR) || defined(BRANCH)
        color *= vec3(.112, .056, .034);
    #else
        color *= .51;
    #endif

    float mu = max(0., dot(sun, dir));
    float light = lightAt(pos + n * .014);
    float cosine = dot(n, sun);
    vec3 ambient = mix(vec3(.039, .068, .057), vec3(.51, .775, .94), n.y * .5 + .5);
    ambient *= .73 + .22 * sin(pos.x * .61 + pos.z * .83) + .1 * cos(pos.z * 1.63);
    float diffuse = max(0., cosine);
    #ifdef SLUG
        ambient += vec3(.22, .18, .12) + .36 * max(0., dot(n, vec3(.316, .894, .316)));
        sheen += .05;
        diffuse += .15;
    #endif
    float rim = 1. - max(0., dot(n, -dir));
    ambient += vec3(.22, .147, .087) * smoothstep(.245, .89, mu) * pow(rim, 3.);
    #ifdef BARK
        ambient *= vec3(1.36, 1.12, 1.) * (.62 + .45 * smoothstep(.1, 1.85, pos.y));
    #endif
    #ifdef WOOD
        ambient *= vec3(1.5, 1.16, .95) * (.55 + .45 * smoothstep(.0, .24, pos.y));
    #endif
    #if defined(LEAF) || defined(SORREL)
        diffuse = .35 + .41 * abs(cosine) + .37 * pow(mu, 6.);
        ambient *= vec3(.75, .87, 1.18);
        diffuse *= .69;
    #endif
    vec3 sunlight = vec3(7.51, 5.51, 2.98) * light;
    vec3 hdr = color * (ambient + sunlight * diffuse);
    hdr += sheen * sunlight * pow(max(0., dot(n, normalize(sun - dir))), 14.);
    float depth = max(0., d - max(0., cameraPosition.z) / -dir.z - 2.);
    hdr = hdr * exp(-.00074 * depth * depth) + air(dir, depth);
    gl_FragColor = vec4(hdr, 1.);
}`;

function noise() {
    const rand = random(55);
    const bytes = Uint8Array.from({ length: 256 ** 2 }, () => 256 * rand());
    const tex = new T.DataTexture(bytes, 256, 256, T.RedFormat);
    tex.wrapS = tex.wrapT = T.RepeatWrapping;
    tex.magFilter = tex.minFilter = T.LinearFilter;
    tex.needsUpdate = true;
    return tex;
}

function sky(world) {
    const dome = new T.ShaderMaterial({
        side: T.BackSide, depthWrite: false,
        uniforms: { sun: { value: sun } },
        vertexShader: `
            varying vec3 dir;
            void main() {
                dir = position;
                gl_Position = projectionMatrix * viewMatrix * vec4(position + cameraPosition, 1.);
            }`,
        fragmentShader: `
            varying vec3 dir;
            uniform vec3 sun;
            ${haze}
            void main() {
                vec3 ray = normalize(dir);
                float angle = length(ray - sun);
                vec3 disk = vec3(1., .82, .51) * (1.6 * exp(-angle * 14.) + 19. * exp(-angle * 94.));
                gl_FragColor = vec4(air(ray, 200.) + disk, 1.);
            }`,
    });
    const ball = mesh(world, new T.SphereGeometry(150, 24, 12), dome);
    ball.frustumCulled = false;
    ball.renderOrder = 10;
}


// Reconstruct a ray through the actual off-axis frustum and stop at the
// first surface. Only points visible from the sun contribute to a shaft.
function volume(uniforms) {
    const target = new T.WebGLRenderTarget(1, 1, { depthBuffer: false });
    const material = new T.ShaderMaterial({
        depthTest: false, depthWrite: false,
        uniforms: { ...uniforms, cameraDepth: { value: null }, inverseProjection: { value: null }, eye: { value: null } },
        vertexShader: `
            varying vec2 st;
            void main() {
                st = uv;
                gl_Position = vec4(position.xy, 0., 1.);
            }`,
        fragmentShader: `
            varying vec2 st;
            uniform mat4 inverseProjection;
            uniform vec3 eye;
            uniform sampler2D cameraDepth;
            ${shadow}
            void main() {
                float z = texture2D(cameraDepth, st).x;
                vec4 end = inverseProjection * vec4(st * 2. - 1., z * 2. - 1., 1.);
                vec3 ray = end.xyz / end.w;
                vec3 dir = normalize(ray);
                float start = max(0., eye.z / -dir.z);
                float len = clamp(length(ray) - start, 0., 36.);
                vec3 origin = (sunMatrix * vec4(eye + dir * start, 1.)).xyz;
                vec3 delta = (sunMatrix * vec4(dir * len, 0.)).xyz;
                float phase = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584))));
                float illumination = 0.;
                for (int i = 0; i < 40; i++) {
                    float t = (float(i) + phase) * .025;
                    illumination += visibility(origin + delta * t) * exp(t * len * -.046);
                }
                float mu = max(0., dot(sun, dir));
                float scatter = .003 + .074 * pow(mu, 11.);
                gl_FragColor = vec4(vec3(1., .807, .443) * (illumination * len * .025 * scatter), 1.);
            }`,
    });
    return {
        scatter({ screen, main, camera, quad, flat }) {
            target.setSize(Math.ceil(main.width / 2), Math.ceil(main.height / 2));
            const u = material.uniforms;
            u.cameraDepth.value = main.depthTexture;
            u.inverseProjection.value = camera.projectionMatrixInverse;
            u.eye.value = camera.position;
            quad.material = material;
            screen.setRenderTarget(target);
            screen.render(quad, flat);
            return target.texture;
        },
        dispose() {
            material.dispose();
            target.dispose();
        },
    };
}

export function sunlight(world, grove, maps) {
    for (const map of [maps.duff, maps.footpath, maps.sequoia, maps.splitwood]) {
        map.wrapS = map.wrapT = T.RepeatWrapping;
    }
    sky(world);
    // Limit shadow casters to the near grove. Layers beyond the break in
    // the canopy contribute to the atmospheric background.
    const light = new T.OrthographicCamera(-17, 17, 15, -15, 67.5, 128);
    const center = v3(0, 4, -12);
    light.position.copy(center).addScaledVector(sun, 71);
    light.lookAt(center);
    light.updateMatrixWorld();
    const matrix = new T.Matrix4().makeScale(.5, .5, .5).setPosition(.5, .5, .5)
        .multiply(light.projectionMatrix).multiply(light.matrixWorldInverse);
    const depth = new T.DepthTexture(size, size);
    depth.compareFunction = T.LessEqualCompare;
    depth.minFilter = depth.magFilter = T.LinearFilter;
    // Only depth is sampled. Reserve a single channel for the unused color
    // attachment, and a smaller map on mobile GPUs.
    const map = new T.WebGLRenderTarget(size, size, { depthTexture: depth, format: T.RedFormat });
    const shared = {
        sun: { value: sun }, sunMatrix: { value: matrix }, depths: { value: depth },
        grain: { value: noise() }, time: { value: 0 },
    };
    const shafts = volume(shared);
    const casters = new Map();
    function surface(type, albedo = null) {
        const mat = new T.ShaderMaterial({
            vertexShader: vertex, fragmentShader: fragment, defines: { [type]: 1 },
            uniforms: { ...shared, albedo: { value: albedo }, pathMap: { value: maps.footpath } },
            side: T.DoubleSide, vertexColors: true,
        });
        if (type !== 'FAR') {
            const cutout = type === 'LEAF';
            casters.set(mat, new T.MeshDepthMaterial({
                side: T.DoubleSide, colorWrite: false,
                map: cutout ? albedo : null, alphaTest: cutout ? .4 : 0,
            }));
        }
        return mat;
    }
    let dirty = true, canvas;
    const restore = () => { dirty = true; };
    return {
        mat: {
            bark: surface('BARK', maps.sequoia), distant: surface('FAR'), branch: surface('BRANCH'),
            soil: surface('SOIL', maps.duff), rail: surface('WOOD', maps.splitwood), stone: surface('STONE'),
            oak: surface('LEAF', maps.tanoak), fern: surface('LEAF', maps.swordfern),
            needles: surface('LEAF', maps.coastbough), sorrel: surface('SORREL'),
            slug: surface('SLUG'),
        },
        shared,
        // The grove and sun are fixed, so bake once, even as the viewer moves.
        prepare(screen) {
            if (!dirty) return;
            canvas = screen.domElement;
            const resolution = Math.min(navigator.maxTouchPoints ? size / 2 : size, screen.capabilities.maxTextureSize);
            map.setSize(resolution, resolution);
            canvas.addEventListener('webglcontextrestored', restore);
            const originals = grove.children.map(child => child.material);
            try {
                for (const obj of grove.children) {
                    const depthMaterial = casters.get(obj.material);
                    if (depthMaterial) obj.material = depthMaterial;
                    else obj.visible = false;
                }
                screen.setRenderTarget(map);
                screen.render(grove, light);
                dirty = false;
            } finally {
                grove.children.forEach((obj, i) => {
                    obj.material = originals[i];
                    obj.visible = true;
                });
                screen.setRenderTarget(null);
            }
        },
        scatter: shafts.scatter,
        dispose() {
            canvas?.removeEventListener('webglcontextrestored', restore);
            for (const caster of casters.values()) caster.dispose();
            map.dispose();
            shafts.dispose();
        },
    };
}
