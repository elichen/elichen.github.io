// A continuous sky, three ridgelines and a lake. The water samples a second
// camera below the surface, so lights and aircraft move in the reflection too.
import * as THREE from 'three';
import { randomStream } from './flight.js';

const TAU = 2*Math.PI;
const vertex = /* glsl */`
varying vec3 world;
void main() {
    vec4 p = modelMatrix * vec4(position, 1.);
    world = p.xyz;
    gl_Position = projectionMatrix * viewMatrix * p;
}`;

const sky = /* glsl */`
varying vec3 world;
uniform sampler2D noiseMap;

float noise(vec2 p) { return texture2D(noiseMap, p).r; }
float cloud(vec2 p) {
    return .47*noise(p) + .27*noise(p*2.1) + .15*noise(p*4.3) +
           .075*noise(p*8.5) + .035*noise(p*17.);
}
float hash(vec2 p) {
    vec3 a = fract(vec3(p.xyx) * .1031);
    a += dot(a, a.yzx + 33.33);
    return fract((a.x + a.y) * a.z);
}
void main() {
    vec3 dir = normalize(world-cameraPosition);
    float h = max(dir.z, 0.);
    float sundown = pow(max(dot(dir.xy, vec2(-.526,.85)),0.), 5.);
    vec3 low = mix(vec3(.49,.47,.64), vec3(1.,.627,.378), sundown);
    vec3 middle = mix(vec3(.155,.226,.38), vec3(.407,.304,.446), sundown);
    vec3 sky = mix(low,middle,smoothstep(.025,.29,h));
    sky = mix(sky,vec3(.027,.064,.137),smoothstep(.085,.59,h));
    sky = mix(sky,vec3(.01,.026,.075),smoothstep(.48,.97,h));
    sky += sundown * vec3(.21,.105,.025) * exp(-7.*h);

    vec2 uv = dir.xy / (.045+h) * vec2(.013,.042);
    float n = cloud(uv+vec2(.13,.17));
    float clouds = smoothstep(.47,.78,n)*smoothstep(0.,.13,h);
    vec3 tint = mix(vec3(.147,.17,.237),vec3(.97,.58,.45),sundown*exp(-4.*h));
    sky = mix(sky,tint,clouds*.45);
    sky += clouds*vec3(.24,.095,.08)*exp(-4.*h);

    vec2 st = (dir.xy/(1.+h))*415.;
    vec2 box = floor(st);
    float lum = hash(box);
    vec2 pt = fract(st) - (.24 + vec2(hash(box+.46),hash(box+97.1))*.52);
    float star = smoothstep(.994,1.,lum)*exp(-97.*dot(pt,pt));
    sky += star*.74*smoothstep(.2,.524,h);
    sky += (hash(gl_FragCoord.xy)-.5)/255.;
    gl_FragColor = vec4(sky,1.);
}`;

const water = /* glsl */`
varying vec3 world;
uniform sampler2D reflected;
uniform mat4 mirror;
uniform sampler2D noiseMap;
uniform float time;

vec2 wave(vec2 uv) {
    return texture2D(noiseMap,uv).rg - .5;
}
void main() {
    vec3 toEye = cameraPosition-world;
    float d = length(toEye);
    vec2 p = world.xy;
    vec2 dir = normalize(toEye.xy+vec2(.0001));
    // A mix of travelling capillary waves and longer swells. The normal
    // fluctuations die down at the horizon as the waves become subpixel.
    vec2 a = wave(p*vec2(.00085,.0036) + time*vec2(.0004,.0016));
    vec2 b = wave(p*vec2(.003,.014) - time*vec2(.002,.003));
    vec2 c = wave(p*vec2(.011,.039) + time*vec2(.002,-.006));
    vec2 ripple = a*.43 + b*.65 + c*.43;
    float chop = dot(ripple,dir);
    vec4 proj = mirror*vec4(world,1.);
    vec2 uv = .5+.5*proj.xy/proj.w;
    float extent = min(1., 58./d);
    vec2 jitter = vec2(ripple.x*.015, chop*.139 + ripple.y*.035)*extent;
    vec3 reflectedLight = texture2D(reflected, clamp(uv+jitter,.001,.999)).rgb;
    float fresnel = pow(1.-clamp(toEye.z/d-chop*.1,0.,1.),4.);
    vec3 deep = vec3(.018,.063,.113);
    vec3 color = mix(deep,reflectedLight, .26 + .62*fresnel);
    color += vec3(.019,.036,.048)*chop*extent;
    gl_FragColor = vec4(color,1.);
}`;

function noiseTexture(random) {
    const n = 256, data = new Uint8Array(n*n*2);
    for (let i = 0; i < data.length; i++) data[i] = random()*256;
    const t = new THREE.DataTexture(data, n, n, THREE.RGFormat);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearMipMapLinearFilter;
    t.generateMipmaps = true;
    t.needsUpdate = true;
    return t;
}

// Sample a continuous height field on annuli. Keeping the far range in
// world space gives the shoreline parallax when the viewer orbits.
function ridge(scene, random, noiseMap, radius, haze, height) {
    const cols = 1792, rows = 26;
    const vertices = new Float32Array(cols*rows*3);
    const faces = new Uint16Array(cols*(rows-1)*6);
    const bytes = noiseMap.value.image.data;
    const at = (x,y) => bytes[((x&255)+(y&255)*256)*2] / 255;
    const smooth = t => t*t*(3-2*t);
    const lerp = (x,y,t) => x+(y-x)*t;
    function noise(u,v) {
        const i = Math.floor(u), j = Math.floor(v), a = smooth(u-i), b = smooth(v-j);
        return lerp(lerp(at(i,j),at(i+1,j),a),lerp(at(i,j+1),at(i+1,j+1),a),b);
    }
    const ox = random()*256, oy = random()*256;
    function terrain(x,y) {
        let u = ox+x*4, v = oy+y*4;
        let h = .2 + .55*noise(u,v), amp = .26;
        for (let k = 0; k < 7; k++) {
            const ridges = 1 - Math.abs(2*noise(u,v)-1);
            h += ridges*ridges*amp;
            const a = 1.74*u - 1.17*v;
            v = 1.17*u+1.74*v;
            u = a;
            amp *= .54;
        }
        return h;
    }
    let f = 0;
    for (let i = 0; i < cols; i++) {
        const phi = i*TAU/cols;
        const dy = Math.cos(phi), dx = Math.sin(phi);
        const valley = .52 + .48*Math.min(1, 2*Math.abs(dx-.08));
        const high = height * valley;
        for (let j = 0; j < rows; j++) {
            const t = j/(rows-1), index = i*rows+j;
            const r = .76 + .4*t;
            const z = high*terrain(dx*r,dy*r)*Math.pow(Math.sin(Math.PI*t),1.2) - .001;
            vertices.set([dx*r*radius,dy*r*radius,z*radius],index*3);
            if (j) {
                const next = ((i+1)%cols)*rows+j;
                faces.set([index-1,next-1,next,next,index,index-1],f);
                f += 6;
            }
        }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(vertices,3));
    geometry.setIndex(new THREE.BufferAttribute(faces,1));
    geometry.computeVertexNormals();
    const material = new THREE.ShaderMaterial({
        vertexShader: /* glsl */`
            varying vec3 world;
            varying vec3 slope;
            void main() {
                world = position;
                slope = normal;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
            }`,
        side: THREE.DoubleSide,
        uniforms: { haze: {value:haze}, noiseMap, distanceScale: {value:1/radius} },
        fragmentShader: /* glsl */`
            varying vec3 world;
            varying vec3 slope;
            uniform float haze, distanceScale;
            uniform sampler2D noiseMap;
            float rock(vec2 p) {
                return texture2D(noiseMap,p).r;
            }
            void main() {
                vec3 p = world*distanceScale;
                vec3 dir = normalize(world);
                vec3 normal = normalize(slope);
                float west = pow(max(dot(dir.xy,vec2(-.56,.828)),0.),5.);
                vec2 uv = p.xy + p.z*vec2(.38,.56);
                float fine = rock(uv*6.);
                float grit = .5*rock(uv) + .3*rock(uv*2.44) + .2*fine;
                float sun = max(0.,dot(normal,vec3(-.88,-.45,.17)));
                float snowline = dir.z + .045*normal.z + .082*(grit-.5);
                float ice = smoothstep(.147,.172,snowline)*haze;
                vec3 color = mix(vec3(.015,.035,.078), vec3(.102,.156,.235),haze);
                color *= (.78 + .3*grit + .14*fine);
                color += vec3(.23,.236,.33)*ice*(.38+.45*sun);
                color += vec3(.26,.129,.081)*sun*sun*west*haze*(.46+ice);
                vec3 mist = mix(vec3(.342,.378,.59),vec3(.883,.492,.405),west);
                float fog = (.06+haze*.67)*exp(-p.z*4.25);
                color = mix(color,mist,fog);
                color += vec3(.10,.09,.13)*(1.-smoothstep(.004,.067,p.z))*haze;
                gl_FragColor = vec4(color,1.);
            }`,
    });
    scene.add(new THREE.Mesh(geometry, material));
}

// Trace the lights of a winding lakeside road and the windows behind it.
function shore(scene, random) {
    const p = [], colors = [], sizes = [];
    const warm = [1.,.62,.31], cool = [.56,.76,1.];
    const road = phi => 233 + 18*Math.sin(9*phi) + 7*Math.sin(23*phi);
    function light(phi, radius, height, tint, gain, size) {
        p.push(radius*Math.sin(phi), radius*Math.cos(phi), height);
        colors.push(...tint.map(v => v*gain));
        sizes.push(size);
    }
    for (let i = 0; i < 36; i++) {
        const center = TAU*random(), span = .04+.17*random();
        const rise = random()**2*5;
        for (let t = -.5; t < .5; t += .007/span) {
            const phi = center+t*span;
            const z = .78 + .3*Math.cos(62*phi) + (1-4*t*t)*rise;
            if (random() < .85) light(phi,road(phi),z,warm,.5+.68*random(),1.2+random());
            if (random() < .38) continue;
            const tint = random() < .73 ? warm : cool;
            const r = road(phi)+2+random()*8;
            const floors = 1+Math.floor(3*random()**2);
            for (let row = 0; row < floors; row++) {
                for (let col = 0; col < 3; col++) {
                    if (random() < .34) continue;
                    light(phi+col*.00175,r,z+1.15+row*.86,tint,.25+random()*.6,.83+random()*.73);
                }
            }
        }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(p,3));
    geo.setAttribute('tint', new THREE.Float32BufferAttribute(colors,3));
    geo.setAttribute('size', new THREE.Float32BufferAttribute(sizes,1));
    const lights = new THREE.Points(geo, new THREE.ShaderMaterial({
        vertexShader: /* glsl */`
            attribute vec3 tint;
            attribute float size;
            varying vec3 glow;
            void main(){
                glow=tint;
                gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
                gl_PointSize=size*2.;
            }`,
        fragmentShader: /* glsl */`
            varying vec3 glow;
            void main(){
                vec2 d=gl_PointCoord-.5;
                gl_FragColor=vec4(glow,exp(-dot(d,d)*18.));
            }`,
        blending: THREE.AdditiveBlending, transparent: true, depthWrite: false,
    }));
    scene.add(lights);
}

export class Lake {
    constructor(scene) {
        const random = randomStream(5121);
        const noiseMap = { value: noiseTexture(random) };
        const dome = new THREE.Mesh(new THREE.SphereGeometry(3000, 64, 32), new THREE.ShaderMaterial({
            uniforms: { noiseMap }, vertexShader: vertex, fragmentShader: sky, side: THREE.BackSide,
            depthWrite: false,
        }));
        dome.renderOrder = -1;
        scene.add(dome);
        ridge(scene, random, noiseMap, 1840, .88, .219);
        ridge(scene, random, noiseMap, 790, .48, .14);
        ridge(scene, random, noiseMap, 360, .09, .094);
        shore(scene, random);
        const reflection = this.reflection = new THREE.WebGLRenderTarget(1, 1);
        this.camera = new THREE.PerspectiveCamera();
        this.mirror = new THREE.Matrix4();
        this.time = {value: 0};
        const surface = this.surface = new THREE.Mesh(new THREE.PlaneGeometry(1900,1900), new THREE.ShaderMaterial({
            vertexShader: vertex, fragmentShader: water,
            uniforms: { noiseMap, reflected: {value:reflection.texture}, mirror: {value:this.mirror}, time:this.time }
        }));
        scene.add(surface);
    }

    render(renderer, scene, camera, time) {
        const mirror = this.camera, texture = this.reflection;
        const scale = Math.min(.7, 1200 / renderer.domElement.width);
        texture.setSize(Math.round(renderer.domElement.width*scale), Math.round(renderer.domElement.height*scale));
        mirror.copy(camera);
        mirror.position.z *= -1;
        mirror.up.set(0,0,-1);
        const direction = camera.getWorldDirection(new THREE.Vector3());
        direction.z *= -1;
        mirror.lookAt(direction.add(mirror.position));
        mirror.updateMatrixWorld();
        this.mirror.multiplyMatrices(mirror.projectionMatrix, mirror.matrixWorldInverse);
        this.time.value = time;
        this.surface.visible = false;
        renderer.setRenderTarget(texture);
        renderer.render(scene, mirror);
        this.surface.visible = true;
        renderer.setRenderTarget(null);
        renderer.render(scene, camera);
    }
}
