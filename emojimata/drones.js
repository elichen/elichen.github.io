import * as THREE from 'three';
import { C, K } from './cells.js';

// Combine the static parts once, then instance the whole frame. Local +X is
// the nose and +Z is the direction of thrust, as in the rigid-body model.
function airframe(sites) {
    const vertices = [], normals = [], colors = [], white = 0xf6f6f2, carbon = 0x242733;
    const part = (geo, color, x, y, z) => {
        if (geo.index) geo = geo.toNonIndexed();
        geo.translate(x, y, z);
        vertices.push(...geo.attributes.position.array);
        normals.push(...geo.attributes.normal.array);
        const rgb = new THREE.Color(color);
        for (let i = 0; i < geo.attributes.position.count; i++) colors.push(rgb.r, rgb.g, rgb.b);
    };
    const box = (l,w,h,color,x,y,z,angle=0) => part(new THREE.BoxGeometry(l,w,h).rotateZ(angle),color,x,y,z);
    const cylinder = (r,h,color,x,y,z) => part(new THREE.CylinderGeometry(r,r,h,10).rotateX(Math.PI/2),color,x,y,z);

    box(.116,.052,.034,carbon,0,0,0);
    box(.104,.059,.011,white,-.005,0,.019);
    part(new THREE.IcosahedronGeometry(1,1).scale(.063,.033,.018),white,0,0,.021);
    box(.043,.04,.002,0x68687a,-.016,0,.038);
    for (const sign of [-1,1]) {
        box(.21,.018,.01,carbon,0,0,0,sign*.687);
        box(.205,.012,.006,white,0,0,.008,sign*.687);
        box(.056,.0045,.017,white,-.006,sign*.028,.006);
        for (const side of [-1,1]) box(.008,.008,.028,carbon,side*.041,sign*.023,-.022);
    }
    // Camera and the two concentric lens rings.
    box(.023,.035,.03,0x121320,.056,0,0);
    part(new THREE.CylinderGeometry(.0125,.0125,.007,12).rotateZ(Math.PI/2),0x71747c,.07,0,0);
    part(new THREE.CylinderGeometry(.009,.009,.008,12).rotateZ(Math.PI/2),0x07122a,.072,0,0);
    for (const [x,y] of sites) {
        cylinder(.015,.021,0x252d39,x,y,.005);
        cylinder(.013,.011,0xbcc2ce,x,y,.015);
        cylinder(.005,.012,carbon,x,y,.023);
    }
    const geometry = new THREE.BufferGeometry();
    for (const [name, array] of Object.entries({position:vertices,normal:normals,color:colors})) {
        geometry.setAttribute(name, new THREE.Float32BufferAttribute(array,3));
    }
    return geometry;
}

function instance(scene, geo, material, count) {
    const mesh = new THREE.InstancedMesh(geo,material,count);
    mesh.frustumCulled = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(mesh);
    return mesh;
}

const propeller = {
    transparent: true, side: THREE.DoubleSide, depthWrite: false, forceSinglePass: true,
    vertexShader: /* glsl */`
        varying vec2 p;
        void main() {
            p=uv*2.-1.;
            gl_Position=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(position,1.);
        }`,
    fragmentShader: /* glsl */`
        varying vec2 p;
        void main() {
            float r=length(p);
            if(r>1.) discard;
            float blade=smoothstep(.85,.99,cos(atan(p.y,p.x)*3.+r*.7));
            float rim=smoothstep(.92,.976,r);
            gl_FragColor=vec4(mix(vec3(.5,.6,.73),vec3(.92,.98,1.),rim), .22+.28*blade+.36*rim);
        }`
};

// A luminous diffuser on the belly, plus the lens halo from that light.
// The body still occludes the LED when viewed from above.
const glow = {
    uniforms: { emoji: { value: 0 } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */`
        uniform float emoji;
        varying vec2 p;
        varying vec3 tint;
        varying float dim;
        void main() {
            tint = instanceColor;
            p = uv*2.-1.;
            vec4 center=modelViewMatrix*instanceMatrix*vec4(0.,0.,-.027,1.);
            dim = smoothstep(.35,4.,-center.z);
            center.xy += p*mix(.64,.92,emoji);
            center.z += .032;
            gl_Position=projectionMatrix*center;
        }`,
    fragmentShader: /* glsl */`
        uniform float emoji;
        varying vec2 p;
        varying vec3 tint;
        varying float dim;
        void main() {
            float r=length(p);
            float bloom = .26*exp(-4.6*r) + .76*exp(-17.*r);
            float inner = exp(-mix(248.,76.,emoji)*r*r);
            vec3 light = tint*(bloom+inner) + vec3(mix(.58,.13,emoji))*inner*length(tint);
            gl_FragColor = vec4(light, .32+.68*dim);
        }`
};

const palettes = {
    sphere: [0x477cff,0x30e0ff,0xc2fff8],
    torus: [0x4957ff,0x6e8cff,0xd0c3ff],
    heart: [0xff3966,0xff5069,0xffc2a4],
    cube: [0xed652e,0xffae42,0xfff4bd],
    poop: [0xff3805,0xff5510,0xff761f],
};

const dummy = new THREE.Object3D(), rotor = new THREE.Object3D(), matrix = new THREE.Matrix4();
const tint = new THREE.Color(), sparks = new THREE.Color(1,.39,.075);
const face = new THREE.Color(1.65,2.03,2.45);

export class Drones {
    constructor(scene, count, sites) {
        this.sites = sites;
        this.airframes = instance(scene, airframe(sites), new THREE.MeshStandardMaterial({
            vertexColors: true, roughness: .46, metalness: .22,
        }), count);
        this.rotors = instance(scene, new THREE.PlaneGeometry(.127,.127), new THREE.ShaderMaterial(propeller), count*4);
        this.leds = instance(scene, new THREE.SphereGeometry(.034, 10, 6).scale(1.4,1,.7).translate(0,0,-.023),
            new THREE.MeshBasicMaterial(), count);
        this.flares = instance(scene, new THREE.PlaneGeometry(1,1), new THREE.ShaderMaterial(glow), count);
        this.flares.renderOrder = 2;
        this.phase = new Float64Array(4 * count);
        this.last = 0;
        this.palette = [];
        this.setPalette('sphere');
        this.links = links(scene);
    }

    setPalette(name) {
        this.emoji = name === 'poop';
        this.palette = palettes[name].map(hex => new THREE.Color(hex).convertLinearToSRGB());
    }

    update(swarm, center, selected, camera) {
        const { bodies, cells, time } = swarm;
        this.links.update(cells,bodies,selected);
        const dt = Math.max(0,time-this.last);
        this.last = time;
        const { airframes, leds, rotors, flares, palette } = this;
        const emoji = this.emoji && selected < 0;
        flares.material.uniforms.emoji.value = emoji ? 1 : 0;
        const depth = camera.matrixWorld.elements;
        for (let i = 0; i < bodies.length; i++) {
            const b = bodies[i], { p, q, thrust } = b;
            dummy.position.fromArray(p);
            dummy.quaternion.set(q[1],q[2],q[3],q[0]);
            dummy.updateMatrix();
            airframes.setMatrixAt(i,dummy.matrix);
            leds.setMatrixAt(i,dummy.matrix);
            flares.setMatrixAt(i,dummy.matrix);
            const h = THREE.MathUtils.clamp(.5+(p[2]-center.z)/8,0,1);
            const value = Math.min(1,Math.max(0,cells.state[i*C+3]));
            tint.copy(palette[h>.5 ? 1 : 0]).lerp(palette[h>.5 ? 2 : 1], h>.5 ? 2*h-1 : 2*h);
            // Give the front and back of the shell different exposure.
            const side = depth[8]*(p[0]-center.x)+depth[9]*(p[1]-center.y)+depth[10]*(p[2]-center.z);
            let gain = selected < 0 ? .42+.68*THREE.MathUtils.smoothstep(side,-3.4,2) : 1;
            if (emoji) {
                // A local memory channel controls the white lights. No masks
                // in screen space or assigned positions for facial features.
                const white = THREE.MathUtils.smoothstep(cells.state[i*C+7],1.32,1.69);
                tint.lerp(face,white);
                gain = .06+1.12*THREE.MathUtils.smoothstep(side,-2.4,0);
            }
            tint.multiplyScalar((.035 + .965*value)*gain).lerp(sparks, b.flash);
            if (selected >= 0) {
                if (i === selected) tint.setRGB(1,.51,.08).multiplyScalar(.06+.94*value);
                else if (this.links.peers.has(i)) tint.setRGB(.33,1,.83);
                else tint.multiplyScalar(.18);
            }
            flares.setColorAt(i,tint);
            leds.setColorAt(i,tint.convertSRGBToLinear());
            for (let j = 0; j < 4; j++) {
                const k = 4*i+j;
                const rpm = Math.sqrt(thrust[j]/1.682e-8);
                this.phase[k] += (j%2?-1:1)*dt*rpm*(Math.PI/30);
                rotor.position.fromArray(this.sites[j]);
                rotor.position.z = .025;
                rotor.rotation.z = this.phase[k];
                rotor.updateMatrix();
                rotors.setMatrixAt(k,matrix.multiplyMatrices(dummy.matrix,rotor.matrix));
            }
        }
        for (const mesh of [airframes,leds,flares,rotors]) mesh.instanceMatrix.needsUpdate = true;
        leds.instanceColor.needsUpdate = flares.instanceColor.needsUpdate = true;
    }
}

function links(scene) {
    const geometry = new THREE.BufferGeometry();
    const points = new THREE.BufferAttribute(new Float32Array(6*K), 3);
    geometry.setAttribute('position',points);
    const mesh = new THREE.LineSegments(geometry,
        new THREE.LineBasicMaterial({ color: 0x99ffe6, transparent:true, depthWrite:false, opacity:.63 }));
    mesh.frustumCulled = false;
    scene.add(mesh);
    return {
        peers: new Set(),
        update(cells,bodies,i) {
            mesh.visible = i >= 0;
            if (!mesh.visible) return;
            this.peers.clear();
            for (let j = 0; j < cells.degree[i]; j++) {
                const id = cells.id[i*K+j];
                this.peers.add(id);
                points.setXYZ(2*j, ...bodies[i].p);
                points.setXYZ(2*j+1, ...bodies[id].p);
            }
            points.needsUpdate = true;
            geometry.setDrawRange(0,2*cells.degree[i]);
        }
    };
}
