import * as THREE from 'three';
import { ORIGIN } from './flight.js';
import { Lake } from './lake.js';
import { Drones } from './drones.js';

const clamp = THREE.MathUtils.clamp;
const presets = {
    sphere: [-.03,-.192],
    torus: [.12,.855],
    heart: [.02,-.16],
    cube: [.55,.31],
    poop: [0,-.225],
};
const vec = new THREE.Vector3();
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

export class View {
    constructor(canvas, swarm, sites) {
        this.canvas = canvas;
        const renderer = this.renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:false});
        renderer.setClearColor(0x0a1423);
        const scene = this.scene = new THREE.Scene();
        const camera = this.camera = new THREE.PerspectiveCamera(42,1,.025,4000);
        this.frameMatrix = new THREE.Matrix4();
        this.previousMatrix = new THREE.Matrix4();
        canvas.addEventListener('webglcontextrestored', () => { this.previousSelection = null; });
        camera.up.set(0,0,1);
        const ambient = new THREE.HemisphereLight(0xf2f7ff,0x5974ce,1.86);
        ambient.position.set(0,0,1);
        scene.add(ambient);
        const key = new THREE.DirectionalLight(0xffcd95,3.2);
        key.position.set(-4,2,3);
        const fill = new THREE.DirectionalLight(0x9dcaff,1.4);
        fill.position.set(2,-5,4);
        scene.add(key,fill);
        this.lake = new Lake(scene);
        this.drones = new Drones(scene,swarm.bodies.length,sites);
        this.swarm = swarm;
        this.center = new THREE.Vector3(...ORIGIN);
        this.selected = -1;
        this.follow = false;
        this.aim = this.center.clone();
        this.pointers = new Map();
        this.resize();
        this.shape = 'sphere';
        this.home(true);
    }

    resize() {
        this.previousSelection = null;
        const {clientWidth:w,clientHeight:h} = this.canvas;
        this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2, Math.sqrt(2850000/(w*h))));
        this.renderer.setSize(w,h,false);
        this.width = w;
        this.height = h;
        this.camera.aspect = w/h;
        this.camera.updateProjectionMatrix();
        this.distance = Math.max(15.2, 12.5/(w/h));
        this.frameBetween(.075*h,.83*h);
    }

    frameBetween(top,bottom,left = 0) {
        // Move the lens centre instead of pitching the camera down when
        // the phone layout reserves more space for the controls.
        const h = this.height;
        this.preferredShift = (h-top-bottom)/2;
        this.preferredX = -left/2;
        const half = Math.tan(this.camera.fov*Math.PI/360);
        this.yCapacity = Math.max(.06,half*(bottom-top)/h);
        this.xCapacity = half*this.camera.aspect*.912*(1-left/this.width);
    }

    // Fit actual airframes, including outliers while the swarm assembles.
    // Kept separate from flight so the camera can never affect a cell.
    fit(target) {
        const c = Math.cos(this.az), s = Math.sin(this.az);
        const t = Math.cos(this.el), u = Math.sin(this.el);
        let radius = Math.max(14.9, 4.1/this.xCapacity);
        for (const {p} of this.swarm.bodies) {
            const x = p[0]-target.x, y = p[1]-target.y, z = p[2]-target.z;
            const side = x*c+y*s, axial = x*s-y*c;
            const up = z*t - axial*u, toward = axial*t+z*u;
            radius = Math.max(radius, (Math.abs(up)+.17)/this.yCapacity+toward,
                (Math.abs(side)+.17)/this.xCapacity+toward);
        }
        return radius;
    }

    home(snap = false) {
        [this.yaw,this.elevation] = presets[this.shape];
        this.zoom = 1;
        this.moved = false;
        this.follow = false;
        if (snap) {
            this.az = this.yaw;
            this.el = this.elevation;
            this.radius = this.distance;
        }
    }

    choose(shape) {
        this.shape = shape;
        this.drones.setPalette(shape);
        this.home();
    }

    project(i) {
        const p = this.swarm.bodies[i].p;
        vec.fromArray(p).project(this.camera);
        return {x:(.5+.5*vec.x)*this.canvas.clientWidth, y:(.5-.5*vec.y)*this.canvas.clientHeight, z:vec.z};
    }

    pick(x,y) {
        let id = -1, best = Infinity;
        for (let i = 0; i < this.swarm.bodies.length; i++) {
            const pos = this.project(i);
            if (pos.z > 1 || pos.z < -1) continue;
            const d = (x-pos.x)**2 + (y-pos.y)**2;
            if (d < best) { id = i; best = d; }
        }
        return {id, distance:Math.sqrt(best)};
    }

    nearby() {
        // Choose a visible foreground drone near the middle of the frame.
        let id = 0, best = Infinity;
        const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
        for (let i = 0; i < this.swarm.bodies.length; i++) {
            const p = this.project(i);
            if (p.z >= 1 || p.z < -1) continue;
            const score = Math.hypot(p.x-w*.5,p.y-h*.45) / h + p.z*100;
            if (score < best) { best = score; id = i; }
        }
        return id;
    }

    gust(i) {
        const b = this.swarm.bodies[i];
        vec.fromArray(b.p).sub(this.center);
        const dir = new THREE.Vector3(Math.cos(this.az),Math.sin(this.az),0);
        if (vec.dot(dir) < 0) dir.negate();
        dir.multiplyScalar(.8).addScaledVector(vec.normalize(),.8);
        dir.z = .27;
        return this.swarm.disturb(b.p,dir.normalize().toArray(),2.92,1.2);
    }

    bind(onTap) {
        const {canvas, pointers} = this;
        const pinch = () => {
            const [a,b] = pointers.values();
            return Math.max(1,Math.hypot(a.x-b.x,a.y-b.y));
        };
        canvas.addEventListener('pointerdown', e => {
            if (e.button !== 0) return;
            canvas.setPointerCapture(e.pointerId);
            pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
            this.drag = {x:e.clientX,y:e.clientY, moved:pointers.size>1};
        });
        canvas.addEventListener('pointermove', e => {
            const p = pointers.get(e.pointerId);
            if (!p) return;
            if (pointers.size === 2) {
                const before = pinch();
                p.x=e.clientX; p.y=e.clientY;
                this.scale(before/pinch());
                return;
            }
            if (Math.hypot(e.clientX-this.drag.x,e.clientY-this.drag.y)>4) this.drag.moved = true;
            if (this.drag.moved) {
                this.orbit((p.x-e.clientX)*.006, (e.clientY-p.y)*.005);
                p.x=e.clientX; p.y=e.clientY;
            }
        });
        canvas.addEventListener('pointerup', e => {
            if (!pointers.delete(e.pointerId) || this.drag.moved) return;
            const {id,distance} = this.pick(e.clientX,e.clientY);
            if (id >= 0 && distance < 110) onTap(id,e.shiftKey);
        });
        for (const event of ['pointercancel','lostpointercapture']) {
            canvas.addEventListener(event,e => pointers.delete(e.pointerId));
        }
        canvas.addEventListener('wheel',e => {
            e.preventDefault();
            this.scale(Math.exp(clamp(e.deltaY*(e.deltaMode?16:1),-180,180)*.0015));
        }, {passive:false});
    }

    orbit(x,y) {
        this.yaw += x;
        const min = -Math.asin(Math.min(.999,(this.aim.z-.32)/this.radius));
        this.elevation = clamp(this.elevation+y,min,1.54);
        this.moved = true;
    }

    scale(mult) {
        this.zoom = clamp(this.zoom*mult,.065,2.6);
        this.moved = true;
    }

    render(dt,paused) {
        const { swarm, camera, center, aim } = this;
        // The camera follows the flock's centre. No simulation code reads it.
        center.set(0,0,0);
        for (const {p} of swarm.bodies) center.add(vec.fromArray(p));
        center.multiplyScalar(1/swarm.bodies.length);
        const tracking = this.selected >= 0 && this.follow;
        const k = reduced.matches ? 1 : 1-Math.exp(-dt*(this.moved ? 17 : paused ? 6.5 : 4.5));
        const drift = this.moved || reduced.matches || tracking ? 0 : .09*Math.sin(.17*swarm.time);
        const da = this.yaw + drift - this.az;
        this.az += k*Math.atan2(Math.sin(da),Math.cos(da));
        this.el += k*(this.elevation-this.el);
        if (tracking) vec.fromArray(swarm.bodies[this.selected].p);
        else {
            vec.copy(center);
            if (this.shape === 'heart') vec.z -= .86;
            if (this.shape === 'poop') vec.z += .82;
        }
        aim.lerp(vec,k);
        const shift = this.shift ?? this.preferredShift;
        const shiftX = this.shiftX ?? this.preferredX;
        this.shift = shift+k*(this.preferredShift-shift);
        this.shiftX = shiftX+k*(this.preferredX-shiftX);
        camera.setViewOffset(this.width,this.height,this.shiftX,this.shift,this.width,this.height);
        if (!this.moved && !tracking) {
            const frame = this.fit(aim);
            this.distance += (frame-this.distance)*(paused || frame > this.distance ? k : 1-Math.exp(-dt*1.65));
        }
        const radius = this.zoom * (tracking ? 2.15 : this.distance);
        this.radius += (radius-this.radius)*k;
        const flat = this.radius*Math.cos(this.el);
        camera.position.set(aim.x + flat*Math.sin(this.az),aim.y - flat*Math.cos(this.az),
            Math.max(.26,aim.z + this.radius*Math.sin(this.el)));
        camera.lookAt(aim);
        camera.updateMatrixWorld();
        // A paused swarm can still be inspected and orbited. Once the lens
        // settles, stop drawing both the scene and its reflection.
        const matrix = this.frameMatrix.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
        if (paused && this.previousTime === swarm.time && this.previousSelection === this.selected &&
            matrix.elements.every((v,i) => Math.abs(v-this.previousMatrix.elements[i])<1e-5)) return;
        this.previousTime = swarm.time;
        this.previousSelection = this.selected;
        this.previousMatrix.copy(matrix);
        this.drones.update(swarm,center,this.selected,camera);
        this.lake.render(this.renderer,this.scene,camera,swarm.time);
    }
}
