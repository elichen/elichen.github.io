// The mechanism lives in the x/z plane with a separate height for each
// crossing bar. Positive drawing y points toward negative world z.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Machine, T_SIM, thetaGrid, toWorld } from './mech.js';
import { DrawingBoard } from './board.js';
import { Hardware, illuminate } from './hardware.js';

const W = (x, y, h = 0) => new THREE.Vector3(x, h, -y);
const turn = 2 * Math.PI;

// A flat ribbon along a 2D polyline, lying on the plate at height h. Optional
// per-point alpha makes a fading ink tail.
class Ribbon {
  constructor(maxPoints, color, opacity, h, withAlpha = false) {
    this.max = maxPoints;
    this.h = h;
    this.geo = new THREE.BufferGeometry();
    this.pos = new Float32Array(maxPoints * 2 * 3);
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    if (withAlpha) {
      this.col = new Float32Array(maxPoints * 2 * 4);
      this.geo.setAttribute('color', new THREE.BufferAttribute(this.col, 4));
    }
    const idx = [];
    for (let i = 0; i < maxPoints - 1; i++) {
      const a = 2 * i, b = a + 1, c = a + 2, d = a + 3;
      idx.push(a, c, b, b, c, d);
    }
    this.geo.setIndex(idx);
    this.mat = new THREE.MeshBasicMaterial({
      color: withAlpha ? 0xffffff : color, transparent: true, opacity, depthWrite: false, vertexColors: withAlpha,
      side: THREE.DoubleSide,
    });
    this.color = new THREE.Color(color);
    this.mesh = new THREE.Mesh(this.geo, this.mat);
    this.mesh.renderOrder = 2;
    this.mesh.frustumCulled = false;
    this.set([], 0);
  }

  addDashes() {
    this.distance = new THREE.BufferAttribute(new Float32Array(this.max * 2), 1);
    this.geo.setAttribute('alongPath', this.distance);
    this.period = { value: 0 };
    this.mat.onBeforeCompile = shader => {
      shader.uniforms.period = this.period;
      shader.vertexShader = 'attribute float alongPath; varying float arc;\n' +
        shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n arc = alongPath;');
      shader.fragmentShader = 'varying float arc; uniform float period;\n' +
        shader.fragmentShader.replace('#include <opaque_fragment>', `
          if (period > 0. && fract(arc / period) > .58) discard;
          #include <opaque_fragment>
        `);
    };
  }

  // pts: flat [x0, y0, x1, y1, ...] in drawing coordinates.
  set(pts, width, closed = false, alpha = null) {
    let n = Math.min(pts.length / 2, this.max - (closed ? 1 : 0));
    const P = this.pos;
    const count = closed && n > 2 ? n + 1 : n;
    let distance = 0;
    for (let k = 0; k < count; k++) {
      const i = k % n;
      const ip = closed ? (i - 1 + n) % n : Math.max(0, i - 1);
      const inx = closed ? (i + 1) % n : Math.min(n - 1, i + 1);
      let tx = pts[2 * inx] - pts[2 * ip], ty = pts[2 * inx + 1] - pts[2 * ip + 1];
      const tl = Math.hypot(tx, ty) || 1;
      tx /= tl; ty /= tl;
      const nx = -ty * width / 2, ny = tx * width / 2;
      const x = pts[2 * i], y = pts[2 * i + 1];
      if (this.distance) {
        if (k) distance += Math.hypot(x - pts[ip * 2], y - pts[ip * 2 + 1]);
        this.distance.setX(2 * k, distance);
        this.distance.setX(2 * k + 1, distance);
      }
      P.set([x + nx, this.h, -(y + ny), x - nx, this.h, -(y - ny)], 6 * k);
      if (this.col) {
        const a = alpha ? alpha[i] : 1;
        this.col.set([this.color.r, this.color.g, this.color.b, a, this.color.r, this.color.g, this.color.b, a], 8 * k);
      }
    }
    this.geo.setDrawRange(0, Math.max(0, count - 1) * 6);
    this.geo.attributes.position.needsUpdate = true;
    if (this.distance) this.distance.needsUpdate = true;
    if (this.col) this.geo.attributes.color.needsUpdate = true;
  }
}

// Convex hull of points (for an open belt around two pulleys).
function hull(pts) {
  pts = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of pts.slice().reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

// Closed path of a belt around pulleys c1 (r1) and c2 (r2); crossed for
// pulleys turning in opposite directions.
function beltPath(c1, r1, c2, r2, crossed) {
  const N = 48;
  if (!crossed) {
    const pts = [];
    for (let i = 0; i < N; i++) {
      const a = (2 * Math.PI * i) / N;
      pts.push([c1[0] + r1 * Math.cos(a), c1[1] + r1 * Math.sin(a)]);
      pts.push([c2[0] + r2 * Math.cos(a), c2[1] + r2 * Math.sin(a)]);
    }
    return hull(pts);
  }
  const dx = c2[0] - c1[0], dy = c2[1] - c1[1], d = Math.hypot(dx, dy);
  const base = Math.atan2(dy, dx), th = Math.acos(Math.min(1, (r1 + r2) / d));
  const a1p = base + th, a1m = base - th;           // tangent normals at pulley 1
  const out = [];
  const arc = (c, r, from, to, dir) => {             // dir +1 ccw, -1 cw
    let span = dir > 0 ? to - from : from - to;
    while (span < 0) span += 2 * Math.PI;
    const k = Math.max(2, Math.round((span / (2 * Math.PI)) * N));
    for (let i = 0; i <= k; i++) {
      const a = from + (dir * span * i) / k;
      out.push([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]);
    }
  };
  arc(c1, r1, a1p, a1m, 1);                          // round the far side of pulley 1
  arc(c2, r2, a1m + Math.PI, a1p + Math.PI, -1);     // cross over, round pulley 2
  return out;
}

export class MachineView {
  constructor(canvas, frameArea) {
    this.canvas = canvas;
    this.frameArea = frameArea;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.scene = new THREE.Scene();
    this.sun = illuminate(this.scene, this.renderer);
    this.board = new DrawingBoard(this.renderer, this.scene);
    this.hardware = new Hardware();
    this.machineGroup = new THREE.Group();
    this.scene.add(this.machineGroup);

    this.camera = new THREE.OrthographicCamera(-8, 8, 8, -8, .01, 400);
    this.camera.position.set(0, 10, 5);
    const controls = this.controls = new OrbitControls(this.camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = .12;
    controls.enablePan = false;
    controls.minZoom = .4;
    controls.maxZoom = 5;
    controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
    controls.touches = { ONE: null, TWO: THREE.TOUCH.DOLLY_ROTATE };
    controls.maxPolarAngle = Math.PI * .415;
    controls.addEventListener('start', () => { this.animation = null; this.orbiting = true; });
    controls.addEventListener('end', () => { this.orbiting = false; });
    controls.addEventListener('change', () => {
      this.dirty = true;
      if (this.view === 'plan' && this.orbiting && controls.getPolarAngle() > .01) {
        this.view = 'angle';
        this.onOrbit?.();
      }
    });

    this.ghost = new Ribbon(8192, 0x596475, .85, 0);
    this.ghost.addDashes();
    this.inkFull = new Ribbon(801, 0xf24a31, .80, 0);
    this.ink = new Ribbon(801, 0xe9331e, 1, 0, true);
    this.ghost.mesh.renderOrder = 1;
    this.ink.mesh.renderOrder = 3;
    this.scene.add(this.ghost.mesh, this.inkFull.mesh, this.ink.mesh);
    // A small pointer follows the real pen position in the unobstructed view.
    this.tip = new THREE.Mesh(new THREE.CircleGeometry(1, 48), new THREE.MeshBasicMaterial({ color: 0xe9331e }));
    this.tip.add(new THREE.Mesh(new THREE.RingGeometry(1, 1.32, 48), new THREE.MeshBasicMaterial({ color: 0xfffefb })));
    this.tip.rotation.x = -Math.PI / 2;
    this.tip.visible = false;
    this.scene.add(this.tip);
    this.view = 'angle';
    this.reduced = matchMedia('(prefers-reduced-motion: reduce)');
    this.ghostPts = [];
    this.setHome(4.1);
    const observer = new ResizeObserver(() => this.resize());
    observer.observe(canvas);
    observer.observe(frameArea);
    canvas.addEventListener('webglcontextrestored', () => { this.dirty = this.poseDirty = true; });
  }

  resize() {
    const width = this.canvas.clientWidth, height = this.canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (this.canvas.width !== Math.floor(width * dpr) || this.canvas.height !== Math.floor(height * dpr)) {
      this.renderer.setDrawingBufferSize(width, height, dpr);
    }
    const rect = this.canvas.getBoundingClientRect();
    const space = this.frameArea.getBoundingClientRect();
    const x = space.x + space.width / 2 - rect.x, y = space.y + space.height / 2 - rect.y;
    this.viewport = { width, height, x, y, w: Math.max(1, space.width), h: Math.max(1, space.height) };
    this.project();
    this.updateLines();
    this.poseDirty = true;
  }

  project() {
    const { width, height, x, y, w, h } = this.viewport;
    const { dx, dy, rad } = this.focus;
    const scale = this.units = Math.max(dx / w, dy / h);
    this.board.uniforms.spacing.value = scale * 24;
    const camera = this.camera;
    camera.left = -width * scale / 2;
    camera.right = -camera.left;
    camera.top = height * scale / 2;
    camera.bottom = -camera.top;
    camera.near = rad * .01;
    camera.far = rad * 45;
    camera.setViewOffset(width, height, width / 2 - x, height / 2 - y, width, height);
    this.dirty = true;
  }

  pixelSize() { return this.units / this.camera.zoom; }

  // The camera frames an entire revolution, not just the pose at the time of
  // the switch. Project the sampled joint sweep onto the intended view axes.
  fit(instant = false) {
    if (!this.m || this.sketching) return this.setHome(4.1);
    const { az, el } = this.orientation();
    const c = Math.cos(az), s = Math.sin(az), v = Math.sin(el), h = Math.cos(el);
    let l = Infinity, r = -Infinity, b = Infinity, t = -Infinity;
    const include = (x, y, z) => {
      const u = c * x + s * y, w = (-s * x + c * y) * v + h * z;
      l = Math.min(l, u); r = Math.max(r, u);
      b = Math.min(b, w); t = Math.max(t, w);
    };
    for (let i = 0; i < this.ghostPts.length; i += 2) include(this.ghostPts[i], this.ghostPts[i + 1], 0);
    const T = this.curve.length / 2;
    const trace = this.view === 'trace';
    for (let j = trace ? this.m.tracer : 0; j < this.m.n; j++) {
      for (let i = 0; i < T; i++) {
        const k = 2 * (j * T + i);
        const x = this.sweep[k], y = this.sweep[k + 1];
        include(x, y, 0);
        if (!trace) include(x, y, this.heights[j]);
      }
    }
    const u = (l + r) / 2, w = (b + t) / (2 * v);
    const padding = trace ? .18 * Math.max(r - l, t - b) : 2.6 * this.barW;
    this.aim({
      cx: c * u - s * w, cy: s * u + c * w,
      dx: r - l + padding, dy: t - b + padding,
      rad: Math.max(r - l, t - b) * .75 + padding,
    }, instant);
  }

  orientation() {
    return this.view !== 'angle'
      ? { az: 0, el: Math.PI / 2 - .0001 }
      : { az: -Math.PI / 20, el: Math.PI * .345 };
  }

  settleCamera() {
    this.animation = null;
    this.controls.enableDamping = false;
    this.controls.update();
    this.controls.enableDamping = true;
  }

  aim(focus, instant) {
    const { cx, cy, rad } = focus;
    const { az, el } = this.orientation();
    const { controls, camera, sun } = this;
    const target = W(cx, cy);
    const position = new THREE.Vector3().setFromSphericalCoords(rad * 8, Math.PI / 2 - el, az).add(target);
    this.settleCamera();
    if (!instant && !this.reduced.matches && this.focus) {
      this.animation = {
        elapsed: 0, from: camera.position.clone(), center: controls.target.clone(),
        zoom: camera.zoom, focus: this.focus, target, position, next: focus,
      };
    } else {
      this.focus = focus;
      controls.target.copy(target);
      camera.position.copy(position);
      camera.zoom = 1;
      this.resize();
      controls.update();
      camera.updateMatrixWorld();
    }
    sun.position.set(cx - rad * 1.9, 4 * rad, -cy - rad * 2.5);
    sun.target.position.copy(target);
    const shadow = sun.shadow.camera;
    shadow.left = shadow.bottom = -rad * 1.15;
    shadow.top = shadow.right = -shadow.left;
    shadow.near = .01 * rad;
    shadow.far = 9 * rad;
    shadow.updateProjectionMatrix();
    sun.shadow.normalBias = rad * .0018;
    this.board.frame(cx, cy, rad, this.target?.scale || rad / 2);
    this.poseDirty = true;
  }

  setHome(rad) { this.aim({ cx: 0, cy: 0, rad, dx: 2 * rad, dy: 2 * rad }, true); }
  setView(view) {
    this.view = view;
    this.controls.enableRotate = view !== 'trace';
    this.machineGroup.visible = view !== 'trace' && !this.sketching;
    this.tip.visible = view === 'trace' && !!this.m && !this.sketching;
    this.fit();
  }

  zoomBy(factor) {
    this.animation = null;
    this.camera.zoom = THREE.MathUtils.clamp(this.camera.zoom * factor, this.controls.minZoom, this.controls.maxZoom);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  pick(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(2 * (clientX - rect.left) / rect.width - 1, 1 - 2 * (clientY - rect.top) / rect.height);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const hit = ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), new THREE.Vector3());
    return hit ? [hit.x, -hit.z] : null;
  }

  setGhost(pts, closed) {
    this.ghostPts = pts;
    this.closed = closed;
    this.updateLines();
  }

  updateLines() {
    const scale = this.m && !this.sketching ? this.target.scale : this.units * 80;
    this.ghost.set(this.ghostPts, this.units * (this.sketching ? 3.5 : 2.2), this.closed);
    this.ghost.period.value = this.sketching ? 0 : this.units * 12;
    if (this.curve) {
      this.inkWidth = THREE.MathUtils.clamp(scale * .043, this.units * 3.6, this.units * 5.4);
      this.inkFull.set(this.curve, this.inkWidth, true);
      this.tip.scale.setScalar(this.units * 7);
      this.poseDirty = true;
    }
    this.dirty = true;
  }

  setLayers(ink, drawing, sketching = false) {
    this.machineGroup.visible = !sketching && this.view !== 'trace';
    this.tip.visible = !sketching && !!this.m && this.view === 'trace';
    this.sketching = sketching;
    this.ghost.mesh.visible = drawing;
    this.inkFull.mesh.visible = this.ink.mesh.visible = ink;
    this.updateLines();
    this.poseDirty = true;
  }

  clearMachine() {
    this.animation = null;
    this.tip.visible = false;
    for (const b of this.barMeshes || []) b.body.geometry.dispose();
    for (const d of this.drives || []) d.belt.geometry.dispose();
    this.machineGroup.clear();
    this.barMeshes = this.drives = null;
    this.m = this.curve = null;
    this.inkFull.set([], 0);
    this.ink.set([], 0);
    this.poseDirty = true;
  }

  setMachine(spec, P, placement, target) {
    this.clearMachine();
    const m = this.m = new Machine(spec);
    this.tip.visible = this.view === 'trace';
    this.P = Float64Array.from(P);
    this.placement = placement;
    this.target = target;
    this.buf = new Float64Array(m.n * 2);
    this.theta1 = new Float64Array(1);
    this.updateCurve();

    const hardware = this.hardware, group = this.machineGroup;
    const w = this.barW = THREE.MathUtils.clamp(this.sweepSize * .034, target.scale * .085, target.scale * .20);
    const layer = this.assignLevels();
    const levelY = i => (1.15 + (m.cranks.length - 1) * .55 + i * .53) * w;
    const low = new Array(m.n).fill(Infinity), high = new Array(m.n).fill(-Infinity);
    this.barMeshes = m.bars.map(([a, b], index) => {
      const y = levelY(layer[index]);
      for (const j of [a, b]) {
        low[j] = Math.min(low[j], y - .175 * w);
        high[j] = Math.max(high[j], y + .175 * w);
      }
      return { a, b, y, body: hardware.bar(group, m.kind[b] === 1, y) };
    });
    this.resizeBars();
    this.heights = high.map(h => Number.isFinite(h) ? h + .8 * w : 0);
    this.pins = [];
    for (let j = 0; j < m.n; j++) {
      if (!Number.isFinite(high[j])) continue;
      const fixed = m.kind[j] === 0;
      const pin = hardware.joint(group, j, w, fixed ? 0 : low[j], high[j], fixed, j === m.tracer);
      this.pins.push({ j, pin });
    }
    const pivot = m.a[m.cranks[0]];
    this.motor = { pivot, housing: hardware.disc(group, 2.42 * w, .35 * w, .18 * w, hardware.graphite) };
    this.drives = m.cranks.slice(1).map((c, i) => {
      const gear = m.gear[c];
      const r1 = 1.2 * w, r2 = r1 / Math.abs(gear);
      const y = w * (.65 + i * .56);
      const p1 = hardware.pulley(group, r1, .41 * w, y);
      const p2 = hardware.pulley(group, r2, .41 * w, y);
      const belt = hardware.part(group, new THREE.BufferGeometry(), hardware.rubber);
      return { c, g: gear, r1, r2, y, p1, p2, belt, h: .30 * w };
    });
  }

  // Levels for bars: bars that share a joint, or cross at some crank angle,
  // must sit at different heights. Greedy colouring, cranks first.
  assignLevels() {
    const m = this.m, T = this.curve.length / 2, buf = this.sweep;
    const at = (j, t) => [buf[2 * (j * T + t)], buf[2 * (j * T + t) + 1]];
    const inter = (p1, p2, p3, p4) => {
      const d = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      return d(p1, p2, p3) * d(p1, p2, p4) < 0 && d(p3, p4, p1) * d(p3, p4, p2) < 0;
    };
    const B = m.bars, conflict = B.map(() => new Set());
    for (let i = 0; i < B.length; i++) {
      for (let k = i + 1; k < B.length; k++) {
        const [a1, a2] = B[i], [b1, b2] = B[k];
        let c = a1 === b1 || a1 === b2 || a2 === b1 || a2 === b2;
        for (let t = 0; t < T && !c; t++) c = inter(at(a1, t), at(a2, t), at(b1, t), at(b2, t));
        if (c) { conflict[i].add(k); conflict[k].add(i); }
      }
    }
    const level = new Array(B.length).fill(-1);
    for (let i = 0; i < B.length; i++) {
      const used = new Set([...conflict[i]].map((k) => level[k]));
      let L = 0;
      while (used.has(L)) L++;
      level[i] = L;
    }
    return level;
  }

  resizeBars() {
    // Use the placed joints so the bars pick up the solver's full similarity
    // transform, including the scale of the complex alignment coefficient.
    const stride = this.curve.length, points = this.sweep;
    for (const { a, b, body } of this.barMeshes) {
      const i = a * stride, j = b * stride;
      const length = Math.hypot(points[i] - points[j], points[i + 1] - points[j + 1]);
      this.hardware.resizeBar(body, length, this.barW);
    }
  }

  updateDesign(P, placement) {
    this.P.set(P);
    this.placement = placement;
    this.updateCurve();
    this.resizeBars();
    for (const d of this.drives) d.key = null;
  }

  updateCurve() {
    const m = this.m;
    // A search candidate is validated at T_SIM samples. Prefer a smoother
    // trace, but never show a partially solved sweep at a near-locking angle.
    let T = 2 * T_SIM;
    let buf = new Float64Array(m.n * T * 2);
    if (m.simulate(this.P, thetaGrid(T), buf) < 0) {
      T = T_SIM;
      buf = buf.subarray(0, m.n * T * 2);
      m.simulate(this.P, thetaGrid(T), buf);
    }
    this.sweep = buf;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < buf.length; i += 2) {
      const [x, y] = toWorld(this.placement, this.target, buf[i], buf[i + 1]);
      buf[i] = x; buf[i + 1] = y;
      x0 = Math.min(x, x0); x1 = Math.max(x, x1);
      y0 = Math.min(y, y0); y1 = Math.max(y, y1);
    }
    this.sweepSize = Math.max(x1 - x0, y1 - y0);
    this.curve = buf.subarray(2 * m.tracer * T);
    this.tail = new Float64Array(2 * (T + 1));
    this.fade = Float32Array.from({ length: T + 1 }, (_, k) => (k / T) ** 1.5);
    this.updateLines();
    this.poseDirty = true;
  }

  frame(theta, dt = 1 / 60) {
    if (this.animation) {
      const a = this.animation;
      a.elapsed += dt;
      const t = 1 - (1 - Math.min(1, a.elapsed / .34)) ** 3;
      this.controls.target.lerpVectors(a.center, a.target, t);
      this.camera.position.lerpVectors(a.from, a.position, t);
      this.camera.zoom = THREE.MathUtils.lerp(a.zoom, 1, t);
      this.focus = { ...a.next };
      for (const key of ['dx', 'dy', 'rad']) this.focus[key] = THREE.MathUtils.lerp(a.focus[key], a.next[key], t);
      this.project();
      this.updateLines();
      if (t === 1) this.animation = null;
    }
    this.controls.update();
    if (this.m && !this.sketching && (this.poseDirty || theta !== this.lastTheta)) {
      this.theta1[0] = theta;
      if (this.m.simulate(this.P, this.theta1, this.buf) >= 0) this.pose(theta);
      this.lastTheta = theta;
      this.poseDirty = true;
    }
    if (!this.dirty && !this.poseDirty) return;
    if (this.poseDirty) {
      const hardware = !!this.m && this.machineGroup.visible;
      this.board.shade(hardware);
      this.renderer.shadowMap.needsUpdate = hardware;
    }
    this.renderer.render(this.scene, this.camera);
    this.poseDirty = this.dirty = false;
  }

  pose(theta) {
    const { m, buf } = this;
    const joints = [];
    for (let i = 0; i < m.n; i++) joints.push(toWorld(this.placement, this.target, buf[2 * i], buf[2 * i + 1]));
    const [x, y] = joints[m.tracer];
    this.tip.position.set(x, this.units, -y);
    // The moving end of the red trace sits exactly beneath the stylus.
    const n = this.curve.length / 2;
    const k = Math.floor(theta / turn * n) % n;
    this.tail.set(this.curve.subarray(k * 2));
    this.tail.set(this.curve.subarray(0, k * 2), 2 * (n - k));
    this.tail.set(joints[m.tracer], 2 * n);
    this.ink.set(this.tail, this.inkWidth * 1.17, false, this.fade);
    if (!this.machineGroup.visible) return;
    const angle = (a, b) => Math.atan2(joints[b][1] - joints[a][1], joints[b][0] - joints[a][0]);
    for (const bar of this.barMeshes) {
      const [x, y] = joints[bar.a];
      bar.body.position.set(x, bar.y, -y);
      bar.body.rotation.y = angle(bar.a, bar.b);
    }
    for (const { j, pin } of this.pins) pin.position.set(joints[j][0], 0, -joints[j][1]);
    const { pivot, housing } = this.motor;
    const [mx, my] = joints[pivot];
    housing.position.set(mx, housing.position.y, -my);
    for (const drive of this.drives) {
      const other = m.a[drive.c];
      const [x, y] = joints[other];
      drive.p1.position.set(mx, drive.y, -my);
      drive.p2.position.set(x, drive.y, -y);
      drive.p1.rotation.y = angle(pivot, m.cranks[0]);
      drive.p2.rotation.y = angle(other, drive.c);
      if (!drive.key) {
        this.buildBelt(drive, joints[pivot], joints[other]);
        drive.key = true;
      }
    }
  }

  buildBelt(d, c1, c2) {
    // Give the belt an actual section so it also reads from above.
    const half = .055 * this.barW;
    const path = beltPath(c1, d.r1 + half, c2, d.r2 + half, d.g < 0);
    const n = path.length, pos = new Float32Array(n * 4 * 3), idx = [];
    const normal = path.map(([x, y], i) => {
      const [u, v] = path[(i + 1) % n];
      return new THREE.Vector2(y - v, u - x).normalize();
    });
    path.forEach(([x, y], i) => {
      const offset = normal[i].clone().add(normal[(i + n - 1) % n]).setLength(half);
      const a = 4 * i, b = 4 * ((i + 1) % n);
      for (let j = 0; j < 4; j++) {
        const side = j < 2 ? 1 : -1;
        const h = j === 1 || j === 2 ? d.h / 2 : -d.h / 2;
        pos.set([x + offset.x * side, d.y + h, -y - offset.y * side], 3 * (a + j));
        const k = (j + 1) % 4;
        idx.push(a + j, b + j, a + k, a + k, b + j, b + k);
      }
    });
    d.belt.geometry.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    d.belt.geometry = g;
  }
}
