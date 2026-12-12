// Impact — interactive 3D acoustic bench
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { lightStudio, studioMaterials, roundedBox, displayGeometry, contactShadows } from './studio.js';

// Convert MuJoCo Z-up coordinates (x, y, z) -> Three.js Y-up (x, z, -y)
export function mjPosToThree(x, y, z, out = new THREE.Vector3()) {
  return out.set(x, z, -y);
}
export function threePosToMj(v) {
  return [v.x, -v.z, v.y];
}
export function mjQuatToThree(w, x, y, z, out = new THREE.Quaternion()) {
  // q_three = R_x(-pi/2) * q_mj * R_x(+pi/2) => (x, z, -y, w)
  return out.set(x, z, -y, w);
}

// Build a Three.js BufferGeometry (already rotated into Three.js Y-up from Z-up FEM coords)
function buildFemGeometry(posZup, tris, vmat = null) {
  const N = posZup.length / 3;
  const pos = new Float32Array(N * 3);
  const uvs = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    const x = posZup[3 * i], y = posZup[3 * i + 1], z = posZup[3 * i + 2];
    pos[3 * i] = x;
    pos[3 * i + 1] = z;
    pos[3 * i + 2] = -y;
    // Cylindrical/planar UV projection for woodgrain & brushed metal
    uvs[2 * i] = x * 5.0 + 0.5;
    uvs[2 * i + 1] = (z + y * 0.5) * 5.0 + 0.5;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));

  if (vmat && vmat.some((v) => v > 0)) {
    // Partition triangles into 2 material groups (for composite wood+steel / glass+brass!)
    const g0 = [], g1 = [];
    for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t], b = tris[t + 1], c = tris[t + 2];
      const m = (vmat[a] + vmat[b] + vmat[c]) >= 2 ? 1 : 0;
      if (m === 0) g0.push(a, b, c);
      else g1.push(a, b, c);
    }
    const idx = new Uint32Array(g0.length + g1.length);
    idx.set(g0, 0);
    idx.set(g1, g0.length);
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.addGroup(0, g0.length, 0);
    geo.addGroup(g0.length, g1.length, 1);
  } else {
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(tris), 1));
  }
  geo.computeVertexNormals();
  return geo;
}

export class StudioRenderer {
  constructor(canvas, frame) {
    this.canvas = canvas;
    this.frame = frame;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1;

    this.scene = new THREE.Scene();
    lightStudio(this.scene, this.renderer);
    this.camera = new THREE.PerspectiveCamera(24, 1, 0.02, 20);
    this.camera.position.set(0, 0.5, 1.3);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, 0.048, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 0.22;
    this.controls.maxDistance = 2.1;
    this.controls.enablePan = false;
    this.controls.touches = { ONE: null, TWO: THREE.TOUCH.DOLLY_ROTATE };
    this.controls.maxPolarAngle = Math.PI * 0.485;
    // Reserve left-click and one-finger drag for playing the bench.
    this.controls.mouseButtons = {
      LEFT: null,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.ROTATE,
    };
    this.controls.update();
    this.controls.addEventListener('change', () => { this.viewChanged = true; });
    this.poseChanged = true;
    this.viewChanged = true;

    this.mats = studioMaterials();
    for (const mat of Object.values(this.mats)) mat.envMap = this.scene.environment;
    this.drawShadows = contactShadows(this.renderer, this.scene, this.mats);

    this.tableMesh = new THREE.Mesh(
      roundedBox(0.56, 0.032, 0.44, 0.004),
      this.mats.table_oak
    );
    this.tableMesh.position.set(0, -0.016, 0);
    this.tableMesh.receiveShadow = true;
    this.tableMesh.castShadow = true;
    this.tableMesh.userData = { isTable: true, key: 'table_oak' };
    this.scene.add(this.tableMesh);

    // Dynamic object groups
    this.bodyMeshes = new Map();
    this.shardMeshes = [];
    this.showHeatmap = false;
    this.modesChanging = false;
    this.reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

    // Contact marker
    this.ripple = new THREE.Mesh(
      new THREE.RingGeometry(0.0068, 0.008, 64),
      new THREE.MeshBasicMaterial({ color: 0xff6734, toneMapped: false, transparent: true, opacity: 0, side: THREE.DoubleSide, depthTest: false })
    );
    this.ripple.renderOrder = 10;
    this.scene.add(this.ripple);
    this.rippleAge = 10;

    // Raycaster
    this.raycaster = new THREE.Raycaster();
    this.posePosition = new THREE.Vector3();
    this.poseRotation = new THREE.Quaternion();
    canvas.addEventListener('webglcontextrestored', () => { this.poseChanged = true; });
    this.resize();
    const resize = new ResizeObserver(() => this.resize());
    resize.observe(canvas);
    resize.observe(frame);
  }

  resetView(sceneKey) {
    // Look into bowls from above so the marbles remain visible after landing.
    const angles = {
      showcase: [22, -16],
      composites: [28, -14],
      bowl_pour: [52, -12],
      oak_bowl: [49, -14],
    };
    const [elevation, azimuth] = angles[sceneKey];
    const radians = THREE.MathUtils.degToRad;
    this.controls.enableDamping = false;
    this.controls.update(); // flush any residual orbit motion
    this.controls.enableDamping = true;
    this.camera.position.setFromSphericalCoords(1.4, radians(90 - elevation), radians(azimuth))
      .add(this.controls.target);
    this.controls.update();
    this.camera.updateMatrixWorld();

    // Fit the resting composition once. Flying objects should never move
    // the camera, and a resize should preserve the user's orbit and zoom.
    this.bounds = new THREE.Box2();
    const include = mesh => {
      const box = new THREE.Box3().setFromObject(mesh);
      for (const x of [box.min.x, box.max.x]) {
        for (const y of [box.min.y, box.max.y]) {
          for (const z of [box.min.z, box.max.z]) {
            const p = new THREE.Vector3(x, y, z).applyMatrix4(this.camera.matrixWorldInverse);
            this.bounds.expandByPoint(new THREE.Vector2(-p.x / p.z, -p.y / p.z));
          }
        }
      }
    };
    include(this.tableMesh);
    for (const rec of this.bodyMeshes.values()) {
      rec.modeAmp = 0;
      rec.activeMode = 0;
      if (rec.mesh.visible && rec.objData.n_modes) include(rec.mesh);
    }
    this.modesChanging = this.showHeatmap;
    this.rippleAge = 10;
    this.resize();
  }

  setTableMaterial(tableKey) {
    this.viewChanged = true;
    this.tableMesh.material = this.mats[tableKey] || this.mats.table_oak;
    this.tableMesh.userData.key = tableKey;
  }

  materialForObject(objKey) {
    if (objKey === 'wine_glass') return this.mats.glass;
    if (objKey === 'glass_marble') return this.mats.glass_marble;
    if (objKey === 'ceramic_bowl') return this.mats.ceramic;
    if (objKey === 'brass_bell') return this.mats.brass;
    if (objKey === 'steel_ball') return this.mats.steel;
    if (objKey === 'oak_block' || objKey === 'oak_bowl') return this.mats.oak;
    if (objKey === 'composite_hammer') return [this.mats.oak, this.mats.steel];
    if (objKey === 'composite_goblet') return [this.mats.brass, this.mats.glass];
    return this.mats.ceramic;
  }

  clearBodies() {
    for (const rec of this.bodyMeshes.values()) {
      this.scene.remove(rec.mesh);
      rec.femGeo.dispose();
      if (rec.surface !== rec.femGeo) rec.surface.dispose();
    }
    this.bodyMeshes.clear();
    for (const m of this.shardMeshes) {
      this.scene.remove(m);
      m.geometry.dispose();
    }
    this.shardMeshes = [];
  }

  registerBody(bodyName, objKey, objData) {
    const geo = buildFemGeometry(objData._meshPos, objData._meshTris, objData._meshVmat);
    const mat = this.materialForObject(objKey);
    const surface = displayGeometry(objData, objKey) || geo;
    const mesh = new THREE.Mesh(surface, mat);
    mesh.layers.enable(1);
    mesh.castShadow = mat !== this.mats.glass;
    mesh.receiveShadow = true;
    mesh.userData = { bodyName, objKey, isTable: false };
    this.scene.add(mesh);
    this.bodyMeshes.set(bodyName, {
      mesh,
      origMat: mat,
      surface,
      femGeo: geo,
      objKey,
      objData,
      basePos: Float32Array.from(geo.attributes.position.array),
      activeMode: 0,
      modeAmp: 0,
      lastVisMode: -1,
      t0: 0,
    });
    return mesh;
  }

  registerShards(shardsData) {
    this.shardMeshes = [];
    for (let i = 0; i < shardsData.length; i++) {
      const sh = shardsData[i];
      const geo = buildFemGeometry(sh._meshPos, sh._meshTris);
      const mesh = new THREE.Mesh(geo, this.mats.glass);
      mesh.layers.enable(1);
      mesh.receiveShadow = false;
      mesh.visible = false;
      mesh.userData = { bodyName: `shard_${i}`, shardIdx: i, isShard: true };
      this.scene.add(mesh);
      this.shardMeshes.push(mesh);
    }
  }

  setPose(body, pose) {
    const mesh = body.isShard ? this.shardMeshes[body.shardIdx] : this.bodyMeshes.get(body.name)?.mesh;
    if (!mesh) return;
    const visible = Boolean(pose);
    if (mesh.visible !== visible) this.poseChanged = true;
    mesh.visible = visible;
    if (!visible) return;

    // Ignore sub-pixel solver jitter. Compare to the last displayed pose so
    // slow movement will still accumulate and trigger a frame.
    const p = mjPosToThree(...pose.pos, this.posePosition);
    const q = mjQuatToThree(...pose.quat, this.poseRotation);
    if (mesh.position.distanceToSquared(p) < 1e-10 && 1 - Math.abs(mesh.quaternion.dot(q)) < 1e-9) return;
    mesh.position.copy(p);
    mesh.quaternion.copy(q);
    this.poseChanged = true;
  }

  triggerRipple(worldPosThree, worldNormalThree) {
    this.ripple.position.copy(worldPosThree).addScaledVector(worldNormalThree, 0.002);
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), worldNormalThree);
    this.ripple.quaternion.copy(q);
    this.rippleAge = 0;
  }

  exciteModeVisual(bodyName, modeIdx, strength = 1.0) {
    const rec = this.bodyMeshes.get(bodyName);
    if (!rec?.objData.n_modes) return;
    rec.activeMode = Math.min(7, Math.max(0, modeIdx));
    rec.modeAmp = Math.min(1.0, strength);
    rec.t0 = performance.now() / 1000;
    this.modesChanging = this.showHeatmap;
  }

  setShowHeatmap(on) {
    this.showHeatmap = on;
    this.modesChanging = on;
    this.poseChanged = true;
    for (const rec of this.bodyMeshes.values()) {
      const geo = rec.femGeo;
      if (!rec.objData.n_modes) continue;
      rec.mesh.geometry = on ? geo : rec.surface;
      if (on) {
        if (!geo.attributes.color) {
          const n = geo.attributes.position.count;
          const cols = new Float32Array(n * 3);
          geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
        }
        rec.mesh.material = this.mats.heatmap;
      } else {
        rec.mesh.material = rec.origMat;
        // Restore undeformed vertex positions
        geo.attributes.position.array.set(rec.basePos);
        geo.attributes.position.needsUpdate = true;
      }
    }
  }

  pick(clientX, clientY, includeTable = true) {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const targets = [];
    for (const rec of this.bodyMeshes.values()) {
      if (rec.mesh.visible) targets.push(rec.mesh);
    }
    if (includeTable) targets.push(this.tableMesh);
    return this._hit(targets);
  }

  targetBody(name) {
    const rec = this.bodyMeshes.get(name);
    if (!rec?.mesh.visible) return null;
    const geo = rec.mesh.geometry;
    if (!geo.boundingBox) geo.computeBoundingBox();
    const p = geo.boundingBox.getCenter(new THREE.Vector3());
    p.y += (geo.boundingBox.max.y - p.y) * 0.5;
    const world = rec.mesh.localToWorld(p);
    this.raycaster.set(this.camera.position, world.sub(this.camera.position).normalize());
    return this._hit([rec.mesh]);
  }

  _hit(targets) {
    const hits = this.raycaster.intersectObjects(targets, false);
    if (!hits.length) return null;
    const h = hits[0];
    const normalWorld = h.face
      ? h.face.normal.clone().transformDirection(h.object.matrixWorld).normalize()
      : new THREE.Vector3(0, 1, 0);
    // Compute local hit position & normal in MuJoCo Z-up coordinates!
    const localThree = h.object.worldToLocal(h.point.clone());
    const localNormThree = h.face ? h.face.normal.clone().normalize() : new THREE.Vector3(0, 1, 0);
    return {
      mesh: h.object,
      userData: h.object.userData,
      pointWorld: h.point,
      normalWorld,
      localPosMj: threePosToMj(localThree),
      localNormMj: threePosToMj(localNormThree),
      pan: Math.max(-1, Math.min(1, h.point.x * 2.4)),
    };
  }

  // Intersect pointer ray with horizontal plane at y = worldY
  pickHorizontalPlane(clientX, clientY, worldY) {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const p = new THREE.Vector3();
    return this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -worldY), p) ? p : null;
  }

  getListenerDirMj() {
    const p = this.camera.position.clone().sub(this.controls.target).normalize();
    return threePosToMj(p);
  }

  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (this.canvas.width !== Math.floor(w * ratio) || this.canvas.height !== Math.floor(h * ratio) ||
        this.renderer.getPixelRatio() !== ratio) {
      this.renderer.setDrawingBufferSize(w, h, ratio);
    }
    if (!this.bounds) return;
    this.viewChanged = true;
    const rect = this.frame.getBoundingClientRect();
    const size = this.bounds.getSize(new THREE.Vector2());
    const center = this.bounds.getCenter(new THREE.Vector2());
    const scale = Math.min(rect.width / size.x, rect.height / size.y);
    if (scale <= 0) return;
    this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / (2 * scale)));
    this.camera.setViewOffset(w, h,
      (w - rect.width) / 2 - rect.left + center.x * scale,
      (h - rect.height) / 2 - rect.top - center.y * scale, w, h);
  }

  render(dt) {
    this.controls.update();
    if (!this.viewChanged && !this.poseChanged && !this.modesChanging && this.rippleAge >= 0.36) return;

    // Animate contact ripple
    if (this.rippleAge < 0.36) {
      this.rippleAge += dt;
      const u = Math.min(1, this.rippleAge / 0.36);
      this.ripple.scale.setScalar(this.reducedMotion.matches ? 1.4 : 1 + 2.4 * u * (2 - u));
      this.ripple.material.opacity = 1 - u;
    } else {
      this.ripple.material.opacity = 0;
    }

    // Animate 3D FEM eigenmode heatmap & micro-displacement when active
    if (this.modesChanging) {
      this.modesChanging = false;
      this.poseChanged = true;
      const now = performance.now() / 1000;
      for (const rec of this.bodyMeshes.values()) {
        if (!rec.mesh.visible || !rec.objData.n_modes) continue;
        rec.modeAmp *= Math.exp(-dt * 1.6);
        if (rec.modeAmp < 0.002) rec.modeAmp = 0;
        else this.modesChanging = true;
        const vis = rec.objData._visModes; // Float32Array(Ns * visK * 3)
        const geo = rec.mesh.geometry;
        const pos = geo.attributes.position.array;
        const col = geo.attributes.color.array;
        const base = rec.basePos;
        const N = geo.attributes.position.count;
        const visK = rec.objData.vis_modes.shape[1];
        const mk = Math.min(visK - 1, rec.activeMode);
        const osc = this.reducedMotion.matches ? 0 : Math.sin((now - rec.t0) * 22.0) * rec.modeAmp;
        // The displacement field stays constant until another mode is excited.
        if (mk !== rec.lastVisMode) {
          rec.lastVisMode = mk;
          rec.maxU = 1e-6;
          rec.displacement ??= new Float32Array(N);
          for (let i = 0; i < N; i++) {
            const b = (i * visK + mk) * 3;
            rec.displacement[i] = Math.hypot(vis[b], vis[b + 1], vis[b + 2]);
            rec.maxU = Math.max(rec.maxU, rec.displacement[i]);
          }
        }
        const dispScale = 0.0045 / rec.maxU;
        for (let i = 0; i < N; i++) {
          const b = (i * visK + mk) * 3;
          const ux = vis[b], uy = vis[b + 1], uz = vis[b + 2];
          pos[3 * i] = base[3 * i] + ux * osc * dispScale;
          pos[3 * i + 1] = base[3 * i + 1] + uz * osc * dispScale;
          pos[3 * i + 2] = base[3 * i + 2] - uy * osc * dispScale;
          // Keep nodes cool grey and highlight the strongest motion in orange.
          const u = Math.min(1, rec.displacement[i] / rec.maxU * (0.16 + 1.3 * rec.modeAmp));
          col[3 * i] = 0.085 + 0.915 * u * u;
          col[3 * i + 1] = 0.106 - 0.025 * u;
          col[3 * i + 2] = 0.14 - 0.132 * u;
        }
        geo.attributes.position.needsUpdate = true;
        geo.attributes.color.needsUpdate = true;
      }
    }

    if (this.poseChanged) {
      this.drawShadows();
      this.renderer.shadowMap.needsUpdate = true;
    }
    this.renderer.render(this.scene, this.camera);
    this.poseChanged = false;
    this.viewChanged = false;
  }
}
