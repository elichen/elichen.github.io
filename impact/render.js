// Impact — Three.js PBR Light-Studio Renderer (Teenage Engineering aesthetic)
//
// Bright #f5f5f5 cyclorama sweep, RoomEnvironment studio softbox reflections,
// physical refractive crystal glass, brushed brass & forged steel, glazed
// stoneware ceramic, procedural white oak grain & honed Carrara marble,
// composite multi-material sub-meshes, 22 Voronoi glass shards, and optional
// live 3D FEM eigenmode heatmap overlay.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// ---- Procedural PBR textures (zero external image assets) ----

function makeWoodTexture(seed = 1, dark = false) {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(512, 512);
  const d = img.data;
  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      const u = x / 512, v = y / 512;
      // Subtle quarter-sawn straight grain with fine wood pores
      const warp = Math.sin(u * 4.5 + seed) * 0.045 + Math.sin(u * 11 + v * 2.5) * 0.018;
      const ring = Math.sin((v * 22 + warp * 10) * Math.PI);
      const fine = Math.sin((v * 165 + u * 6) * Math.PI) * 0.14;
      const t = Math.max(0, Math.min(1, 0.52 + 0.30 * ring + fine));
      const idx = (y * 512 + x) * 4;
      if (dark) {
        // Rich oiled smoked oak / walnut for movable wood objects & hammer handle
        d[idx] = Math.round(112 + t * 52);
        d[idx + 1] = Math.round(74 + t * 38);
        d[idx + 2] = Math.round(44 + t * 24);
      } else {
        // Pale Scandinavian ash/oak workbench
        d[idx] = Math.round(202 + t * 30);
        d[idx + 1] = Math.round(176 + t * 28);
        d[idx + 2] = Math.round(142 + t * 26);
      }
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function makeMarbleTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(512, 512);
  const d = img.data;
  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      const u = x / 512, v = y / 512;
      const n1 = Math.sin(u * 9 + v * 11 + Math.sin(u * 17 - v * 13) * 1.4);
      const n2 = Math.sin(u * 23 - v * 19 + n1 * 2.1);
      const vein = Math.pow(Math.abs(Math.sin((u * 4.5 + v * 3.2 + n1 * 0.35 + n2 * 0.12) * Math.PI)), 0.22);
      const lum = Math.round(212 + vein * 34);
      const idx = (y * 512 + x) * 4;
      d[idx] = lum;
      d[idx + 1] = lum - 1;
      d[idx + 2] = lum + 2;
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function makeBrushedTexture() {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 256;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(256, 256);
  const d = img.data;
  let s = 1337;
  for (let y = 0; y < 256; y++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const rowBase = 115 + ((s >>> 24) & 63);
    for (let x = 0; x < 256; x++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const v = Math.min(255, Math.max(0, rowBase + (((s >>> 24) & 31) - 16)));
      const idx = (y * 256 + x) * 4;
      d[idx] = d[idx + 1] = d[idx + 2] = v;
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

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
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf5f5f5);

    // Soft studio softbox environment reflections (critical for glass & brushed metal!)
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRT = pmrem.fromScene(new RoomEnvironment(), 0.035);
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = 0.92;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(34, 1, 0.02, 20);
    this.camera.position.set(0.0, 0.34, 0.62);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, 0.08, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 0.22;
    this.controls.maxDistance = 1.45;
    this.controls.maxPolarAngle = Math.PI * 0.485;
    // Reserve left-click/drag for acoustic interaction; right/middle-drag orbits!
    this.controls.mouseButtons = {
      LEFT: null,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.ROTATE,
    };
    this.controls.update();

    // Studio key + fill + rim lighting
    const hemi = new THREE.HemisphereLight(0xffffff, 0xe2e2e0, 0.55);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfffcf5, 1.55);
    key.position.set(0.7, 1.45, 0.85);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.2;
    key.shadow.camera.far = 4.0;
    const d = 0.48;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0004;
    key.shadow.radius = 3.2;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xeef5ff, 0.65);
    rim.position.set(-0.9, 0.7, -0.75);
    this.scene.add(rim);

    // Seamless cyclorama floor shadow catcher underneath tabletop
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 8),
      new THREE.ShadowMaterial({ opacity: 0.14 })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.033;
    floor.receiveShadow = true;
    this.scene.add(floor);

    // Shared PBR material library
    this.woodTex = makeWoodTexture(2, false);
    this.darkWoodTex = makeWoodTexture(7, true);
    this.marbleTex = makeMarbleTexture();
    this.brushedTex = makeBrushedTexture();
    this.mats = this._buildMaterials();

    // Tabletop mesh
    this.tableMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.56, 0.032, 0.44),
      this.mats.table_oak
    );
    this.tableMesh.position.set(0, -0.016, 0);
    this.tableMesh.receiveShadow = true;
    this.tableMesh.castShadow = true;
    this.tableMesh.userData = { isTable: true, key: 'table_oak' };
    this.scene.add(this.tableMesh);

    // Subtle tabletop bevel rim hairline
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.5606, 0.0326, 0.4406)),
      new THREE.LineBasicMaterial({ color: 0x0f0e12, transparent: true, opacity: 0.12 })
    );
    this.tableMesh.add(edges);

    // Dynamic object groups
    this.bodyMeshes = new Map(); // name -> { mesh, objKey, basePos, visModes, activeMode, modeAmp, modePhase }
    this.shardMeshes = [];
    this.showHeatmap = false;

    // Contact ripple ring (TE orange #f05a24)
    this.ripple = new THREE.Mesh(
      new THREE.RingGeometry(0.004, 0.008, 32),
      new THREE.MeshBasicMaterial({ color: 0xf05a24, transparent: true, opacity: 0, side: THREE.DoubleSide, depthTest: false })
    );
    this.ripple.renderOrder = 10;
    this.scene.add(this.ripple);
    this.rippleAge = 10;

    // Raycaster
    this.raycaster = new THREE.Raycaster();
    this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  _buildMaterials() {
    return {
      glass: new THREE.MeshPhysicalMaterial({
        color: 0xf4faff,
        transmission: 0.94,
        opacity: 1,
        transparent: true,
        roughness: 0.025,
        metalness: 0.0,
        ior: 1.52,
        thickness: 0.018,
        attenuationColor: new THREE.Color(0xb0d0e2),
        attenuationDistance: 0.18,
        specularIntensity: 1.0,
        envMapIntensity: 1.65,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        side: THREE.DoubleSide,
      }),
      glass_marble: new THREE.MeshPhysicalMaterial({
        color: 0xeef8fc,
        transmission: 0.92,
        transparent: true,
        roughness: 0.02,
        ior: 1.54,
        thickness: 0.024,
        attenuationColor: new THREE.Color(0x98c9dc),
        attenuationDistance: 0.09,
        envMapIntensity: 1.5,
        clearcoat: 1.0,
      }),
      ceramic: new THREE.MeshPhysicalMaterial({
        color: 0xf2efe9,
        roughness: 0.18,
        metalness: 0.0,
        clearcoat: 0.85,
        clearcoatRoughness: 0.12,
      }),
      brass: new THREE.MeshStandardMaterial({
        color: 0xd9b366,
        metalness: 0.92,
        roughness: 0.24,
        roughnessMap: this.brushedTex,
      }),
      steel: new THREE.MeshStandardMaterial({
        color: 0xcbd0d6,
        metalness: 0.96,
        roughness: 0.16,
        roughnessMap: this.brushedTex,
      }),
      oak: new THREE.MeshStandardMaterial({
        map: this.darkWoodTex,
        roughness: 0.56,
        metalness: 0.0,
      }),
      table_oak: new THREE.MeshStandardMaterial({
        map: this.woodTex,
        roughness: 0.66,
        metalness: 0.0,
      }),
      table_marble: new THREE.MeshStandardMaterial({
        map: this.marbleTex,
        roughness: 0.26,
        metalness: 0.02,
      }),
      table_steel: new THREE.MeshStandardMaterial({
        color: 0xb9bfc7,
        metalness: 0.88,
        roughness: 0.30,
        roughnessMap: this.brushedTex,
      }),
      table_glass: new THREE.MeshPhysicalMaterial({
        color: 0xf3fafc,
        transmission: 0.84,
        transparent: true,
        roughness: 0.06,
        ior: 1.5,
        thickness: 0.016,
        attenuationColor: new THREE.Color(0xdceff2),
        attenuationDistance: 0.25,
      }),
      heatmap: new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.38,
        metalness: 0.08,
        side: THREE.DoubleSide,
      }),
    };
  }

  setTableMaterial(tableKey) {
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
      rec.mesh.geometry.dispose();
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
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData = { bodyName, objKey, isTable: false };
    this.scene.add(mesh);
    this.bodyMeshes.set(bodyName, {
      mesh,
      origMat: mat,
      objKey,
      objData,
      basePos: Float32Array.from(geo.attributes.position.array),
      activeMode: 0,
      modeAmp: 0,
      modeFreq: 400,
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
      mesh.castShadow = true;
      mesh.receiveShadow = false;
      mesh.visible = false;
      mesh.userData = { bodyName: `shard_${i}`, shardIdx: i, isShard: true };
      this.scene.add(mesh);
      this.shardMeshes.push(mesh);
    }
  }

  setBodyPose(bodyName, posMj, quatMj, visible = true) {
    const rec = this.bodyMeshes.get(bodyName);
    if (!rec) return;
    rec.mesh.visible = visible;
    mjPosToThree(posMj[0], posMj[1], posMj[2], rec.mesh.position);
    mjQuatToThree(quatMj[0], quatMj[1], quatMj[2], quatMj[3], rec.mesh.quaternion);
  }

  setShardPose(idx, posMj, quatMj, visible = true) {
    const m = this.shardMeshes[idx];
    if (!m) return;
    m.visible = visible;
    if (visible) {
      mjPosToThree(posMj[0], posMj[1], posMj[2], m.position);
      mjQuatToThree(quatMj[0], quatMj[1], quatMj[2], quatMj[3], m.quaternion);
    }
  }

  triggerRipple(worldPosThree, worldNormalThree) {
    this.ripple.position.copy(worldPosThree).addScaledVector(worldNormalThree, 0.002);
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), worldNormalThree);
    this.ripple.quaternion.copy(q);
    this.rippleAge = 0;
  }

  exciteModeVisual(bodyName, modeIdx, strength = 1.0) {
    const rec = this.bodyMeshes.get(bodyName);
    if (!rec) return;
    rec.activeMode = Math.min(7, Math.max(0, modeIdx));
    rec.modeAmp = Math.min(1.0, strength);
    rec.t0 = performance.now() / 1000;
  }

  setShowHeatmap(on) {
    this.showHeatmap = on;
    for (const rec of this.bodyMeshes.values()) {
      const geo = rec.mesh.geometry;
      if (on) {
        if (!geo.attributes.color) {
          const n = geo.attributes.position.count;
          const cols = new Float32Array(n * 3);
          cols.fill(0.86);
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
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(dt) {
    this.controls.update();
    // Animate contact ripple
    if (this.rippleAge < 0.5) {
      this.rippleAge += dt;
      const u = Math.min(1, this.rippleAge / 0.35);
      this.ripple.scale.setScalar(1 + u * 4.5);
      this.ripple.material.opacity = (1 - u) * 0.9;
    } else {
      this.ripple.material.opacity = 0;
    }

    // Animate 3D FEM eigenmode heatmap & micro-displacement when active
    if (this.showHeatmap) {
      const now = performance.now() / 1000;
      for (const rec of this.bodyMeshes.values()) {
        if (!rec.mesh.visible || !rec.objData._visModes) continue;
        rec.modeAmp *= Math.exp(-dt * 1.4);
        const vis = rec.objData._visModes; // Float32Array(Ns * visK * 3)
        const geo = rec.mesh.geometry;
        const pos = geo.attributes.position.array;
        const col = geo.attributes.color.array;
        const base = rec.basePos;
        const N = geo.attributes.position.count;
        const visK = Math.min(8, rec.objData.n_modes);
        const mk = Math.min(visK - 1, rec.activeMode);
        const osc = Math.sin((now - rec.t0) * 22.0) * rec.modeAmp;
        // Find max mode displacement for clean normalization
        let maxU = 1e-6;
        for (let i = 0; i < N; i++) {
          const b = (i * visK + mk) * 3;
          const m = Math.hypot(vis[b], vis[b + 1], vis[b + 2]);
          if (m > maxU) maxU = m;
        }
        const dispScale = 0.0045 / maxU;
        for (let i = 0; i < N; i++) {
          const b = (i * visK + mk) * 3;
          const ux = vis[b], uy = vis[b + 1], uz = vis[b + 2];
          pos[3 * i] = base[3 * i] + ux * osc * dispScale;
          pos[3 * i + 1] = base[3 * i + 1] + uz * osc * dispScale;
          pos[3 * i + 2] = base[3 * i + 2] - uy * osc * dispScale;
          // Color nodal lines cool pale grey (#e5e5e5), anti-nodes TE orange (#f05a24)
          const uNorm = Math.min(1, (Math.hypot(ux, uy, uz) / maxU) * (0.25 + 0.9 * rec.modeAmp));
          col[3 * i] = 0.88 + (0.94 - 0.88) * uNorm;
          col[3 * i + 1] = 0.88 + (0.35 - 0.88) * uNorm;
          col[3 * i + 2] = 0.88 + (0.14 - 0.88) * uNorm;
        }
        geo.attributes.position.needsUpdate = true;
        geo.attributes.color.needsUpdate = true;
      }
    }

    this.renderer.render(this.scene, this.camera);
  }
}
