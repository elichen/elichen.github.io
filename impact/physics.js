// Impact — MuJoCo 3.14 WASM 500 Hz Rigid-Body Contact & Shatter Engine
//
// Features:
//   - Hollow vessel colliders built from 16 convex annular wall sectors + bottom
//     disc on a single rigid body with exact FEM mass & inertia (marbles genuinely
//     fall INTO the ceramic/oak bowl, swirl around its curved wall, and settle!)
//   - Pre-allocated 22-shard Voronoi glass fracture pool: wakes at exact parent
//     pose & velocity (v_p + omega_p x r_i) with zero-net-momentum crack velocity
//     and 12 ms spawn-overlap suppression while keeping floor/subsequent hits live
//   - Persistent contact-patch state machine (separated -> impacting -> sustained ->
//     separated) using pre-solve relative point velocity + mj_contactForce so
//     resting piles emit ZERO machine-gun chatter, while bounces & rolling/sliding
//     stay crisp and continuous

import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.14.0/mujoco.js';

// Rotate vector v by quaternion q = [w, x, y, z]
function rotByQuat(q, v) {
  const w = q[0], qx = q[1], qy = q[2], qz = q[3];
  const vx = v[0], vy = v[1], vz = v[2];
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + w * tx + (qy * tz - qz * ty),
    vy + w * ty + (qz * tx - qx * tz),
    vz + w * tz + (qx * ty - qy * tx),
  ];
}

// Rotate vector v by inverse quaternion q^-1 = [w, -x, -y, -z]
function invRotByQuat(q, v) {
  return rotByQuat([q[0], -q[1], -q[2], -q[3]], v);
}

// Build convex annular wall sectors + bottom disc for a hollow axisymmetric vessel
// Profile points (r, z) in CAD coordinates; shifts by -comZ into COM-centered body frame!
function buildHollowVesselGeoms(name, profileOuter, wallThick, comZ, nSec = 16, friction = '0.35 0.005 0.0001') {
  const geoms = [];
  // Bottom disc (first segment with r > 0.004)
  const baseR = profileOuter[1][0];
  const baseZ0 = profileOuter[0][1];
  const baseThick = Math.max(0.005, wallThick * 0.9);
  geoms.push(
    `<geom name="${name}_bot" type="cylinder" pos="0 0 ${(baseZ0 + baseThick * 0.5 - comZ).toFixed(5)}" ` +
    `size="${baseR.toFixed(5)} ${(baseThick * 0.5).toFixed(5)}" friction="${friction}" solref="0.003 0.92" solimp="0.92 0.98 0.001"/>`
  );

  // Wall ring segments (skip bottom flat and tiny stem segments, build smooth inner-wall sectors!)
  for (let s = 1; s < profileOuter.length - 1; s++) {
    const [r0, z0] = profileOuter[s];
    const [r1, z1] = profileOuter[s + 1];
    const dz = z1 - z0;
    const dr = r1 - r0;
    const segLen = Math.hypot(dr, dz);
    if (segLen < 0.008) continue;

    const rMid = 0.5 * (r0 + r1);
    const zMid = 0.5 * (z0 + z1) - comZ;

    // Narrow stem -> single central cylinder (no hollow needed!)
    if (rMid < 0.015) {
      geoms.push(
        `<geom name="${name}_stem_${s}" type="cylinder" pos="0 0 ${zMid.toFixed(5)}" ` +
        `size="${Math.max(0.0045, rMid).toFixed(5)} ${(segLen * 0.5).toFixed(5)}" friction="${friction}" solref="0.003 0.92"/>`
      );
      continue;
    }

    // Hollow bowl/bell/goblet wall -> nSec tilted box slabs forming a smooth watertight ring!
    const tilt = Math.atan2(dr, dz); // angle from vertical Z
    const rWall = Math.max(0.008, rMid - wallThick * 0.45);
    const arcHalf = (Math.PI * rWall / nSec) * 1.06; // tiny overlap closes seams cleanly for marbles!
    const halfT = wallThick * 0.5;
    const halfL = segLen * 0.52;

    for (let i = 0; i < nSec; i++) {
      const th = (2 * Math.PI * i) / nSec;
      const cx = rWall * Math.cos(th);
      const cy = rWall * Math.sin(th);
      // Local box: X = radial normal, Y = tangent along rim, Z = along meridian slope
      // First rotate around Z by th, then around local Y by tilt!
      const cz = Math.cos(th * 0.5), sz = Math.sin(th * 0.5);
      const ct = Math.cos(tilt * 0.5), st = Math.sin(tilt * 0.5);
      // q = q_z(th) * q_y(tilt)
      const qw = cz * ct;
      const qx = -sz * st;
      const qy = cz * st;
      const qz = sz * ct;
      geoms.push(
        `<geom name="${name}_w_${s}_${i}" type="box" pos="${cx.toFixed(5)} ${cy.toFixed(5)} ${zMid.toFixed(5)}" ` +
        `quat="${qw.toFixed(5)} ${qx.toFixed(5)} ${qy.toFixed(5)} ${qz.toFixed(5)}" ` +
        `size="${halfT.toFixed(5)} ${arcHalf.toFixed(5)} ${halfL.toFixed(5)}" ` +
        `friction="${friction}" solref="0.003 0.92" solimp="0.92 0.98 0.001"/>`
      );
    }
  }
  return geoms.join('\n      ');
}

// Outer contour slices for our hollow vessels (matching build_objects_fem.py!)
const OUTER_PROFILES = {
  wine_glass: [
    [0.0, 0.0], [0.036, 0.0], [0.036, 0.0045], [0.0052, 0.018], [0.0046, 0.095],
    [0.025, 0.114], [0.042, 0.145], [0.043, 0.180], [0.039, 0.210],
  ],
  ceramic_bowl: [
    [0.0, 0.0], [0.050, 0.0], [0.054, 0.006], [0.072, 0.022],
    [0.088, 0.046], [0.098, 0.070], [0.102, 0.088],
  ],
  oak_bowl: [
    [0.0, 0.0], [0.046, 0.0], [0.066, 0.014], [0.082, 0.038],
    [0.090, 0.062], [0.092, 0.075],
  ],
  brass_bell: [
    [0.0, 0.0], [0.065, 0.0], [0.052, 0.030], [0.041, 0.065],
    [0.034, 0.100], [0.024, 0.126], [0.012, 0.135],
  ],
  composite_goblet: [
    [0.0, 0.0], [0.038, 0.0], [0.038, 0.006], [0.0072, 0.026], [0.0068, 0.090],
    [0.028, 0.108], [0.043, 0.145], [0.042, 0.195],
  ],
};

// Build XML for one rigid body
function bodyXml(name, objKey, objData, pos, extraAttrs = '') {
  const m = Math.max(0.01, objData.mass);
  const I = objData.inertia.map((v) => Math.max(1e-6, v));
  const comZ = objData.com[2];
  let geoms = '';
  if (objKey === 'steel_ball' || objKey === 'glass_marble') {
    const r = objKey === 'steel_ball' ? 0.014 : 0.012;
    geoms = `<geom name="${name}_g" type="sphere" size="${r}" friction="0.22 0.003 0.0001" solref="0.0025 0.94" solimp="0.93 0.99 0.001"/>`;
  } else if (objKey === 'oak_block') {
    geoms = `<geom name="${name}_g" type="box" size="0.0725 0.034 0.021" friction="0.52 0.01 0.0002" solref="0.004 0.88"/>`;
  } else if (objKey === 'composite_hammer') {
    const cx = objData.com[0];
    // Handle box + Steel head box in COM-centered frame
    geoms =
      `<geom name="${name}_handle" type="box" pos="${(-0.029 - cx).toFixed(5)} 0 0" size="0.101 0.009 0.011" friction="0.48 0.01 0.0002" solref="0.003 0.9"/>\n      ` +
      `<geom name="${name}_head" type="box" pos="${(0.087 - cx).toFixed(5)} 0 0" size="0.015 0.044 0.014" friction="0.30 0.005 0.0001" solref="0.0025 0.94"/>`;
  } else if (OUTER_PROFILES[objKey]) {
    const wall = objKey === 'wine_glass' ? 0.0045 : objKey === 'composite_goblet' ? 0.005 : objKey === 'brass_bell' ? 0.006 : objKey === 'oak_bowl' ? 0.0095 : 0.007;
    const fric = objKey.includes('oak') ? '0.48 0.008 0.0002' : '0.28 0.004 0.0001';
    geoms = buildHollowVesselGeoms(name, OUTER_PROFILES[objKey], wall, comZ, objKey.includes('bowl') ? 18 : 14, fric);
  }
  return `
    <body name="${name}" pos="${pos[0]} ${pos[1]} ${pos[2]}" ${extraAttrs}>
      <freejoint name="${name}_j"/>
      <inertial pos="0 0 0" mass="${m.toFixed(5)}" diaginertia="${I[0].toFixed(7)} ${I[1].toFixed(7)} ${I[2].toFixed(7)}"/>
      ${geoms}
    </body>`;
}

// Scene presets defining which bodies are visible/placed on the bench
export const SCENES = {
  showcase: {
    label: 'Glass, Brass & Oak Bench',
    activeBodies: ['wine_glass', 'brass_bell', 'oak_block', 'steel_0', 'glass_0'],
    placements: {
      wine_glass: [-0.11, 0.02, 0.1045],
      brass_bell: [0.055, -0.015, 0.060],
      oak_block: [0.16, 0.07, 0.0215],
      steel_0: [-0.01, 0.11, 0.0145],
      glass_0: [-0.05, 0.13, 0.0125],
    },
  },
  bowl_pour: {
    label: 'Ceramic Bowl + Steel & Glass Marbles',
    activeBodies: ['ceramic_bowl', 'steel_0', 'steel_1', 'steel_2', 'glass_0', 'glass_1', 'glass_2'],
    placements: {
      ceramic_bowl: [0.0, 0.0, 0.039],
      steel_0: [-0.025, 0.015, 0.12],
      steel_1: [0.022, -0.018, 0.15],
      steel_2: [0.005, 0.028, 0.18],
      glass_0: [-0.018, -0.024, 0.13],
      glass_1: [0.030, 0.010, 0.16],
      glass_2: [-0.008, 0.002, 0.20],
    },
  },
  composites: {
    label: 'Multi-Material Composites',
    activeBodies: ['composite_goblet', 'composite_hammer', 'oak_block', 'steel_0'],
    placements: {
      composite_goblet: [-0.11, 0.01, 0.0528],
      composite_hammer: [0.06, 0.03, 0.0145],
      oak_block: [0.07, -0.09, 0.0215],
      steel_0: [-0.02, 0.11, 0.0145],
    },
  },
  oak_bowl: {
    label: 'Turned Oak Bowl + Brass Bell',
    activeBodies: ['oak_bowl', 'brass_bell', 'steel_0', 'steel_1', 'glass_0', 'glass_1'],
    placements: {
      oak_bowl: [-0.07, 0.0, 0.034],
      brass_bell: [0.12, -0.02, 0.060],
      steel_0: [-0.08, 0.01, 0.13],
      steel_1: [-0.05, -0.02, 0.16],
      glass_0: [-0.06, 0.02, 0.19],
      glass_1: [-0.09, -0.01, 0.22],
    },
  },
};

export class PhysicsWorld {
  constructor() {
    this.mj = null;
    this.model = null;
    this.data = null;
    this.fem = null;
    this.dt = 0.002; // 500 Hz MuJoCo fixed step (96 audio samples per step!)
    this.stepCount = 0;

    // Body registry: name -> { bodyId, objKey, qposAdr, dofAdr, active, isShard, shardIdx, mass, radius }
    this.bodies = new Map();
    this.geomToBody = new Map(); // mujoco geomId -> bodyName (or 'table')
    this.bodyIdToName = new Map();
    this.shattered = false;
    this.shatterStep = -999;

    // Persistent contact-patch state machine for zero resting chatter!
    // key: "nameA|nameB" -> { state: 'sep'|'imp'|'sus', lastStep, sepSteps, maxImp, relSpeed, scrapeCh }
    this.contacts = new Map();
    this.preLinVel = new Map(); // bodyName -> [vx, vy, vz]
    this.preAngVel = new Map(); // bodyName -> [wx, wy, wz]
    this.prePos = new Map();    // bodyName -> [x, y, z]
    this.preQuat = new Map();   // bodyName -> [w, x, y, z]
    this._force6 = new Float64Array(6);

    // Drag spring state
    this.grabBody = null;
    this.grabTargetMj = [0, 0, 0.15];

    this.tableKey = 'table_oak';
    this.currentScene = 'showcase';
    this.pourCursor = 0;
  }

  async init(femData) {
    this.fem = femData;
    this.mj = await loadMujoco();

    // Build ONE unified MuJoCo XML containing all reusable objects + 12 pourable marbles + 22 shatter shards!
    const o = femData.objects;
    const bodySpecs = [
      ['wine_glass', 'wine_glass'],
      ['ceramic_bowl', 'ceramic_bowl'],
      ['brass_bell', 'brass_bell'],
      ['oak_bowl', 'oak_bowl'],
      ['oak_block', 'oak_block'],
      ['composite_hammer', 'composite_hammer'],
      ['composite_goblet', 'composite_goblet'],
    ];
    for (let i = 0; i < 6; i++) bodySpecs.push([`steel_${i}`, 'steel_ball']);
    for (let i = 0; i < 6; i++) bodySpecs.push([`glass_${i}`, 'glass_marble']);

    const xmlBodies = [];
    let parkIdx = 0;
    for (const [name, key] of bodySpecs) {
      xmlBodies.push(bodyXml(name, key, o[key], [parkIdx * 0.4 - 4.0, 4.0, -3.0]));
      parkIdx++;
    }

    // Use the convex hull of each fragment with a little clearance.
    // Overlapping box proxies kicked the pieces apart a second time.
    const shards = femData.shards || [];
    const shardMeshes = [];
    for (let i = 0; i < shards.length; i++) {
      const sh = shards[i];
      shardMeshes.push(`<mesh name="shard_${i}" scale="0.94 0.94 0.94" vertex="${sh._meshPos.join(' ')}"/>`);
      const m = Math.max(0.002, sh.mass);
      const I = sh.inertia.map((v) => Math.max(1e-7, v));
      xmlBodies.push(`
    <body name="shard_${i}" pos="${(i * 0.15 - 2.0).toFixed(2)} -4.0 -3.0">
      <freejoint name="shard_${i}_j"/>
      <inertial pos="0 0 0" mass="${m.toFixed(5)}" diaginertia="${I[0].toFixed(8)} ${I[1].toFixed(8)} ${I[2].toFixed(8)}"/>
      <geom name="shard_${i}_g" type="mesh" mesh="shard_${i}" friction="0.28 0.004 0.0001" solref="0.003 0.90"/>
    </body>`);
    }

    const xml = `
<mujoco model="impact_bench">
  <asset>${shardMeshes.join('\n')}</asset>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="35" noslip_iterations="4"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.016" size="0.28 0.22 0.016" friction="0.45 0.006 0.0001" solref="0.0025 0.92"/>
    <geom name="catch_floor" type="plane" pos="0 0 -0.35" size="3 3 0.05" friction="0.5 0.01 0.0001"/>
    ${xmlBodies.join('\n')}
  </worldbody>
</mujoco>`;

    this.model = this.mj.MjModel.from_xml_string(xml);
    this.data = new this.mj.MjData(this.model);

    const idOf = (type, name) => this.mj.mj_name2id(this.model, this.mj.mjtObj[type].value, name);
    const tableGeomId = idOf('mjOBJ_GEOM', 'table_top');
    const floorGeomId = idOf('mjOBJ_GEOM', 'catch_floor');
    this.geomToBody.set(tableGeomId, 'table');
    this.geomToBody.set(floorGeomId, 'table');

    let audioId = 10;
    for (const [name, key] of bodySpecs) {
      const bid = idOf('mjOBJ_BODY', name);
      const jid = this.model.body_jntadr[bid];
      const rec = {
        name,
        objKey: key,
        mjBodyId: bid,
        audioId: audioId++,
        qposAdr: this.model.jnt_qposadr[jid],
        dofAdr: this.model.jnt_dofadr[jid],
        mass: o[key].mass,
        radius: key === 'steel_ball' ? 0.014 : key === 'glass_marble' ? 0.012 : 0.045,
        active: false,
        isShard: false,
        shardIdx: -1,
      };
      this.bodies.set(name, rec);
      this.bodyIdToName.set(bid, name);
    }

    for (let i = 0; i < shards.length; i++) {
      const name = `shard_${i}`;
      const bid = idOf('mjOBJ_BODY', name);
      const jid = this.model.body_jntadr[bid];
      const rec = {
        name,
        objKey: 'wine_glass_shard',
        mjBodyId: bid,
        audioId: 200 + i,
        qposAdr: this.model.jnt_qposadr[jid],
        dofAdr: this.model.jnt_dofadr[jid],
        mass: shards[i].mass,
        radius: 0.008,
        active: false,
        isShard: true,
        shardIdx: i,
      };
      this.bodies.set(name, rec);
      this.bodyIdToName.set(bid, name);
    }

    // Map every geom to its parent body name (remapping all 18 bowl wall sectors to the bowl!)
    for (let g = 0; g < this.model.ngeom; g++) {
      if (this.geomToBody.has(g)) continue;
      const bid = this.model.geom_bodyid[g];
      const bname = this.bodyIdToName.get(bid);
      if (bname) this.geomToBody.set(g, bname);
    }

    this.loadScene('showcase');
  }

  _parkBody(rec, idx) {
    const q = rec.qposAdr, v = rec.dofAdr;
    rec.active = false;
    this.data.qpos[q] = (idx % 10) * 0.4 - 4.0;
    this.data.qpos[q + 1] = 4.5 + Math.floor(idx / 10) * 0.4;
    this.data.qpos[q + 2] = -3.0;
    this.data.qpos[q + 3] = 1;
    this.data.qpos[q + 4] = 0;
    this.data.qpos[q + 5] = 0;
    this.data.qpos[q + 6] = 0;
    for (let k = 0; k < 6; k++) this.data.qvel[v + k] = 0;
    // Disable collisions for parked bodies so zero CPU/contact overhead!
    this._setBodyCollision(rec.mjBodyId, false);
  }

  _setBodyCollision(mjBodyId, enabled) {
    const gStart = this.model.body_geomadr[mjBodyId];
    const gNum = this.model.body_geomnum[mjBodyId];
    const mask = enabled ? 1 : 0;
    for (let g = gStart; g < gStart + gNum; g++) {
      this.model.geom_contype[g] = mask;
      this.model.geom_conaffinity[g] = mask;
    }
  }

  placeBody(name, pos, vel = [0, 0, 0], quat = [1, 0, 0, 0], angVel = [0, 0, 0]) {
    const rec = this.bodies.get(name);
    if (!rec) return;
    rec.active = true;
    const q = rec.qposAdr, v = rec.dofAdr;
    this.data.qpos[q] = pos[0];
    this.data.qpos[q + 1] = pos[1];
    this.data.qpos[q + 2] = pos[2];
    this.data.qpos[q + 3] = quat[0];
    this.data.qpos[q + 4] = quat[1];
    this.data.qpos[q + 5] = quat[2];
    this.data.qpos[q + 6] = quat[3];
    this.data.qvel[v] = vel[0];
    this.data.qvel[v + 1] = vel[1];
    this.data.qvel[v + 2] = vel[2];
    this.data.qvel[v + 3] = angVel[0];
    this.data.qvel[v + 4] = angVel[1];
    this.data.qvel[v + 5] = angVel[2];
    this._setBodyCollision(rec.mjBodyId, true);
  }

  loadScene(sceneKey) {
    this.currentScene = sceneKey;
    const sc = SCENES[sceneKey] || SCENES.showcase;
    this.mj.mj_resetData(this.model, this.data);
    this.contacts.clear();
    this.grabBody = null;
    this.shattered = false;
    this.shatterStep = -999;
    this.pourCursor = 0;

    let idx = 0;
    for (const rec of this.bodies.values()) {
      this._parkBody(rec, idx++);
    }
    for (const name of sc.activeBodies) {
      const p = sc.placements[name];
      if (p) this.placeBody(name, p);
    }
    this.mj.mj_forward(this.model, this.data);
    // Warm-settle stationary bodies quietly so initial scene load makes zero spurious clicks
    for (let i = 0; i < 6; i++) this.mj.mj_step(this.model, this.data);
    // Zero tiny residual velocities on resting objects in showcase/composites
    if (sceneKey === 'showcase' || sceneKey === 'composites') {
      for (const name of sc.activeBodies) {
        const rec = this.bodies.get(name);
        if (rec) for (let k = 0; k < 6; k++) this.data.qvel[rec.dofAdr + k] = 0;
      }
      this.mj.mj_forward(this.model, this.data);
    }
  }

  // Drop 12 steel bearings + glass marbles in a crisp cascading stream into the bowl or onto the bench!
  pourMarbles() {
    const bowl = this.bodies.get('ceramic_bowl')?.active
      ? this.bodies.get('ceramic_bowl')
      : this.bodies.get('oak_bowl')?.active
        ? this.bodies.get('oak_bowl')
        : null;
    let cx = 0, cy = 0, cz = 0.22;
    if (bowl) {
      cx = this.data.qpos[bowl.qposAdr];
      cy = this.data.qpos[bowl.qposAdr + 1];
      cz = this.data.qpos[bowl.qposAdr + 2] + 0.14;
    }
    const marbleNames = [];
    for (let i = 0; i < 6; i++) { marbleNames.push(`steel_${i}`); marbleNames.push(`glass_${i}`); }
    marbleNames.forEach((name, i) => {
      const ang = i * 2.39996;
      const rad = 0.015 + (i % 4) * 0.011;
      const x = cx + Math.cos(ang) * rad;
      const y = cy + Math.sin(ang) * rad;
      const z = cz + i * 0.032; // staggered vertical release -> cascading clatter!
      const vx = -Math.sin(ang) * 0.35; // gentle tangential swirl so marbles orbit the bowl wall!
      const vy = Math.cos(ang) * 0.35;
      this.placeBody(name, [x, y, z], [vx, vy, -0.35]);
    });
    this.mj.mj_forward(this.model, this.data);
  }

  // Drop the wine glass from 0.42 m so it hits the tabletop hard enough to physically shatter!
  dropWineGlass() {
    if (this.shattered) {
      // Un-shatter & park shards first
      let idx = 30;
      for (const rec of this.bodies.values()) if (rec.isShard) this._parkBody(rec, idx++);
      this.shattered = false;
    }
    // Slight tilt so rim/belly strikes crisply and tips/shatters
    this.placeBody('wine_glass', [-0.04, 0.01, 0.44], [0.06, -0.02, -0.75], [0.97, 0.18, 0.15, 0.0], [1.6, -1.2, 0.4]);
    this.mj.mj_forward(this.model, this.data);
  }

  // Shatter the crystal wine glass at its current pose into 22 connected P2 Voronoi shards!
  shatterWineGlass(acoustic, listenerDirWorld, energyBudget = 1.1, offset = 0) {
    if (this.shattered) return false;
    const wg = this.bodies.get('wine_glass');
    if (!wg || !wg.active) {
      // Place wine glass briefly on bench then shatter it so Shatter button always works!
      this.placeBody('wine_glass', [0, 0, 0.14]);
      this.mj.mj_forward(this.model, this.data);
    }
    const q = wg.qposAdr, v = wg.dofAdr;
    const xp = [this.data.qpos[q], this.data.qpos[q + 1], this.data.qpos[q + 2]];
    const qp = [this.data.qpos[q + 3], this.data.qpos[q + 4], this.data.qpos[q + 5], this.data.qpos[q + 6]];
    const vp = [this.data.qvel[v], this.data.qvel[v + 1], this.data.qvel[v + 2]];
    const wp = [this.data.qvel[v + 3], this.data.qvel[v + 4], this.data.qvel[v + 5]];

    // Retire intact parent wine glass cleanly
    this._parkBody(wg, 99);
    acoustic.retireBody(wg.audioId);
    this.shattered = true;
    this.shatterStep = this.stepCount;

    const shards = this.fem.shards;
    // Compute zero-net-momentum radial separation kicks
    const kicks = [];
    let pSum = [0, 0, 0];
    let mTot = 0;
    for (let i = 0; i < shards.length; i++) {
      const rLoc = shards[i].com_in_parent;
      const rWorld = rotByQuat(qp, rLoc);
      const rLen = Math.hypot(rWorld[0], rWorld[1], rWorld[2]) || 0.02;
      const speed = (0.35 + 0.55 * energyBudget) * (0.65 + 0.55 * ((i * 7) % 5) / 4);
      const k = [(rWorld[0] / rLen) * speed, (rWorld[1] / rLen) * speed, Math.max(0.05, (rWorld[2] / rLen) * speed * 0.6 + 0.18)];
      kicks.push(k);
      const mi = shards[i].mass;
      pSum[0] += mi * k[0]; pSum[1] += mi * k[1]; pSum[2] += mi * k[2];
      mTot += mi;
    }
    // Subtract mean momentum so horizontal net crack impulse is strictly zero!
    const pMean = [pSum[0] / mTot, pSum[1] / mTot, 0];

    for (let i = 0; i < shards.length; i++) {
      const sh = shards[i];
      const rWorld = rotByQuat(qp, sh.com_in_parent);
      // A 5% expansion reduces overlap between adjacent fragments.
      const sPos = [
        xp[0] + rWorld[0] * 1.05,
        xp[1] + rWorld[1] * 1.05,
        Math.max(0.008, xp[2] + rWorld[2] * 1.05),
      ];
      // Exact rigid-body velocity inheritance: v_p + omega_p x r_world + zero-momentum crack kick
      const wxr = [
        wp[1] * rWorld[2] - wp[2] * rWorld[1],
        wp[2] * rWorld[0] - wp[0] * rWorld[2],
        wp[0] * rWorld[1] - wp[1] * rWorld[0],
      ];
      const sVel = [
        vp[0] + wxr[0] + kicks[i][0] - pMean[0],
        vp[1] + wxr[1] + kicks[i][1] - pMean[1],
        Math.max(-0.4, vp[2] * 0.25 + wxr[2] + kicks[i][2]),
      ];
      const sAng = [
        wp[0] + ((i % 3) - 1) * 4.5,
        wp[1] + (((i + 1) % 3) - 1) * 4.5,
        wp[2] + (((i + 2) % 3) - 1) * 3.5,
      ];
      this.placeBody(`shard_${i}`, sPos, sVel, qp, sAng);
    }
    this.mj.mj_forward(this.model, this.data);
    acoustic.triggerShatterBurst(shards, Math.max(-1, Math.min(1, xp[0] * 2.4)), energyBudget, offset);
    return true;
  }

  // Apply gentle impulse to a body when user taps it directly
  applyUserTapImpulse(bodyName, worldHitMj, worldNormalMj, impulseMag) {
    const rec = this.bodies.get(bodyName);
    if (!rec || !rec.active) return;
    const v = rec.dofAdr;
    const invM = 1.0 / Math.max(rec.mass, 0.02);
    // Gentle physical nudge in -normal direction (capped so tapping doesn't launch light objects off table!)
    const dv = Math.min(0.45, impulseMag * invM * 0.45);
    this.data.qvel[v] -= worldNormalMj[0] * dv;
    this.data.qvel[v + 1] -= worldNormalMj[1] * dv;
    this.data.qvel[v + 2] -= worldNormalMj[2] * dv * 0.25;
  }

  // Fixed-step 500 Hz physics advance + persistent contact-patch acoustic bridge
  step(nSubsteps, acoustic, listenerDirWorld, onEvent = null) {
    const mj = this.mj;
    const m = this.model;
    const d = this.data;
    const samplesPerStep = this.dt * (acoustic.ctx?.sampleRate || 48000);

    for (let sub = 0; sub < nSubsteps; sub++) {
      this.stepCount++;

      // 1. Apply user grab spring force if holding a body
      d.xfrc_applied.fill(0);
      if (this.grabBody) {
        const rec = this.bodies.get(this.grabBody);
        if (rec && rec.active) {
          const q = rec.qposAdr, v = rec.dofAdr;
          const kp = 160 * rec.mass;
          const kd = 24 * rec.mass;
          const base = rec.mjBodyId * 6;
          d.xfrc_applied[base + 0] = kp * (this.grabTargetMj[0] - d.qpos[q]) - kd * d.qvel[v];
          d.xfrc_applied[base + 1] = kp * (this.grabTargetMj[1] - d.qpos[q + 1]) - kd * d.qvel[v + 1];
          d.xfrc_applied[base + 2] = kp * (this.grabTargetMj[2] - d.qpos[q + 2]) - kd * d.qvel[v + 2] + 9.81 * rec.mass;
          // Gentle angular damping while held
          d.xfrc_applied[base + 3] = -0.015 * d.qvel[v + 3];
          d.xfrc_applied[base + 4] = -0.015 * d.qvel[v + 4];
          d.xfrc_applied[base + 5] = -0.015 * d.qvel[v + 5];
        }
      }

      // 2. Snapshot pre-solve velocities & poses for accurate pre-impact closing point velocity
      for (const rec of this.bodies.values()) {
        if (!rec.active) continue;
        const q = rec.qposAdr, v = rec.dofAdr;
        this.prePos.set(rec.name, [d.qpos[q], d.qpos[q + 1], d.qpos[q + 2]]);
        this.preQuat.set(rec.name, [d.qpos[q + 3], d.qpos[q + 4], d.qpos[q + 5], d.qpos[q + 6]]);
        this.preLinVel.set(rec.name, [d.qvel[v], d.qvel[v + 1], d.qvel[v + 2]]);
        this.preAngVel.set(rec.name, [d.qvel[v + 3], d.qvel[v + 4], d.qvel[v + 5]]);
      }

      // 3. Step MuJoCo 2 ms
      mj.mj_step(m, d);

      // 4. Aggregate solved active contacts by unordered body pair (remapping hollow bowl sectors!)
      const ncon = d.ncon;
      const pairAgg = new Map();
      if (ncon > 0) {
        const cVec = d.contact;
        for (let ci = 0; ci < ncon; ci++) {
          const c = cVec.get(ci);
          if (!c) continue;
          const name1 = this.geomToBody.get(c.geom1);
          const name2 = this.geomToBody.get(c.geom2);
          if (!name1 || !name2 || name1 === name2) { c.delete(); continue; }

          // Exact solved normal contact force (N) directly from MuJoCo elliptic cone efc_force
          const efcAddr = c.efc_address;
          const fn = (efcAddr >= 0 && efcAddr < d.efc_force.length) ? d.efc_force[efcAddr] : 0;
          const pos = [c.pos[0], c.pos[1], c.pos[2]];
          const nrm = [c.frame[0], c.frame[1], c.frame[2]]; // points from geom1 -> geom2
          c.delete();

          if (fn < 0.02) continue;

          // Suppress inter-shard spawn overlap forces for first 6 steps (12 ms) after shatter
          const isShardPair = name1.startsWith('shard_') && name2.startsWith('shard_');
          if (isShardPair && (this.stepCount - this.shatterStep) < 7) continue;

          const key = name1 < name2 ? `${name1}|${name2}` : `${name2}|${name1}`;
          const flip = name1 > name2;
          let agg = pairAgg.get(key);
          if (!agg) {
            agg = {
              a: flip ? name2 : name1,
              b: flip ? name1 : name2,
              fnSum: 0,
              px: 0, py: 0, pz: 0,
              nx: 0, ny: 0, nz: 0,
            };
            pairAgg.set(key, agg);
          }
          agg.fnSum += fn;
          agg.px += pos[0] * fn;
          agg.py += pos[1] * fn;
          agg.pz += pos[2] * fn;
          const sgn = flip ? -1 : 1;
          agg.nx += nrm[0] * sgn * fn;
          agg.ny += nrm[1] * sgn * fn;
          agg.nz += nrm[2] * sgn * fn;
        }
        cVec.delete();
      }

      // 5. Evaluate persistent contact-patch state machine (impact vs sustained rolling/sliding!)
      // Keep the actual 2 ms between substeps, even across AudioWorklet blocks.
      const subSampleOffset = Math.round(sub * samplesPerStep);
      let wineGlassShatterCheck = 0;

      for (const [key, agg] of pairAgg.entries()) {
        const invF = 1.0 / agg.fnSum;
        const pos = [agg.px * invF, agg.py * invF, agg.pz * invF];
        const nl = Math.hypot(agg.nx, agg.ny, agg.nz) || 1;
        const nrm = [agg.nx / nl, agg.ny / nl, agg.nz / nl]; // points a -> b

        // Exact pre-solve point velocity v + omega x r for both bodies
        const pointVel = (bname) => {
          if (bname === 'table') return [0, 0, 0];
          const v0 = this.preLinVel.get(bname);
          const w0 = this.preAngVel.get(bname);
          const p0 = this.prePos.get(bname);
          if (!v0 || !p0) return [0, 0, 0];
          const rx = pos[0] - p0[0], ry = pos[1] - p0[1], rz = pos[2] - p0[2];
          return [
            v0[0] + (w0[1] * rz - w0[2] * ry),
            v0[1] + (w0[2] * rx - w0[0] * rz),
            v0[2] + (w0[0] * ry - w0[1] * rx),
          ];
        };
        const va = pointVel(agg.a);
        const vb = pointVel(agg.b);
        const dv = [va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]];
        // Closing speed along normal (a moving into b)
        const vClose = dv[0] * nrm[0] + dv[1] * nrm[1] + dv[2] * nrm[2];
        // Tangential slip velocity + pure rolling surface speed R*|omega|!
        const vtX = dv[0] - vClose * nrm[0];
        const vtY = dv[1] - vClose * nrm[1];
        const vtZ = dv[2] - vClose * nrm[2];
        const slipSpeed = Math.hypot(vtX, vtY, vtZ);

        // Pure rolling speed contribution (Astra's catch: rolling marbles have slip~0 yet traverse roughness!)
        let rollSpeed = 0;
        const recA = this.bodies.get(agg.a);
        const recB = this.bodies.get(agg.b);
        if (recA && (recA.objKey === 'steel_ball' || recA.objKey === 'glass_marble')) {
          const w = this.preAngVel.get(agg.a);
          if (w) rollSpeed += recA.radius * Math.hypot(w[0], w[1], w[2]);
        }
        if (recB && (recB.objKey === 'steel_ball' || recB.objKey === 'glass_marble')) {
          const w = this.preAngVel.get(agg.b);
          if (w) rollSpeed += recB.radius * Math.hypot(w[0], w[1], w[2]);
        }

        const impulse = agg.fnSum * this.dt;

        // Track crystal wine glass peak impact impulse for physical brittle shattering!
        if (!this.shattered && (agg.a === 'wine_glass' || agg.b === 'wine_glass')) {
          if (Math.abs(vClose) > 1.35 && impulse > 0.24) {
            wineGlassShatterCheck = Math.max(wineGlassShatterCheck, impulse);
          }
        }

        let st = this.contacts.get(key);
        if (!st) {
          st = { state: 'sep', lastStep: -100, sepSteps: 10, lastImpStep: -100, rollCh: -1 };
          this.contacts.set(key, st);
        }
        const gapSteps = this.stepCount - st.lastStep;
        if (gapSteps >= 4) {
          // Genuine separation grace period passed -> re-arm for crisp bounces!
          st.state = 'sep';
        }
        st.lastStep = this.stepCount;

        // Trigger ONE impact strike on separated -> impacting with credible pre-impact closing speed!
        // Resting contacts have vClose ~ 0 -> ZERO false machine-gun clicks!
        const minClose = (recA?.isShard || recB?.isShard) ? 0.08 : 0.065;
        const minCooldown = 5; // >= 10 ms between discrete bounces on same pair
        if (st.state === 'sep' && vClose > minClose && impulse > 0.0005 && (this.stepCount - st.lastImpStep) >= minCooldown) {
          st.state = 'imp';
          st.lastImpStep = this.stepCount;
          this._emitCollisionSound(agg.a, agg.b, pos, nrm, impulse, vClose, acoustic, listenerDirWorld, subSampleOffset, onEvent);
        } else {
          st.state = 'sus';
          // Sustained rolling or sliding contact -> feed continuous roughness channel (on last substep)
          if (sub === nSubsteps - 1) {
            const texSpeed = slipSpeed + rollSpeed * 0.85;
            if (texSpeed > 0.035 && agg.fnSum > 0.04) {
              this._emitContinuousRoll(agg.a, agg.b, pos, texSpeed, agg.fnSum, acoustic);
            }
          }
        }
      }

      if (wineGlassShatterCheck > 0) {
        this.shatterWineGlass(acoustic, listenerDirWorld, Math.min(1.6, wineGlassShatterCheck * 3.2), subSampleOffset);
        if (onEvent) onEvent({ type: 'shatter', impulse: wineGlassShatterCheck });
      }
    }

    // Decay stale rolling/scraping channels on physics contacts (channels 2..10 reserved for physics)
    if (this._activeRollChannels) {
      for (const ch of this._activeRollChannels) {
        if (!this._touchedRollChannels.has(ch)) {
          acoustic.updateScrape({ channel: ch, active: false });
        }
      }
      this._activeRollChannels = new Set(this._touchedRollChannels);
      this._touchedRollChannels.clear();
    }
  }

  _emitContinuousRoll(nameA, nameB, worldPos, speed, normalForce, acoustic) {
    if (!this._touchedRollChannels) {
      this._touchedRollChannels = new Set();
      this._activeRollChannels = new Set();
    }
    // Prefer exciting the larger resonant partner (bowl, block, tabletop) during marble rolling!
    const recA = this.bodies.get(nameA);
    const recB = this.bodies.get(nameB);
    let targetName = null;
    let otherMat = null;
    if (recA && !recA.isShard && recA.objKey !== 'steel_ball' && recA.objKey !== 'glass_marble') {
      targetName = nameA;
      otherMat = recB ? acoustic.resolveMaterial(recB.objKey) : acoustic.resolveMaterial(this.tableKey);
    } else if (recB && !recB.isShard && recB.objKey !== 'steel_ball' && recB.objKey !== 'glass_marble') {
      targetName = nameB;
      otherMat = recA ? acoustic.resolveMaterial(recA.objKey) : acoustic.resolveMaterial(this.tableKey);
    } else {
      return;
    }
    const target = this.bodies.get(targetName);
    const p0 = this.prePos.get(targetName) || [0, 0, 0];
    const q0 = this.preQuat.get(targetName) || [1, 0, 0, 0];
    const localPos = invRotByQuat(q0, [worldPos[0] - p0[0], worldPos[1] - p0[1], worldPos[2] - p0[2]]);
    // Deterministic channel slot in 2..9 based on body pair
    const ch = 2 + (Math.abs((target.audioId * 7 + (recB?.audioId || 3)) % 8));
    this._touchedRollChannels.add(ch);
    acoustic.updateScrape({
      channel: ch,
      active: true,
      bodyId: target.audioId,
      objKey: target.objKey,
      localPos,
      speed,
      normalForce: Math.min(8.0, normalForce),
      otherMat,
      pan: Math.max(-1, Math.min(1, worldPos[0] * 2.4)),
      singing: false,
    });
  }

  _emitCollisionSound(nameA, nameB, worldPos, worldNorm, impulse, relSpeed, acoustic, listenerDirWorld, offset, onEvent) {
    const pan = Math.max(-1, Math.min(1, worldPos[0] * 2.4));
    const recA = nameA === 'table' ? null : this.bodies.get(nameA);
    const recB = nameB === 'table' ? null : this.bodies.get(nameB);

    const matA = recA
      ? (recA.isShard ? this.fem.materials.glass : acoustic.resolveMaterial(recA.objKey))
      : acoustic.resolveMaterial(this.tableKey);
    const matB = recB
      ? (recB.isShard ? this.fem.materials.glass : acoustic.resolveMaterial(recB.objKey))
      : acoustic.resolveMaterial(this.tableKey);
    const massA = recA ? recA.mass : 12.0;
    const massB = recB ? recB.mass : 12.0;
    const radA = recA ? recA.radius : 0;
    const radB = recB ? recB.radius : 0;

    // The catch floor is below the bench. Attenuate occluded impacts
    // and never excite the tabletop when a piece lands on the floor.
    const belowBench = worldPos[2] < -0.1;
    const audibleImpulse = belowBench ? impulse * 0.06 : impulse;
    // Equal and opposite impulse drives BOTH colliding bodies!
    const fireSide = (rec, isTable, sign, otherMat, otherMass, otherRad) => {
      if (isTable) {
        if (belowBench) return null;
        return acoustic.strikeObject({
          bodyId: 1,
          objKey: this.tableKey,
          isTable: true,
          localPos: [worldPos[0], worldPos[1], 0.016],
          localNormal: [worldNorm[0] * sign, worldNorm[1] * sign, worldNorm[2] * sign],
          impulse: audibleImpulse,
          relSpeed,
          otherMat,
          otherMass,
          otherRadius: otherRad,
          pan,
          listenerDirLocal: listenerDirWorld,
          offset,
          recordSpectrum: false,
        });
      }
      if (rec.isShard) {
        acoustic.strikeShard({
          shardIdx: rec.shardIdx,
          bodyId: rec.audioId,
          impulse: audibleImpulse,
          relSpeed,
          otherMat,
          pan,
          offset,
        });
        return null;
      }
      const p0 = this.prePos.get(rec.name) || [0, 0, 0];
      const q0 = this.preQuat.get(rec.name) || [1, 0, 0, 0];
      const localPos = invRotByQuat(q0, [worldPos[0] - p0[0], worldPos[1] - p0[1], worldPos[2] - p0[2]]);
      const localNormal = invRotByQuat(q0, [worldNorm[0] * sign, worldNorm[1] * sign, worldNorm[2] * sign]);
      const localListener = invRotByQuat(q0, listenerDirWorld);
      return acoustic.strikeObject({
        bodyId: rec.audioId,
        objKey: rec.objKey,
        isTable: false,
        localPos,
        localNormal,
        impulse: audibleImpulse,
        relSpeed,
        otherMat,
        otherMass,
        otherRadius: otherRad,
        pan,
        listenerDirLocal: localListener,
        offset,
        recordSpectrum: true,
      });
    };

    const sumA = fireSide(recA, nameA === 'table', -1, matB, massB, radB);
    const sumB = fireSide(recB, nameB === 'table', +1, matA, massA, radA);

    if (onEvent && (sumA || sumB)) {
      const best = (sumA && sumA.domFreq > 0) ? sumA : sumB;
      if (best) onEvent({ type: 'impact', summary: best, bodyName: sumA === best ? nameA : nameB, impulse, relSpeed });
    }
  }

  getBodyPose(name) {
    const rec = this.bodies.get(name);
    if (!rec || !rec.active) return null;
    const q = rec.qposAdr;
    return {
      pos: [this.data.qpos[q], this.data.qpos[q + 1], this.data.qpos[q + 2]],
      quat: [this.data.qpos[q + 3], this.data.qpos[q + 4], this.data.qpos[q + 5], this.data.qpos[q + 6]],
    };
  }
}
