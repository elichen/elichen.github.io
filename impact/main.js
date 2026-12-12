// Impact — Main Application Controller
// Connects Three.js PBR studio, MuJoCo 500 Hz physics, 48 kHz AudioWorklet
// synthesizer, Neural Real-to-Sim Calibrator, and RealImpact blind A/B test.

import { StudioRenderer, threePosToMj } from './render.js';
import loadMujoco from './vendor/mujoco-3.14.0/mujoco.js';
import { PhysicsWorld, SCENES } from './physics.js?v=3';
import { AcousticEngine, NeuralCalibrator, STRIKERS } from './audio.js';

const $ = (id) => document.getElementById(id);

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

function sliceBin(buf, info) {
  if (!info || !info.length) return new Float32Array(0);
  if (info.dtype === 'float32') return new Float32Array(buf, info.offset, info.length);
  if (info.dtype === 'uint32') return new Uint32Array(buf, info.offset, info.length);
  if (info.dtype === 'uint8') return new Uint8Array(buf, info.offset, info.length);
  if (info.dtype === 'float16') {
    const raw = new Uint16Array(buf, info.offset, info.length);
    const out = new Float32Array(info.length);
    for (let i = 0; i < info.length; i++) out[i] = halfToFloat(raw[i]);
    return out;
  }
  return new Float32Array(0);
}

function unpackFem(meta, binBuf) {
  for (const obj of Object.values(meta.objects)) {
    obj._meshPos = sliceBin(binBuf, obj.mesh_pos);
    obj._meshTris = sliceBin(binBuf, obj.mesh_tris);
    obj._meshVmat = sliceBin(binBuf, obj.mesh_vmat);
    obj._probePos = sliceBin(binBuf, obj.probe_pos);
    obj._probeModes = sliceBin(binBuf, obj.probe_modes);
    obj._visModes = sliceBin(binBuf, obj.vis_modes);
    obj._freqs = Float32Array.from(obj.freqs || []);
    obj._gammas = Float32Array.from(obj.gammas || []);
    obj._ffatRms = Float32Array.from(obj.ffat_rms || []);
    obj._ffatRe = Float32Array.from((obj.ffat_re || []).flat());
    obj._ffatIm = Float32Array.from((obj.ffat_im || []).flat());
  }
  for (const tbl of Object.values(meta.tables)) {
    tbl._probePos = sliceBin(binBuf, tbl.probe_pos);
    tbl._probeModes = sliceBin(binBuf, tbl.probe_modes);
    tbl._freqs = Float32Array.from(tbl.freqs || []);
    tbl._gammas = Float32Array.from(tbl.gammas || []);
    tbl._ffatRms = Float32Array.from(tbl.ffat_rms || []);
    tbl._ffatRe = Float32Array.from((tbl.ffat_re || []).flat());
    tbl._ffatIm = Float32Array.from((tbl.ffat_im || []).flat());
  }
  for (const sh of meta.shards || []) {
    sh._meshPos = sliceBin(binBuf, sh.mesh_pos);
    sh._meshTris = sliceBin(binBuf, sh.mesh_tris);
    sh._freqs = Float32Array.from(sh.freqs || []);
    sh._gammas = Float32Array.from(sh.gammas || []);
    sh._ffatRms = Float32Array.from(sh.ffat_rms || []);
    sh._modeRms = Float32Array.from(sh.mode_rms || []);
  }
  return meta;
}

const state = {
  tool: 'strike',     // 'strike' | 'scrape' | 'grab'
  striker: 'steel',
  table: 'table_oak',
  scene: 'showcase',
  strikeVel: 1.4,
  useNeural: true,
  usePan: true,
  showHeatmap: false,
  roomMix: 0.24,
  ready: false,
  scraping: false,
  lastScrapePt: null,
  lastScrapeT: 0,
  grabY: 0.14,
};

const renderer = new StudioRenderer($('viewport'));
const physics = new PhysicsWorld();
const acoustic = new AcousticEngine();

const setStatus = (t) => { $('status').textContent = t; };
const setEvent = (t) => { $('event-badge').textContent = t; };

// ---- Telemetry rendering (Oscilloscope + Excited 3D Eigenmode Spectrum) ----

const scopeCanvas = $('scope');
const scopeCtx = scopeCanvas.getContext('2d');
const specCanvas = $('spectrum');
const specCtx = specCanvas.getContext('2d');

function drawScope(meter) {
  const w = scopeCanvas.width, h = scopeCanvas.height;
  scopeCtx.fillStyle = '#ffffff';
  scopeCtx.fillRect(0, 0, w, h);
  // Hairline center axis
  scopeCtx.strokeStyle = '#e5e5e5';
  scopeCtx.lineWidth = 1;
  scopeCtx.beginPath();
  scopeCtx.moveTo(0, h / 2);
  scopeCtx.lineTo(w, h / 2);
  scopeCtx.stroke();

  const buf = meter.scope;
  if (!buf || !buf.length) return;
  scopeCtx.strokeStyle = '#0f0e12';
  scopeCtx.lineWidth = 1.4;
  scopeCtx.beginPath();
  for (let i = 0; i < buf.length; i++) {
    const x = (i / (buf.length - 1)) * w;
    const y = h * 0.5 - Math.max(-1, Math.min(1, buf[i] * 1.4)) * (h * 0.44);
    if (i === 0) scopeCtx.moveTo(x, y);
    else scopeCtx.lineTo(x, y);
  }
  scopeCtx.stroke();

  const db = meter.peak > 1e-5 ? (20 * Math.log10(meter.peak)).toFixed(1) : '-∞';
  $('meter-modes').textContent = `${meter.activeModes} modes`;
  $('meter-db').textContent = `${db} db`;
  $('scope-peak').textContent = meter.peak.toFixed(3);
}

function drawSpectrum() {
  const w = specCanvas.width, h = specCanvas.height;
  specCtx.fillStyle = '#ffffff';
  specCtx.fillRect(0, 0, w, h);
  const s = acoustic.lastSpectrum;
  if (!s || !s.freqs || !s.freqs.length) return;

  const K = s.freqs.length;
  let maxA = 1e-9;
  for (let k = 0; k < K; k++) maxA = Math.max(maxA, Math.abs(s.amps[k]));

  const fMin = Math.log10(80);
  const fMax = Math.log10(18000);
  // Subtle log-frequency grid (100, 1k, 10k Hz)
  specCtx.strokeStyle = '#ececec';
  specCtx.lineWidth = 1;
  for (const gf of [100, 300, 1000, 3000, 10000]) {
    const gx = ((Math.log10(gf) - fMin) / (fMax - fMin)) * (w - 20) + 10;
    specCtx.beginPath();
    specCtx.moveTo(gx, 4);
    specCtx.lineTo(gx, h - 14);
    specCtx.stroke();
  }

  for (let k = 0; k < K; k++) {
    const f = s.freqs[k];
    if (f < 80 || f > 18000) continue;
    const x = ((Math.log10(f) - fMin) / (fMax - fMin)) * (w - 20) + 10;
    const norm = Math.pow(Math.abs(s.amps[k]) / maxA, 0.55);
    const barH = norm * (h - 22);
    specCtx.strokeStyle = k === s.domMode ? '#f05a24' : '#0f0e12';
    specCtx.lineWidth = k === s.domMode ? 2.5 : 1.5;
    specCtx.beginPath();
    specCtx.moveTo(x, h - 14);
    specCtx.lineTo(x, h - 14 - barH);
    specCtx.stroke();
  }

  // Axis labels
  specCtx.fillStyle = '#767676';
  specCtx.font = '9px "IBM Plex Mono", monospace';
  specCtx.fillText('100 hz', 10, h - 3);
  specCtx.fillText('1 khz', w * 0.46, h - 3);
  specCtx.fillText('10 khz', w - 44, h - 3);

  $('spec-info').textContent = `${s.label.toLowerCase()} · ${Math.round(s.domFreq)} hz · Q=${Math.round(s.domQ)} · τ=${s.tauMs.toFixed(2)} ms`;
}

// ---- Load all Colab-generated FEM + RealImpact neural assets ----

const MODEL_BASE = 'https://huggingface.co/elichen77/personal-site-models/resolve/1ba04790c63b9e634fef5680fab4eb2c2bf874be/impact/model/';

async function loadModelFile(name) {
  try {
    const response = await fetch(MODEL_BASE + name);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await (name.endsWith('.json') ? response.json() : response.arrayBuffer());
  } catch (cause) {
    throw new Error(`${name} (${cause.message})`, { cause });
  }
}

async function loadAllAssets() {
  setStatus('loading physics, acoustic models and recordings…');
  // Start the runtime's own streaming fetch alongside the models. A separate
  // preload can download the WASM twice in WebKit.
  const [mj, femMeta, femBin, calMeta, calBin, refMeta, refBin] = await Promise.all([
    loadMujoco(),
    loadModelFile('objects_fem.json'), loadModelFile('objects_fem.bin'),
    loadModelFile('calibrator.json'), loadModelFile('calibrator.bin'),
    loadModelFile('real_refs.json'), loadModelFile('real_refs.bin'),
  ]);

  setStatus('initializing the physics simulation…');
  const fem = unpackFem(femMeta, femBin);
  const cal = new NeuralCalibrator(calMeta, calBin);
  acoustic.setAssets(fem, cal, refMeta, refBin);
  physics.init(fem, mj);

  // Register all Three.js meshes once, then show/hide per scene
  renderer.clearBodies();
  for (const rec of physics.bodies.values()) {
    if (!rec.isShard) {
      renderer.registerBody(rec.name, rec.objKey, fem.objects[rec.objKey]);
    }
  }
  renderer.registerShards(fem.shards);

  populateSpecTable(fem);
  populateRealImpactAB(refMeta);
  syncMeshesFromPhysics();
  state.ready = true;
  document.querySelector('.te-deck').inert = false;
  setEvent('ready · click any object to enable audio');
  setStatus(`ready · ${Object.keys(fem.objects).length} fem objects + ${fem.shards.length} shards + realimpact neural calibrator`);
}

function syncMeshesFromPhysics() {
  for (const rec of physics.bodies.values()) {
    const pose = physics.getBodyPose(rec.name);
    if (rec.isShard) {
      renderer.setShardPose(rec.shardIdx, pose ? pose.pos : [0, 0, -5], pose ? pose.quat : [1, 0, 0, 0], Boolean(pose));
    } else {
      renderer.setBodyPose(rec.name, pose ? pose.pos : [0, 0, -5], pose ? pose.quat : [1, 0, 0, 0], Boolean(pose));
    }
  }
}

// ---- Spec Table & RealImpact Blind A/B UI ----

function populateSpecTable(fem) {
  const tbody = $('spec-tbody');
  tbody.replaceChildren();
  for (const [key, o] of Object.entries(fem.objects)) {
    const tr = document.createElement('tr');
    const fund = o.n_modes > 0 ? `${Math.round(o.freqs[0])} hz` : 'ultrasonic (pan)';
    const tensorDesc = o.materials.length > 1
      ? `coupled ${o.materials.join(' + ')}`
      : (fem.materials[o.materials[0]]?.kind === 'orthotropic' ? 'orthotropic oak (6×6)' : `isotropic ${o.materials[0]}`);
    tr.innerHTML = `
      <td>${o.label.toLowerCase()}</td>
      <td>${tensorDesc}</td>
      <td class="num">${o.n_tets} (${o.solver === 'axisym_p2' ? 'p2 mer' : 'p2 tet'})</td>
      <td class="num">${o.n_modes}</td>
      <td class="num">${fund}</td>
      <td class="num">${(o.mass * 1000).toFixed(1)} g</td>`;
    tbody.append(tr);
  }
}

const blind = { active: false, refIdx: 0, isReal: false, right: 0, total: 0 };

function populateRealImpactAB(refMeta) {
  const grid = $('ab-cards');
  grid.replaceChildren();
  refMeta.refs.forEach((ref, i) => {
    const card = document.createElement('div');
    card.className = 'ab-card';
    card.innerHTML = `
      <div class="ab-card-head">
        <div class="ab-card-title">${ref.title}</div>
        <span class="ab-card-mat">${ref.material}</span>
      </div>
      <div class="ab-card-meta">
        held-out object · model scores<br>
        mr-stft: ${ref.mr_stft_base.toFixed(2)} (raw) → <strong>${ref.mr_stft_neural.toFixed(2)}</strong> (neural)<br>
        log-γ mae: ${ref.log_gamma_base.toFixed(2)} → <strong>${ref.log_gamma_neural.toFixed(2)}</strong>
      </div>
      <div class="ab-buttons">
        <button type="button" class="te-pad accent-black" data-play-real="${i}"><span>real mic</span></button>
        <button type="button" class="te-pad accent-orange" data-play-sim="${i}"><span>live synth</span></button>
      </div>
      <button type="button" class="te-pad" data-play-raw="${i}" style="min-height:30px;font-size:11.5px">
        <span>raw rayleigh damping</span>
      </button>`;
    grid.append(card);
  });

  grid.addEventListener('click', async (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    if (btn.dataset.playReal !== undefined) {
      const idx = +btn.dataset.playReal;
      if (await acoustic.playRealRef(idx)) setEvent(`real stanford mic · ${refMeta.refs[idx].title}`);
    } else if (btn.dataset.playSim !== undefined) {
      const idx = +btn.dataset.playSim;
      if (await acoustic.playSimRef(idx, true)) setEvent(`live neural synth · ${refMeta.refs[idx].title}`);
    } else if (btn.dataset.playRaw !== undefined) {
      const idx = +btn.dataset.playRaw;
      if (await acoustic.playSimRef(idx, false)) setEvent(`raw rayleigh damping · ${refMeta.refs[idx].title}`);
    }
  });

  $('blind-play').addEventListener('click', async () => {
    if (!refMeta.refs.length) return;
    if (!blind.active) {
      blind.active = true;
      blind.refIdx = Math.floor(Math.random() * refMeta.refs.length);
      blind.isReal = Math.random() < 0.5;
      $('blind-real').disabled = false;
      $('blind-sim').disabled = false;
    }
    const r = refMeta.refs[blind.refIdx];
    const played = await (blind.isReal ? acoustic.playRealRef(blind.refIdx) : acoustic.playSimRef(blind.refIdx, true));
    if (!played || !blind.active) return;
    $('blind-status').textContent = `playing: ${r.title} — real stanford recording or live simulation? (click play to replay)`;
  });

  const judgeBlind = (guessReal) => {
    if (!blind.active) return;
    blind.total++;
    const correct = guessReal === blind.isReal;
    if (correct) blind.right++;
    const r = refMeta.refs[blind.refIdx];
    const truth = blind.isReal ? 'real stanford recording' : 'live browser simulation';
    $('blind-status').textContent = `${correct ? 'correct' : 'fooled!'} — that was the ${truth} (${r.title}).`;
    $('blind-score').textContent = `${blind.right} / ${blind.total}`;
    blind.active = false;
    $('blind-real').disabled = true;
    $('blind-sim').disabled = true;
  };
  $('blind-real').addEventListener('click', () => judgeBlind(true));
  $('blind-sim').addEventListener('click', () => judgeBlind(false));
}

// ---- Pointer Interaction (Tap / Scrape & Rim-Sing / Grab & Toss) ----

const canvas = $('viewport');
let pointerDown = false;
let activePointerId = null;

canvas.addEventListener('contextmenu', (e) => e.preventDefault());

canvas.addEventListener('pointerdown', async (e) => {
  if (!state.ready || e.button !== 0) return;
  await acoustic.ensureRunning();
  pointerDown = true;
  activePointerId = e.pointerId;
  canvas.setPointerCapture(e.pointerId);

  const hit = renderer.pick(e.clientX, e.clientY, true);
  if (!hit) return;

  if (state.tool === 'strike') {
    const striker = STRIKERS[state.striker];
    const v = state.strikeVel;
    const isTable = hit.userData.isTable;
    const objKey = isTable ? state.table : hit.userData.objKey;
    const rec = isTable ? null : physics.bodies.get(hit.userData.bodyName);
    const bodyId = isTable ? 1 : (rec ? rec.audioId : 10);
    const massA = isTable ? 12.0 : (rec ? rec.mass : 0.25);
    const effM = (massA * striker.mass) / (massA + striker.mass);
    const impulse = effM * v * 1.65;

    const sum = acoustic.strikeObject({
      bodyId,
      objKey,
      isTable,
      localPos: hit.localPosMj,
      localNormal: hit.localNormMj,
      impulse,
      relSpeed: v,
      otherMat: striker,
      otherMass: striker.mass,
      otherRadius: striker.radius,
      pan: hit.pan,
      listenerDirLocal: renderer.getListenerDirMj(),
    });

    renderer.triggerRipple(hit.pointWorld, hit.normalWorld);
    if (!isTable && rec) {
      physics.applyUserTapImpulse(rec.name, threePosToMj(hit.pointWorld), threePosToMj(hit.normalWorld), impulse);
      if (sum) renderer.exciteModeVisual(rec.name, sum.domMode, Math.min(1, v / 2.0));
    }
    if (sum) {
      setEvent(`tap · ${striker.name.toLowerCase()} → ${sum.label.toLowerCase()} (${sum.material.toLowerCase()}) · ${Math.round(sum.domFreq)} hz`);
      drawSpectrum();
    }
  } else if (state.tool === 'scrape') {
    state.scraping = true;
    state.lastScrapePt = hit.pointWorld.clone();
    state.lastScrapeT = performance.now() / 1000;
  } else if (state.tool === 'grab') {
    if (!hit.userData.isTable && !hit.userData.isShard) {
      physics.grabBody = hit.userData.bodyName;
      state.grabY = Math.max(0.11, hit.pointWorld.y + 0.05);
      const p = renderer.pickHorizontalPlane(e.clientX, e.clientY, state.grabY);
      if (p) physics.grabTargetMj = threePosToMj(p);
      setEvent(`grabbed ${hit.userData.objKey.replace('_', ' ')} — drag & release to drop or toss`);
    }
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (!pointerDown || e.pointerId !== activePointerId || !state.ready) return;

  if (state.tool === 'grab' && physics.grabBody) {
    const p = renderer.pickHorizontalPlane(e.clientX, e.clientY, state.grabY);
    if (p) {
      // Clamp within extended bench reach
      p.x = Math.max(-0.32, Math.min(0.32, p.x));
      p.z = Math.max(-0.26, Math.min(0.26, p.z));
      physics.grabTargetMj = threePosToMj(p);
    }
  } else if (state.tool === 'scrape' && state.scraping) {
    const hit = renderer.pick(e.clientX, e.clientY, true);
    const now = performance.now() / 1000;
    const dt = Math.max(0.004, now - state.lastScrapeT);
    if (hit && state.lastScrapePt) {
      const speed = Math.min(2.2, hit.pointWorld.distanceTo(state.lastScrapePt) / dt);
      const isTable = hit.userData.isTable;
      const objKey = isTable ? state.table : hit.userData.objKey;
      const rec = isTable ? null : physics.bodies.get(hit.userData.bodyName);
      // Detect circling near the upper rim of the wine glass or composite goblet -> Stribeck singing!
      const isGlassVessel = objKey === 'wine_glass' || objKey === 'composite_goblet';
      const nearRim = isGlassVessel && hit.localPosMj[2] > 0.045;
      acoustic.updateScrape({
        channel: 0,
        active: speed > 0.006,
        bodyId: isTable ? 1 : (rec ? rec.audioId : 10),
        objKey,
        localPos: hit.localPosMj,
        speed,
        normalForce: 1.6,
        otherMat: STRIKERS[state.striker],
        pan: hit.pan,
        singing: nearRim,
      });
      if (speed > 0.02) {
        renderer.triggerRipple(hit.pointWorld, hit.normalWorld);
        setEvent(nearRim
          ? `singing rim · stribeck stick-slip on m=2 doublet (${Math.round(acoustic.fem.objects[objKey].freqs[acoustic.fem.objects[objKey].rim_doublet[0] || 0])} hz)`
          : `scraping · ${STRIKERS[state.striker].name.toLowerCase()} across ${objKey.replace('_', ' ')} (${speed.toFixed(2)} m/s)`);
      }
      state.lastScrapePt = hit.pointWorld.clone();
      state.lastScrapeT = now;
    } else {
      acoustic.updateScrape({ channel: 0, active: false });
    }
  }
});

const endPointer = (e) => {
  if (!pointerDown || (e && e.pointerId !== activePointerId)) return;
  pointerDown = false;
  activePointerId = null;
  if (state.scraping) {
    state.scraping = false;
    acoustic.updateScrape({ channel: 0, active: false });
  }
  if (physics.grabBody) {
    setEvent(`released ${physics.grabBody.replace('_', ' ')}`);
    physics.grabBody = null;
  }
};
canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);

// ---- UI Control Wiring ----

function bindToggleGroup(containerId, attr, onSelect) {
  const el = $(containerId);
  el.addEventListener('click', async (e) => {
    const btn = e.target.closest('button');
    if (!btn || !btn.dataset[attr]) return;
    await acoustic.ensureRunning();
    for (const b of el.querySelectorAll('button')) {
      b.setAttribute('aria-pressed', String(b === btn));
    }
    onSelect(btn.dataset[attr]);
  });
}

bindToggleGroup('scene-buttons', 'scene', (sceneKey) => {
  state.scene = sceneKey;
  acoustic.clearAll();
  physics.loadScene(sceneKey);
  syncMeshesFromPhysics();
  setEvent(`scene · ${SCENES[sceneKey].label.toLowerCase()}`);
});

bindToggleGroup('tool-buttons', 'tool', (tool) => {
  state.tool = tool;
  acoustic.clearScrapes();
  physics.grabBody = null;
  canvas.style.cursor = tool === 'grab' ? 'grab' : 'crosshair';
  const hints = {
    strike: 'click any object or tabletop to strike · right-drag to orbit · scroll to zoom',
    scrape: 'drag smoothly across any surface to scrape · circle the wine glass rim to make it sing',
    grab: 'left-drag any object to lift, swirl, drop, or toss onto the bench · drop wine glass high to shatter',
  };
  $('stage-hint').textContent = hints[tool];
});

bindToggleGroup('striker-buttons', 'striker', (s) => {
  state.striker = s;
  setEvent(`striker · ${STRIKERS[s].name.toLowerCase()} (E=${(STRIKERS[s].E / 1e9).toFixed(1)} gpa)`);
});

bindToggleGroup('table-buttons', 'table', (t) => {
  state.table = t;
  physics.tableKey = t;
  renderer.setTableMaterial(t);
  setEvent(`tabletop · ${acoustic.fem.tables[t].label.toLowerCase()}`);
});

$('btn-pour').addEventListener('click', async () => {
  if (!state.ready) return;
  await acoustic.ensureRunning();
  physics.pourMarbles();
  setEvent('pouring 12 steel bearings & glass marbles…');
});

$('btn-drop-glass').addEventListener('click', async () => {
  if (!state.ready) return;
  await acoustic.ensureRunning();
  physics.dropWineGlass();
  setEvent('dropping crystal wine glass from 44 cm…');
});

$('btn-shatter').addEventListener('click', async () => {
  if (!state.ready) return;
  await acoustic.ensureRunning();
  const ok = physics.shatterWineGlass(acoustic, renderer.getListenerDirMj(), 1.25);
  if (ok) setEvent('shattered crystal wine glass into 22 independently ringing 3d p2 shards');
});

$('btn-reset').addEventListener('click', async () => {
  if (!state.ready) return;
  acoustic.clearAll();
  physics.loadScene(state.scene);
  syncMeshesFromPhysics();
  setEvent('bench reset');
});

$('tog-neural').addEventListener('click', (e) => {
  state.useNeural = !state.useNeural;
  e.currentTarget.setAttribute('aria-pressed', String(state.useNeural));
  acoustic.setConfig({ useNeural: state.useNeural });
  setEvent(state.useNeural ? 'realimpact neural calibrator enabled' : 'raw uncalibrated rayleigh fem');
});

$('tog-pan').addEventListener('click', (e) => {
  state.usePan = !state.usePan;
  e.currentTarget.setAttribute('aria-pressed', String(state.usePan));
  acoustic.setConfig({ usePan: state.usePan });
  setEvent(state.usePan ? 'pan acceleration noise + hertzian transient on' : 'pure modal resonators only');
});

$('tog-modes').addEventListener('click', (e) => {
  state.showHeatmap = !state.showHeatmap;
  e.currentTarget.setAttribute('aria-pressed', String(state.showHeatmap));
  renderer.setShowHeatmap(state.showHeatmap);
});

$('strike-vel').addEventListener('input', (e) => {
  state.strikeVel = +e.target.value;
  $('vel-out').textContent = `${state.strikeVel.toFixed(2)} m/s`;
});

$('room-mix').addEventListener('input', (e) => {
  state.roomMix = +e.target.value;
  $('room-out').textContent = `${Math.round(state.roomMix * 100)}%`;
  acoustic.setConfig({ roomMix: state.roomMix });
});

// Keyboard shortcuts (P = pour, D = drop glass, S = shatter, R = reset)
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const k = e.key.toLowerCase();
  if (k === 'p') $('btn-pour').click();
  else if (k === 'd') $('btn-drop-glass').click();
  else if (k === 's') $('btn-shatter').click();
  else if (k === 'r') $('btn-reset').click();
});

acoustic.onMeter = (m) => drawScope(m);

// ---- Main 60 Hz Render + 500 Hz MuJoCo Physics Loop ----

let lastFrame = performance.now() / 1000;
let accum = 0;

function tick() {
  const now = performance.now() / 1000;
  const dt = Math.min(0.04, Math.max(0.001, now - lastFrame));
  lastFrame = now;

  if (state.ready) {
    accum += dt;
    const maxSub = 10; // cap substeps if tab paused
    let nSub = Math.min(maxSub, Math.floor(accum / physics.dt));
    if (nSub > 0) {
      accum -= nSub * physics.dt;
      if (accum > 0.03) accum = 0;
      physics.step(nSub, acoustic, renderer.getListenerDirMj(), (ev) => {
        if (ev.type === 'shatter') {
          setEvent(`impact fracture · shattered into 22 ringing 3d shards (J=${ev.impulse.toFixed(2)} n·s)`);
        } else if (ev.type === 'impact' && ev.summary) {
          renderer.exciteModeVisual(ev.bodyName, ev.summary.domMode, Math.min(1, ev.relSpeed / 2.2));
          drawSpectrum();
        }
      });
      syncMeshesFromPhysics();
    }
  }

  renderer.render(dt);
  requestAnimationFrame(tick);
}

window.impact = { renderer, physics, acoustic, state };
await loadAllAssets();
requestAnimationFrame(tick);
