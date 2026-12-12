// Impact — Main Application Controller
// Connects Three.js PBR studio, MuJoCo 500 Hz physics, 48 kHz AudioWorklet
// synthesizer, Neural Real-to-Sim Calibrator, and RealImpact blind A/B test.

import { StudioRenderer, threePosToMj } from './render.js?v=4';
import loadMujoco from './vendor/mujoco-3.14.0/mujoco.js';
import { PhysicsWorld, SCENES } from './physics.js?v=4';
import { AcousticEngine, NeuralCalibrator, STRIKERS } from './audio.js?v=4';
import { setupListening } from './listening.js';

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
  grabPlaneY: 0,
  grabOffset: null,
};

const renderer = new StudioRenderer($('viewport'), $('view-frame'));
const physics = new PhysicsWorld();
const acoustic = new AcousticEngine();

const setStatus = (t) => { $('status').textContent = t; };

let eventTimer;
function setEvent(message, duration = 2200) {
  const badge = $('event-badge');
  if (badge.textContent !== message) badge.textContent = message;
  badge.hidden = false;
  clearTimeout(eventTimer);
  eventTimer = setTimeout(() => { badge.hidden = true; }, duration);
}

// The small scope shows the actual worklet output. Expand it to inspect
// the resonances of the last strike, even once the sound has died away.
const scope = $('scope').getContext('2d');
const spectrum = $('spectrum').getContext('2d');
let quiet = false;
let displayedSpectrum = null;

function drawScope({ scope: samples, peak, activeModes }) {
  const silent = peak < 1e-5;
  if (silent && quiet && !activeModes) return;
  quiet = silent && !activeModes;
  const { width, height } = scope.canvas;
  const mid = height / 2;
  scope.clearRect(0, 0, width, height);
  scope.fillStyle = '#69696d';
  for (let i = 0; i <= 50; i++) {
    const h = i % 5 === 0 ? 20 : 7;
    scope.fillRect(Math.round((width - 2) * i / 50), mid - h / 2, 2, h);
  }
  scope.strokeStyle = '#ff713f';
  scope.lineWidth = 2.6;
  scope.beginPath();
  // A compressive display scale keeps quiet tails visible.
  const gain = 3.2 / Math.sqrt(Math.max(0.002, peak));
  for (let i = 0; i < samples.length; i++) {
    const y = mid - Math.tanh(samples[i] * gain) * mid;
    scope.lineTo(width * i / (samples.length - 1), y);
  }
  scope.stroke();
  $('meter-modes').textContent = activeModes + ' modes';
  $('meter-db').textContent = (silent ? '−∞' : (20 * Math.log10(peak)).toFixed(1)) + ' dB';
  $('scope-peak').textContent = peak.toFixed(3);
}

function drawSpectrum() {
  const ctx = spectrum;
  const { width, height } = ctx.canvas;
  const floor = height - 32;
  const xAt = f => 8 + (width - 16) * Math.log(f / 80) / Math.log(18000 / 80);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '21px "IBM Plex Mono", monospace';
  ctx.textAlign = 'center';
  for (const hz of [100, 300, 1000, 3000, 10000]) {
    const x = xAt(hz);
    ctx.fillStyle = '#414145';
    ctx.fillRect(x, 5, 1.5, floor);
    ctx.fillStyle = '#aaaab0';
    const label = hz < 1000 ? hz + ' Hz' : hz / 1000 + ' kHz';
    const margin = ctx.measureText(label).width / 2 + 2;
    ctx.fillText(label, Math.max(margin, Math.min(x, width - margin)), height - 3);
  }

  const hit = acoustic.lastSpectrum;
  displayedSpectrum = hit;
  if (!hit) {
    $('spec-info').textContent = 'Strike an object to see its resonances.';
    return;
  }
  const max = Math.max(1e-9, ...hit.amps.map(Math.abs));
  hit.freqs.forEach((f, k) => {
    if (f < 80 || f > 18000) return;
    const h = (floor - 5) * (Math.abs(hit.amps[k]) / max) ** 0.55;
    ctx.fillStyle = k === hit.domMode ? '#ff6734' : '#e4e4e6';
    ctx.fillRect(xAt(f), floor - h, k === hit.domMode ? 5 : 2.5, h);
  });
  $('spec-info').textContent = hit.label + ' · ' + Math.round(hit.domFreq) + ' Hz\n' +
    'Q ' + Math.round(hit.domQ) + ' · Contact ' + hit.tauMs.toFixed(2) + ' ms';
}

// Keep plot labels at the same readable size as the panel changes shape.
new ResizeObserver(([entry]) => {
  const { width, height } = entry.contentRect;
  if (!width || !height) return;
  spectrum.canvas.width = Math.round(2 * width);
  spectrum.canvas.height = Math.round(2 * height);
  drawSpectrum();
}).observe(spectrum.canvas);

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
  setStatus('Loading acoustic models…');
  // Start the runtime's own streaming fetch alongside the models. A separate
  // preload can download the WASM twice in WebKit.
  const [mj, femMeta, femBin, calMeta, calBin, refMeta, refBin] = await Promise.all([
    loadMujoco(),
    loadModelFile('objects_fem.json'), loadModelFile('objects_fem.bin'),
    loadModelFile('calibrator.json'), loadModelFile('calibrator.bin'),
    loadModelFile('real_refs.json'), loadModelFile('real_refs.bin'),
  ]);

  setStatus('Setting up the bench…');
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
  setupListening(acoustic);
  // Narrow layouts stack each object's measurements under its name.
  for (const table of document.querySelectorAll('.scroll-table table')) {
    const labels = table.tHead.rows[0].cells;
    for (const row of table.tBodies[0].rows) {
      for (const cell of row.cells) cell.dataset.label = labels[cell.cellIndex].textContent;
    }
  }
  syncMeshesFromPhysics();
  renderer.resetView(state.scene);
  renderer.render(0);
  drawScope(acoustic.lastMeter);
  drawSpectrum();
  setStatus('Ready');
  $('retry-load').hidden = true;
  $('loading').hidden = true;
  $('open-listening').disabled = false;
  $('mute').disabled = false;
  document.querySelector('.controls').inert = false;
  state.ready = true;
}

function syncMeshesFromPhysics() {
  for (const rec of physics.bodies.values()) {
    renderer.setPose(rec, physics.getBodyPose(rec.name));
  }
}

function populateSpecTable(fem) {
  const tbody = $('spec-tbody');
  for (const obj of Object.values(fem.objects)) {
    const row = tbody.insertRow();
    const material = obj.materials.length > 1
      ? 'Coupled ' + obj.materials.join(' + ')
      : fem.materials[obj.materials[0]]?.kind === 'orthotropic'
        ? 'Orthotropic oak (6×6)' : 'Isotropic ' + obj.materials[0];
    const elements = obj.n_tets + (obj.solver === 'axisym_p2' ? ' P2 mer.' : ' P2 tet.');
    const frequency = obj.n_modes ? Math.round(obj.freqs[0]) + ' Hz' : 'Ultrasonic';
    const mass = (obj.mass * 1000).toFixed(1) + ' g';
    for (const value of [obj.label, material, elements, obj.n_modes, frequency, mass]) {
      row.insertCell().textContent = value;
    }
  }
}

// ---- Playing the bench ----
const canvas = $('viewport');
let activePointerId = null;
let pendingTouch = null;
let nextObject = 0;

async function startSound() {
  try {
    await acoustic.ensureRunning();
    return true;
  } catch (error) {
    console.error('Could not start the audio engine', error);
    setEvent('Sound is unavailable. Try reloading the bench.', 5000);
    return false;
  }
}

async function strike(hit) {
  if (!await startSound()) return;
  const { isTable, bodyName } = hit.userData;
  const rec = isTable ? null : physics.bodies.get(bodyName);
  if (rec && !rec.active) return;
  const striker = STRIKERS[state.striker];
  const v = state.strikeVel;
  const mass = rec?.mass ?? 12;
  const impulse = mass * striker.mass / (mass + striker.mass) * v * 1.65;
  const sum = acoustic.strikeObject({
    bodyId: rec?.audioId ?? 1,
    objKey: isTable ? state.table : hit.userData.objKey,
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
  if (rec) {
    physics.applyUserTapImpulse(rec.name, threePosToMj(hit.pointWorld), threePosToMj(hit.normalWorld), impulse);
    if (sum) renderer.exciteModeVisual(rec.name, sum.domMode, Math.min(1, v / 2));
  }
  if (sum) {
    const frequency = sum.domFreq ? '  ·  ' + Math.round(sum.domFreq) + ' Hz' : '';
    setEvent(striker.name + '  →  ' + sum.label + frequency);
    drawSpectrum();
  }
}

function endPointer(event) {
  if (event && event.pointerId !== activePointerId) return;
  if (event?.type === 'pointerup' && pendingTouch) strike(pendingTouch);
  pendingTouch = null;
  activePointerId = null;
  if (state.scraping) {
    state.scraping = false;
    acoustic.updateScrape({ channel: 0, active: false });
  }
  if (physics.grabBody) {
    physics.grabBody = null;
    state.grabOffset = null;
    canvas.style.cursor = 'grab';
  }
}

canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('pointerdown', e => {
  if (!state.ready || e.button !== 0) return;
  if (!e.isPrimary) {
    // Two fingers belong to OrbitControls. Don't also drag or hit an object.
    endPointer();
    return;
  }
  const hit = renderer.pick(e.clientX, e.clientY, state.tool !== 'grab');
  if (!hit) return;
  activePointerId = e.pointerId;
  canvas.setPointerCapture(e.pointerId);
  if (state.tool === 'strike') {
    if (e.pointerType === 'touch') pendingTouch = hit;
    else strike(hit);
    return;
  }
  startSound();
  if (state.tool === 'scrape') {
    state.scraping = true;
    state.lastScrapePt = hit.pointWorld;
    state.lastScrapeT = performance.now() / 1000;
  } else {
    // Lift straight up. Preserve the pointer's offset from the object center
    // so grabbing the edge doesn't pull the object across the tabletop.
    const target = hit.mesh.position.clone();
    target.y = Math.max(0.11, target.y + 0.06);
    state.grabPlaneY = hit.pointWorld.y;
    state.grabOffset = target.clone().sub(hit.pointWorld);
    physics.grabBody = hit.userData.bodyName;
    physics.grabTargetMj = threePosToMj(target);
    canvas.style.cursor = 'grabbing';
    setEvent('Release to drop or toss the object');
  }
});

function updateCursor(event) {
  if (!state.ready || event.pointerType !== 'mouse') return;
  if (event.buttons === 2) {
    canvas.style.cursor = 'grabbing';
    return;
  }
  const hit = renderer.pick(event.clientX, event.clientY, state.tool !== 'grab');
  const cursor = state.tool === 'grab' ? 'grab' : 'crosshair';
  canvas.style.cursor = hit ? cursor : 'default';
}

canvas.addEventListener('pointermove', e => {
  if (activePointerId === null) return updateCursor(e);
  if (e.pointerId !== activePointerId) return;
  if (physics.grabBody) {
    const p = renderer.pickHorizontalPlane(e.clientX, e.clientY, state.grabPlaneY);
    if (p) {
      p.add(state.grabOffset);
      p.x = Math.max(-0.32, Math.min(0.32, p.x));
      p.z = Math.max(-0.26, Math.min(0.26, p.z));
      physics.grabTargetMj = threePosToMj(p);
    }
  } else if (state.scraping) {
    const hit = renderer.pick(e.clientX, e.clientY);
    const now = performance.now() / 1000;
    if (!hit) {
      acoustic.updateScrape({ channel: 0, active: false });
      state.lastScrapePt = null;
      return;
    }
    const dt = Math.max(0.004, now - state.lastScrapeT);
    const speed = state.lastScrapePt ? Math.min(2.2, hit.pointWorld.distanceTo(state.lastScrapePt) / dt) : 0;
    const { isTable, bodyName } = hit.userData;
    const key = isTable ? state.table : hit.userData.objKey;
    const obj = isTable ? acoustic.fem.tables[key] : acoustic.fem.objects[key];
    const nearRim = (key === 'wine_glass' || key === 'composite_goblet') && hit.localPosMj[2] > 0.045;
    acoustic.updateScrape({
      channel: 0,
      active: speed > 0.006,
      bodyId: isTable ? 1 : physics.bodies.get(bodyName).audioId,
      objKey: key,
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
        ? 'Singing rim · ' + Math.round(obj.freqs[obj.rim_doublet?.[0] || 0]) + ' Hz'
        : STRIKERS[state.striker].name + ' across ' + obj.label, 1000);
    }
    state.lastScrapePt = hit.pointWorld;
    state.lastScrapeT = now;
  }
});

for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(event, endPointer);
}
canvas.addEventListener('pointerup', updateCursor);
window.addEventListener('blur', () => endPointer());

// ---- Scene, tool and sound controls ----
const sceneButtons = [...$('scene-buttons').querySelectorAll('button')];
const tools = [...$('tool-buttons').querySelectorAll('button')];
const touch = matchMedia('(pointer: coarse)');

function bindGroup(id, key, select) {
  const group = $(id);
  group.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || !state.ready) return;
    for (const option of group.querySelectorAll('button')) {
      option.setAttribute('aria-pressed', String(option === button));
    }
    state[key] = button.dataset[key];
    select?.(state[key]);
  });
}

function loadScene() {
  endPointer();
  acoustic.clearAll();
  acoustic.lastSpectrum = null;
  drawSpectrum();
  physics.loadScene(state.scene);
  syncMeshesFromPhysics();
  renderer.resetView(state.scene);
  renderer.render(0);
  nextObject = 0;
  $('btn-shatter').disabled = false;
  $('event-badge').hidden = true;
}

bindGroup('scene-buttons', 'scene', key => {
  // Bowl scenes begin with marbles in mid-air, so start audio on selection.
  startSound();
  const index = sceneButtons.findIndex(button => button.dataset.scene === key);
  $('scene-number').textContent = 'Scene 0' + (index + 1);
  $('scene-name').textContent = SCENES[key].label;
  if ($('scene-buttons').matches(':popover-open')) $('scene-buttons').hidePopover();
  loadScene();
});

function stepScene(delta) {
  const i = sceneButtons.findIndex(button => button.dataset.scene === state.scene);
  sceneButtons[(i + delta + sceneButtons.length) % sceneButtons.length].click();
}

$('scene-prev').addEventListener('click', () => stepScene(-1));
$('scene-next').addEventListener('click', () => stepScene(1));

function updateHint() {
  const hints = {
    strike: (touch.matches ? 'Tap' : 'Click') + ' an object to strike',
    scrape: 'Drag across a surface to scrape',
    grab: 'Drag to lift, release to drop',
  };
  $('tool-hint').textContent = hints[state.tool];
  $('input-icon').setAttribute('href', touch.matches ? '#touch' : '#mouse');
  $('orbit-hint').textContent = touch.matches ? 'Two fingers to orbit' : 'Right-drag to orbit';
  $('zoom-hint').textContent = touch.matches ? 'Pinch to zoom' : 'Scroll to zoom';
}
touch.addEventListener('change', updateHint);
updateHint();

bindGroup('tool-buttons', 'tool', tool => {
  endPointer();
  acoustic.clearScrapes();
  canvas.style.cursor = tool === 'grab' ? 'grab' : 'crosshair';
  $('event-badge').hidden = true;
  updateHint();
});

bindGroup('striker-buttons', 'striker');
bindGroup('table-buttons', 'table', table => {
  physics.tableKey = table;
  renderer.setTableMaterial(table);
});

$('btn-pour').addEventListener('click', async () => {
  if (!await startSound()) return;
  physics.pourMarbles();
  setEvent('Pouring 12 steel and glass marbles');
});
$('btn-drop-glass').addEventListener('click', async () => {
  if (!await startSound()) return;
  physics.dropWineGlass();
  $('btn-shatter').disabled = false;
  setEvent('Dropping a wine glass from 44 cm');
});

function onShatter() {
  $('btn-shatter').disabled = true;
  setEvent('Crystal shattered into ' + acoustic.fem.shards.length + ' ringing pieces');
}

$('btn-shatter').addEventListener('click', async () => {
  if (!await startSound()) return;
  if (physics.shatterWineGlass(acoustic, renderer.getListenerDirMj(), 1.25)) onShatter();
});
$('btn-reset').addEventListener('click', () => {
  loadScene();
  setEvent('Scene reset', 1200);
});

for (const [id, key] of [['tog-neural', 'useNeural'], ['tog-pan', 'usePan'], ['tog-modes', 'showHeatmap']]) {
  $(id).addEventListener('click', () => {
    state[key] = !state[key];
    $(id).setAttribute('aria-pressed', String(state[key]));
    if (key === 'showHeatmap') renderer.setShowHeatmap(state[key]);
    else acoustic.setConfig({ [key]: state[key] });
  });
}

function bindSlider(id, key, display, format) {
  const input = $(id);
  function update() {
    const value = input.valueAsNumber;
    state[key] = value;
    const label = format(value);
    $(display).textContent = label;
    input.setAttribute('aria-valuetext', label);
    input.style.setProperty('--amount', 100 * (value - input.min) / (input.max - input.min) + '%');
    if (key === 'roomMix') acoustic.setConfig({ roomMix: value });
  }
  input.addEventListener('input', update);
  update();
}
bindSlider('strike-vel', 'strikeVel', 'vel-out', value => value.toFixed(2) + ' m/s');
bindSlider('room-mix', 'roomMix', 'room-out', value => Math.round(value * 100) + '%');

function toggleMute() {
  acoustic.setMuted(!acoustic.muted);
  const mute = $('mute');
  const action = acoustic.muted ? 'Unmute sound' : 'Mute sound';
  mute.setAttribute('aria-pressed', String(acoustic.muted));
  mute.title = action + ' (M)';
  mute.querySelector('use').setAttribute('href', acoustic.muted ? '#silent' : '#speaker');
  $('listen-unmute').hidden = !acoustic.muted;
  if ($('real-vs-sim').open) $('blind-play').focus({ preventScroll: true });
  else setEvent(acoustic.muted ? 'Sound muted' : 'Sound on', 1200);
}
$('mute').addEventListener('click', toggleMute);
$('listen-unmute').addEventListener('click', toggleMute);

if (document.fullscreenEnabled) {
  const full = $('fullscreen');
  full.hidden = false;
  full.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      setEvent('Fullscreen is unavailable');
    }
  });
  document.addEventListener('fullscreenchange', () => {
    const active = Boolean(document.fullscreenElement);
    full.querySelector('use').setAttribute('href', active ? '#shrink' : '#expand');
    full.title = active ? 'Exit fullscreen' : 'Enter fullscreen';
    full.setAttribute('aria-label', full.title);
  });
}

// Settings and the monitor are non-modal so adjustments can be auditioned.
const panels = { settings: $('adjust'), analysis: $('monitor') };
function showPanel(name) {
  $('monitor').title = name === 'analysis' ? 'Hide resonances' : 'Show resonances';
  for (const [id, trigger] of Object.entries(panels)) {
    const open = id === name;
    $(id).hidden = !open;
    trigger.setAttribute('aria-expanded', String(open));
    if (open) $(id).querySelector('[data-close]').focus({ preventScroll: true });
  }
  // Update the projection in the same event as the layout. A quick second
  // tap can arrive before the ResizeObserver runs on the next frame.
  if (state.ready) {
    renderer.resize();
    renderer.render(0);
  }
}
for (const [id, trigger] of Object.entries(panels)) {
  trigger.addEventListener('click', () => showPanel($(id).hidden ? id : null));
  $(id).querySelector('[data-close]').addEventListener('click', () => {
    showPanel(null);
    trigger.focus();
  });
}

for (const [id, opener] of [['about', 'open-about'], ['real-vs-sim', 'open-listening']]) {
  const dialog = $(id);
  $(opener).addEventListener('click', () => {
    endPointer();
    showPanel(null);
    acoustic.clearAll();
    dialog.showModal();
    dialog.scrollTop = 0;
  });
  dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  });
}
$('open-about').disabled = false;

const shortcuts = { p: 'btn-pour', d: 'btn-drop-glass', s: 'btn-shatter', r: 'btn-reset', m: 'mute' };
window.addEventListener('keydown', event => {
  if (!state.ready || event.altKey || event.metaKey || event.ctrlKey || event.repeat ||
      document.querySelector('dialog[open], :popover-open')) return;
  const key = event.key.toLowerCase();
  if (key === 'escape') {
    const panel = Object.keys(panels).find(id => !$(id).hidden);
    if (panel) $(panel).querySelector('[data-close]').click();
    return;
  }
  if (event.target.matches('input, textarea, select, [contenteditable]')) return;

  if (key === 'arrowleft' || key === 'arrowright') stepScene(key === 'arrowleft' ? -1 : 1);
  else if (key === '1' || key === '2' || key === '3') tools[Number(key) - 1].click();
  else if (key === ' ' && !event.target.closest('button, a, summary')) {
    const targets = [...renderer.bodyMeshes.values()]
      .filter(({ mesh }) => mesh.visible && mesh.position.y >= -0.05)
      .map(({ mesh }) => mesh.userData.bodyName);
    if (targets.length) {
      const hit = renderer.targetBody(targets[nextObject++ % targets.length]);
      if (hit) strike(hit);
    }
  } else if (Object.hasOwn(shortcuts, key)) {
    const button = $(shortcuts[key]);
    if (!button.disabled) {
      button.click();
      button.classList.add('pressed');
      setTimeout(() => button.classList.remove('pressed'), 150);
    }
  } else return;
  event.preventDefault();
});

acoustic.onMeter = drawScope;

// ---- Render and fixed-step MuJoCo simulation ----
let lastFrame = performance.now() / 1000;
let accum = 0;
function tick() {
  const now = performance.now() / 1000;
  const dt = Math.min(0.04, Math.max(0.001, now - lastFrame));
  lastFrame = now;
  if (!document.querySelector('dialog[open]')) {
    accum += dt;
    const nSub = Math.min(10, Math.floor(accum / physics.dt));
    if (nSub > 0) {
      accum -= nSub * physics.dt;
      if (accum > 0.03) accum = 0;
      physics.step(nSub, acoustic, renderer.getListenerDirMj(), event => {
        if (event.type === 'shatter') onShatter();
        else if (event.type === 'impact' && event.summary) {
          renderer.exciteModeVisual(event.bodyName, event.summary.domMode, Math.min(1, event.relSpeed / 2.2));
        }
      });
      syncMeshesFromPhysics();
      if (acoustic.lastSpectrum !== displayedSpectrum) drawSpectrum();
    }
    renderer.render(dt);
  }
  requestAnimationFrame(tick);
}

window.impact = { renderer, physics, acoustic, state };
await loadAllAssets();
requestAnimationFrame(tick);
