import { MachineView } from './render.js?v=2';
import { targetFromPoints } from './mech.js';
import { SHAPES, iconPath, densify, outAndBack } from './shapes.js?v=2';
import { EXAMPLES } from './examples.js';

const $ = id => document.getElementById(id);
const workspace = document.querySelector('.workspace');
const canvas = $('view');
const view = new MachineView(canvas, $('view-frame'));
const base = 'https://huggingface.co/elichen77/personal-site-models/resolve/e4f7f82c373c5c56b61d21944b77b567f8f1c18a/kempe/data/';
const touch = matchMedia('(pointer: coarse)');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const turn = 2 * Math.PI;
const state = {
  ready: false, count: 0, solveId: 0, busy: false, polishing: false,
  points: null, raw: null, open: false, target: null, example: null,
  shown: null, best: null, results: [], selected: 0,
  drawing: false, running: !reduced.matches, theta: 2 * turn / 3, speed: 1,
};
let worker, failed = false;
let messageTimer;
function status(text = '', duration = 0) {
  clearTimeout(messageTimer);
  const retry = failed && !state.drawing && !text;
  if (retry) text = state.best ? 'Library unavailable. Examples still work.' : 'Couldn’t load the machine library.';
  $('status').textContent = text;
  $('retry').hidden = !retry;
  if (duration) messageTimer = setTimeout(() => status(), duration);
}

function loadError() {
  failed = true;
  state.ready = state.busy = state.polishing = false;
  if (!state.drawing) status();
  updateControls();
}

const percent = snap => (snap.error * 100).toFixed(1) + '%';
function updateControls() {
  const { best, busy, drawing, results, selected, polishing } = state;
  const active = !!best && !drawing;
  $('bars').textContent = active ? best.bars : '–';
  $('cranks').textContent = active ? best.gears + 1 : '–';
  $('err').textContent = active ? percent(best) : '–';
  $('summary').textContent = active ? best.bars + ' bars · ' + percent(best) + ' error' : 'Machine';
  $('others').hidden = !active || busy || results.length < 2;
  $('machine-number').textContent = (selected + 1) + ' / ' + results.length;
  $('refine').disabled = !active || busy || !state.ready;
  $('refine').setAttribute('aria-busy', String(polishing));
  $('refine').querySelector('span').textContent = polishing ? 'Refining…' : 'Refine fit';
  $('refine').querySelector('use').setAttribute('href', polishing ? '#rotate' : '#target');
  $('simplicity').disabled = drawing || failed;
  $('share').disabled = !state.raw || drawing;
  $('run').disabled = $('angle').disabled = $('speed').disabled = !active;
  $('inspect').disabled = drawing;
  $('draw').disabled = false;
  $('draw').querySelector('span').textContent = drawing ? 'Cancel drawing' : 'New drawing';
  $('draw').querySelector('use').setAttribute('href', drawing ? '#close' : '#pencil');
  for (const key of $('shapes').children) key.setAttribute('aria-pressed', String(!drawing && key.dataset.shape === state.example));
}

// Snapshots share a topology until another linkage takes the lead.
function show(snap, final = false, instant = false) {
  const changed = state.shown !== snap.entry;
  state.best = snap;
  if (changed || final) {
    view.setMachine(snap.spec, snap.P, snap.placement, state.target);
    state.shown = snap.entry;
  } else {
    view.updateDesign(snap.P, snap.placement);
  }
  if (final || changed) view.fit(instant || reduced.matches);
  updateControls();
  if (final) {
    const shape = state.example ? SHAPES[state.example].label : 'Your drawing';
    const number = 'Machine ' + (state.selected + 1) + ' of ' + state.results.length;
    const cranks = snap.gears ? (snap.gears + 1) + ' cranks' : '1 crank';
    $('machine-status').textContent = shape + '. ' + number + '. ' + snap.bars + ' bars, ' + cranks + ', ' + percent(snap) + ' fit error.';
  }
}

function solve() {
  if (!state.ready) {
    if (failed) loadError();
    else status('Preparing the machine library…');
    return;
  }
  status('Searching ' + state.count.toLocaleString('en-US') + ' machines…');
  worker.postMessage({
    type: 'solve', id: state.solveId, points: state.points, simplicity: $('simplicity').valueAsNumber,
  });
}

function handleMessage({ data: msg }) {
  if (msg.type === 'loading') {
    if (state.busy && !state.drawing) status('Loading machines… ' + Math.min(100, Math.round(100 * msg.loaded / msg.total)) + '%');
    return;
  }
  if (msg.type === 'ready') {
    state.ready = true;
    state.count = msg.count;
    $('count').textContent = msg.count.toLocaleString('en-US');
    if (state.busy && !state.drawing) solve();
    updateControls();
    return;
  }
  if (msg.type === 'error' && !state.ready) return loadError();
  if (msg.id !== state.solveId) return;
  if (msg.type === 'searched') {
    status('Tuning the closest matches…');
  } else if (msg.type === 'progress') {
    show(msg.best);
    if (!state.polishing) status('Tuning ' + msg.best.stage + ' machines…');
  } else if (msg.type === 'done') {
    state.busy = state.polishing = false;
    if (msg.polished) {
      state.results[state.selected] = msg.best;
      const before = (state.errBefore * 100).toFixed(1) + '%';
      const after = percent(msg.best);
      status(before === after ? 'Fit error is still ' + after : 'Fit error went from ' + before + ' to ' + after, 2600);
    } else {
      state.results = [msg.best, ...msg.others];
      status();
    }
    show(msg.best, true);
  } else if (msg.type === 'error') {
    state.busy = state.polishing = false;
    updateControls();
    status('Couldn’t fit this stroke. Try a larger drawing.', 3800);
  }
}

function loadLibrary() {
  worker?.terminate();
  failed = false;
  state.busy = !state.best && !state.drawing;
  status(state.busy ? 'Preparing the machine library…' : '');
  updateControls();
  try {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onerror = loadError;
    worker.onmessage = handleMessage;
    worker.postMessage({ type: 'init', base });
  } catch {
    loadError();
  }
}

function useDrawing(raw, open, example = null) {
  stroke = null;
  blank = false;
  const saved = example && $('simplicity').valueAsNumber === 1 && EXAMPLES[example];
  if (state.busy) worker.postMessage({ type: 'cancel' });
  state.solveId++;
  state.example = example;
  state.raw = raw;
  state.open = open;
  state.points = open ? outAndBack(raw) : raw;
  state.target = targetFromPoints(Float64Array.from(state.points));
  state.shown = state.best = null;
  $('machine-status').textContent = '';
  state.selected = 0;
  state.polishing = false;
  state.busy = !saved;
  state.results = saved ? saved.slice() : [];
  state.drawing = false;
  workspace.classList.remove('drawing');
  $('cancel').hidden = true;
  view.clearMachine();
  view.setGhost(raw, !open);
  view.setLayers(visible.ink, visible.drawing);
  if (saved) {
    // Saved default fits keep the examples usable as the library downloads.
    // Custom drawings, other preferences and refinement use the live worker.
    show(state.results[0], true, true);
    status();
  } else {
    updateControls();
    solve();
  }
}

function useShape(name) {
  const shape = SHAPES[name];
  if (failed) {
    $('simplicity').value = 1;
    updatePreference();
  }
  closeInspector();
  view.setHome(4.1);
  useDrawing(shape.open ? densify(shape.points) : shape.points, !!shape.open, name);
  if (location.hash) history.replaceState(null, '', '#shape=' + name);
}

for (const [name, shape] of Object.entries(SHAPES)) {
  const button = document.createElement('button');
  button.className = 'key';
  button.dataset.shape = name;
  button.title = shape.label;
  button.setAttribute('aria-label', shape.label);
  button.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + iconPath(shape.points, shape.open) + '"/></svg>';
  button.onclick = () => useShape(name);
  $('shapes').append(button);
}

function compare(delta) {
  const n = state.results.length;
  if (state.busy || !n) return;
  state.selected = (state.selected + n + delta) % n;
  show(state.results[state.selected], true);
  status();
}
$('previous').onclick = () => compare(-1);
$('next-machine').onclick = () => compare(1);

$('refine').onclick = () => {
  if (!state.best || state.busy || !state.ready) return;
  state.busy = state.polishing = true;
  state.errBefore = state.best.error;
  updateControls();
  status('Refining the fit…');
  worker.postMessage({ type: 'polish', id: ++state.solveId, entry: state.best.entry, P: state.best.P, points: state.points });
};

function updatePreference() {
  const input = $('simplicity');
  const choices = ['Closest fit', 'Favor a closer fit', 'Favor fewer bars', 'Fewest bars'];
  input.setAttribute('aria-valuetext', choices[input.valueAsNumber]);
}
$('simplicity').oninput = updatePreference;
$('simplicity').onchange = () => {
  if (state.raw) useDrawing(state.raw, state.open, state.example);
};
updatePreference();

function closeInspector() {
  $('inspect').setAttribute('aria-expanded', 'false');
  workspace.classList.remove('inspecting');
}
matchMedia('(max-width: 759px), (max-height: 595px)').onchange = closeInspector;
$('inspect').onclick = event => {
  if (workspace.classList.contains('inspecting')) return closeInspector();
  $('inspect').setAttribute('aria-expanded', 'true');
  workspace.classList.add('inspecting');
  if (!event.detail) $('close-inspector').focus({ preventScroll: true });
};
$('close-inspector').onclick = event => {
  closeInspector();
  if (!event.detail) $('inspect').focus({ preventScroll: true });
};

// Keep the last solution intact while sketching. A cancelled stroke or an
// accidental touch can bring it back without redoing the search.
let stroke = null;
let blank = false;
function startDrawing(clear) {
  if (state.drawing) return;
  closeInspector();
  state.drawing = true;
  blank = clear;
  if (state.busy) {
    worker.postMessage({ type: 'cancel' });
    state.solveId++;
    state.busy = state.polishing = false;
  }
  workspace.classList.add('drawing');
  view.setLayers(false, true, true);
  view.setGhost([], false);
  updateControls();
  if (clear) {
    view.setHome(4.1);
    status('Draw one continuous stroke on the grid');
    $('cancel').hidden = false;
  }
}

function cancelDrawing() {
  if (!state.drawing) return;
  state.drawing = blank = false;
  stroke = null;
  workspace.classList.remove('drawing');
  $('cancel').hidden = true;
  view.setGhost(state.raw, !state.open);
  view.setLayers(visible.ink, visible.drawing);
  status();
  if (!state.results.length) {
    useDrawing(state.raw, state.open, state.example);
  } else {
    show(state.results[state.selected]);
    view.fit();
  }
}

$('draw').onclick = () => state.drawing ? cancelDrawing() : startDrawing(true);
$('cancel').onclick = cancelDrawing;

function abandonStroke() {
  if (!stroke) return;
  stroke = null;
  if (blank) {
    view.setGhost([], false);
    $('cancel').hidden = false;
    status('Draw one continuous stroke on the grid');
  } else cancelDrawing();
}

canvas.addEventListener('pointerdown', event => {
  if (workspace.classList.contains('inspecting')) return closeInspector();
  if (event.button !== 0 || !event.isPrimary) return abandonStroke();
  view.settleCamera();
  const point = view.pick(event.clientX, event.clientY);
  if (!point) return;
  canvas.setPointerCapture(event.pointerId);
  stroke = { id: event.pointerId, pts: point, started: false };
});
canvas.addEventListener('pointermove', event => {
  if (!stroke || event.pointerId !== stroke.id) return;
  const pts = stroke.pts;
  const events = event.getCoalescedEvents?.();
  for (const sample of events?.length ? events : [event]) {
    const p = view.pick(sample.clientX, sample.clientY);
    if (!p || Math.hypot(p[0] - pts.at(-2), p[1] - pts.at(-1)) < view.pixelSize() * 1.3) continue;
    pts.push(...p);
  }
  if (!stroke.started && pts.length >= 8) {
    stroke.started = true;
    startDrawing(false);
    status();
    $('cancel').hidden = true;
  }
  if (stroke.started) view.setGhost(pts, false);
});
canvas.addEventListener('pointerup', event => {
  if (!stroke || event.pointerId !== stroke.id) return;
  const { pts, started } = stroke;
  stroke = null;
  if (!started) return;
  const { x0, x1, y0, y1 } = extent(pts);
  const size = Math.hypot(x1 - x0, y1 - y0);
  if (size < view.pixelSize() * 18) {
    cancelDrawing();
    status('Try a longer stroke', 1800);
    return;
  }
  const open = Math.hypot(pts[0] - pts.at(-2), pts[1] - pts.at(-1)) > 0.2 * size;
  useDrawing(pts, open);
  writeLink(pts, open);
});
for (const type of ['pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(type, event => { if (stroke?.id === event.pointerId) abandonStroke(); });
}
window.addEventListener('blur', abandonStroke);

// Preserve existing #d= links. The first byte records whether a pen has to
// return over an open stroke. The remaining bytes hold 64 x/y pairs.
function extent(pts) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < pts.length; i += 2) {
    x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]);
    y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]);
  }
  return { x0, x1, y0, y1 };
}

function writeLink(pts, open) {
  const { x0, x1, y0, y1 } = extent(pts);
  const size = Math.max(x1 - x0, y1 - y0);
  const bytes = new Uint8Array(129);
  bytes[0] = open ? 1 : 0;
  for (let k = 0; k < 64; k++) {
    const i = 2 * Math.round(k * (pts.length / 2 - 1) / 63);
    bytes[1 + 2 * k] = Math.round((pts[i] - x0) * 255 / size);
    bytes[2 + 2 * k] = Math.round((pts[i + 1] - y0) * 255 / size);
  }
  const encoded = btoa(String.fromCharCode(...bytes)).replaceAll('+', '-').replaceAll('/', '_');
  history.replaceState(null, '', '#d=' + encoded);
}

function readLink() {
  const match = location.hash.match(/^#d=([A-Za-z0-9_-]{172})$/);
  if (!match) return null;
  const bin = atob(match[1].replaceAll('-', '+').replaceAll('_', '/'));
  const open = bin.charCodeAt(0) === 1;
  const pts = Array.from(bin.slice(1), c => (c.charCodeAt(0) / 255 - 0.5) * 6);
  const { x0, x1, y0, y1 } = extent(pts);
  if (x0 === x1 && y0 === y1) return null;
  return { points: open ? densify(pts) : pts, open };
}

$('share').onclick = async () => {
  if (state.example) history.replaceState(null, '', '#shape=' + state.example);
  else writeLink(state.raw, state.open);
  try {
    await navigator.clipboard.writeText(location.href);
    status('Drawing link copied', 2000);
  } catch {
    status('Copy the link from the address bar to share your drawing.', 4200);
  }
};

const visible = { ink: true, drawing: true };
for (const layer of Object.keys(visible)) {
  const button = $('show-' + layer);
  button.onclick = () => {
    visible[layer] = !visible[layer];
    button.setAttribute('aria-pressed', String(visible[layer]));
    view.setLayers(visible.ink, visible.drawing);
  };
}

const projections = { perspective: 'angle', plan: 'plan', trace: 'trace' };
function syncProjection() {
  for (const [id, name] of Object.entries(projections)) {
    $(id).setAttribute('aria-pressed', String(view.view === name));
  }
}
view.onOrbit = syncProjection;
for (const [id, name] of Object.entries(projections)) {
  $(id).onclick = () => { view.setView(name); syncProjection(); };
}
$('home').onclick = () => view.setView(view.view);
$('plus-zoom').onclick = () => view.zoomBy(1.22);
$('minus-zoom').onclick = () => view.zoomBy(1 / 1.22);

function setRunning(on) {
  state.running = on;
  const action = on ? 'Pause' : 'Play';
  $('run').title = action + ' (Space)';
  $('run').setAttribute('aria-label', action);
  $('run').querySelector('use').setAttribute('href', on ? '#pause' : '#play');
}
$('run').onclick = () => setRunning(!state.running);
setRunning(state.running);

let scrubPointer = null;
const dial = $('angle');
function setAngle(degrees) {
  const display = Math.round(degrees) + '°';
  if ($('angle-value').textContent !== display) {
    if (scrubPointer === null) dial.value = degrees;
    $('angle-value').textContent = display;
    dial.setAttribute('aria-valuetext', display);
    dial.style.setProperty('--amount', degrees / 3.6 + '%');
  }
}
// Leave pointer capture to the native range control, including WebKit's thumb.
dial.onpointerdown = event => { scrubPointer = event.pointerId; };
for (const type of ['pointerup', 'pointercancel']) {
  window.addEventListener(type, event => {
    if (scrubPointer === event.pointerId) scrubPointer = null;
  });
}
window.addEventListener('blur', () => { scrubPointer = null; });
dial.onkeydown = event => {
  if (/^(Arrow|Home|End|Page)/.test(event.key)) setRunning(false);
};
dial.oninput = () => {
  state.theta = dial.valueAsNumber / 360 * turn;
  setAngle(dial.valueAsNumber);
};
$('speed').onchange = () => { state.speed = Number($('speed').value); };
reduced.onchange = () => { if (reduced.matches) setRunning(false); };
function updateGesture() {
  document.querySelector('.gesture span').textContent = touch.matches ? 'Two fingers to rotate' : 'Right-drag to rotate';
}
touch.onchange = updateGesture;
updateGesture();

window.addEventListener('keydown', event => {
  if ($('notes').open || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === 'Escape') {
    if (state.drawing) cancelDrawing();
    else if (workspace.classList.contains('inspecting')) $('close-inspector').click();
    return;
  }
  if (event.target.closest('input, select, textarea') || event.repeat) return;
  const key = event.key.toLowerCase();
  if (key === ' ' && event.target.closest('button, a')) return;
  const action = {
    ' ': 'run', t: { angle: 'plan', plan: 'trace', trace: 'perspective' }[view.view], r: 'refine',
    n: 'draw', f: 'home', '+': 'plus-zoom', '=': 'plus-zoom', '-': 'minus-zoom',
  }[key];
  if (action) {
    event.preventDefault();
    $(action).click();
  }
});

function openLink() {
  const link = readLink();
  if (link) {
    closeInspector();
    view.setHome(4.1);
    useDrawing(link.points, link.open);
    return;
  }
  const preset = location.hash.match(/^#shape=([a-z]+)$/)?.[1];
  useShape(Object.hasOwn(SHAPES, preset) ? preset : 'heart');
}
window.addEventListener('hashchange', openLink);
openLink();
$('retry').onclick = loadLibrary;
loadLibrary();

let last = performance.now();
function loop(now) {
  const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
  last = now;
  if (!$('notes').open) {
    if (state.running && scrubPointer === null && !state.drawing && state.best) {
      state.theta = (state.theta + dt * turn * 0.22 * state.speed) % turn;
    }
    setAngle(state.theta / turn * 360);
    view.frame(state.theta, dt);
  }
  requestAnimationFrame(loop);
}
window.kempe = { state, view };
requestAnimationFrame(loop);
