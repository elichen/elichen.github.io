import { WindowRenderer } from './renderer.js';
import { clamp } from './view.js';
import { HeadTracker } from './tracking.js';
import { Ambience } from './ambience.js';
import { loadScene, makePicker, trimScenes } from './gallery.js';
import { scenes } from './scenes/index.js';

const $ = id => document.getElementById(id);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const touch = matchMedia('(pointer: coarse)').matches;
const manualHint = touch ? 'Drag to look around' : 'Move your cursor to look around';
const eye = { x: 0, y: 0, z: 0 };
let target = { ...eye };
let renderer, scene, current, requested, statusTimer, metrics, calibration;
let time = 0, last = 0, dirty = true;
let quality = 1, slowFrames = 0, frames = 0;
$('animate').checked = !reduced;
$('hint').textContent = manualHint;

function notice(message, duration = 4100) {
    clearTimeout(statusTimer);
    $('notice').hidden = !message;
    $('notice').textContent = message || '';
    if (message && duration) statusTimer = setTimeout(() => notice(''), duration);
}

function toggle(button, enabled, label, key) {
    button.setAttribute('aria-pressed', enabled);
    button.setAttribute('aria-label', label);
    button.title = label + ' (' + key + ')';
}

const tracker = new HeadTracker((state, error) => {
    metrics = null;
    $('stats').hidden = true;
    if (state === 'requesting') target = { x: 0, y: 0, z: 0 };
    const starting = state === 'requesting' || state === 'starting';
    const active = state !== 'off';
    const label = starting ? 'Cancel' : active ? 'Camera on' : 'Enable camera';
    $('camera-label').textContent = label;
    $('camera').toggleAttribute('data-starting', starting);
    toggle($('camera'), active, active ? (starting ? 'Cancel camera' : 'Turn camera off') : 'Enable camera for head tracking', 'C');
    $('hint').textContent = active ? 'Move your head to look around' : manualHint;
    if (state === 'requesting') notice('Allow camera access to look around. Video stays on this device.', 0);
    if (state === 'starting') notice('Starting head tracking…', 0);
    if (state === 'finding') notice(tracker.neutral ? 'Move back into view of the camera.' : 'Face the camera to center your view.', 0);
    if (state === 'tracking') notice('Tracking on. Lean sideways, forward or back.', 3100);
    if (!active) notice(error || '');
});

// Report detector round trips separately from render throughput. Neither is a
// measurement of camera exposure time or the display's physical latency.
function updateStats(now, drawing) {
    const { processed, processingTime } = tracker.session;
    metrics ??= { now, processed, processingTime, draws: 0 };
    if (drawing) metrics.draws++;
    const elapsed = (now - metrics.now) / 1000;
    if (elapsed < 1) return;
    const count = processed - metrics.processed;
    const ms = Math.round((processingTime - metrics.processingTime) / Math.max(1, count));
    $('detection-rate').textContent = count ? Math.round(count / elapsed) + ' fps · ' + ms + ' ms' : 'Waiting';
    $('render-rate').textContent = Math.round(metrics.draws / elapsed) + ' fps';
    $('stats').hidden = false;
    metrics = { now, processed, processingTime, draws: 0 };
}

$('camera').onclick = () => tracker.session ? tracker.stop() : tracker.start();
function reset() {
    target = { x: 0, y: 0, z: 0 };
    if (tracker.session) tracker.recenter();
}
$('center').onclick = () => {
    reset();
    $('panel').hidePopover();
};
$('sensitivity').oninput = () => { $('level').value = $('sensitivity').value + '%'; };
$('weather').onchange = () => { dirty = true; };
function measure() {
    $('measurements').hidden = !$('match').checked;
    const inputs = [...$('measurements').querySelectorAll('input')];
    if (!$('match').checked) calibration = null;
    else if (inputs.every(input => input.validity.valid)) {
        calibration = Object.fromEntries(inputs.map(input => [input.id, input.valueAsNumber]));
    }
    dirty = true;
}
$('match').onchange = measure;
$('measurements').oninput = measure;
$('measurements').onchange = ({ target }) => {
    if (!target.validity.valid) {
        target.value = calibration?.[target.id] ?? target.defaultValue;
        measure();
    }
};

const fingers = new Map();
let pinch;
function pointer(event) {
    if (tracker.session || $('panel').matches(':popover-open')) return;
    if (event.pointerType === 'touch') {
        if (!fingers.has(event.pointerId)) return;
        fingers.set(event.pointerId, event);
        if (fingers.size >= 2) {
            const [a, b] = fingers.values();
            const distance = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
            pinch ??= { distance, z: target.z };
            target.z = clamp(pinch.z + (distance - pinch.distance) / 140, -1, 1);
            return;
        }
    }
    target.x = (2 * event.clientX / innerWidth - 1) * .95;
    target.y = (1 - 2 * event.clientY / innerHeight) * .83;
}
const view = $('view');
view.onpointerdown = event => {
    if (event.pointerType === 'touch') {
        view.setPointerCapture(event.pointerId);
        fingers.set(event.pointerId, event);
    }
    pointer(event);
};
view.onpointermove = pointer;
view.onpointerup = view.onpointercancel = event => {
    fingers.delete(event.pointerId);
    pinch = null;
};
view.onwheel = event => {
    if (!tracker.session && !event.ctrlKey) target.z = clamp(target.z - event.deltaY * .0025, -1, 1);
};
view.ondblclick = reset;
document.addEventListener('mouseleave', () => {
    if (!tracker.session && !fingers.size) target.x = target.y = 0;
});

const fullscreen = $('fullscreen');
let idle, hideInWindow = false;
function revealControls() {
    clearTimeout(idle);
    document.body.classList.remove('immersive');
    if ((document.fullscreenElement || hideInWindow) && !$('panel').matches(':popover-open')) {
        idle = setTimeout(() => document.body.classList.add('immersive'), 3400);
    }
}
for (const event of ['pointermove', 'pointerdown', 'keydown']) {
    document.addEventListener(event, revealControls, { passive: true });
}
$('panel').addEventListener('toggle', revealControls);
function updateMode() {
    const full = !!document.fullscreenElement;
    const label = document.fullscreenEnabled ? 'Enter fullscreen' : 'Auto-hide controls';
    toggle(fullscreen, full || hideInWindow, full ? 'Exit fullscreen' : hideInWindow ? 'Keep controls visible' : label, 'F');
    revealControls();
}
function setAutoHide(value) {
    hideInWindow = value;
    updateMode();
    if (value) notice('Controls will hide. Move or tap to show them again.', 3000);
}
fullscreen.onclick = async () => {
    if (hideInWindow || !document.fullscreenEnabled) return setAutoHide(!hideInWindow);
    try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
    } catch {
        if (!document.fullscreenElement) setAutoHide(true);
        else notice('Use Escape to exit fullscreen.');
    }
};
document.addEventListener('fullscreenchange', updateMode);
updateMode();

const audio = new Ambience($('sound'), notice);
const picker = makePicker(scenes, select, reduced);
const fromURL = () => scenes.find(item => item.id === location.hash.slice(1)) ?? scenes[0];

function caption(item) {
    current = item;
    document.documentElement.style.setProperty('--accent', item.accent ?? '#82fbff');
    $('name').textContent = item.name;
    $('weather-row').hidden = !item.weather;
    $('weather-label').textContent = item.weather || '';
    view.setAttribute('aria-label', item.name + '. Move your pointer, drag, or use the arrow keys to change your viewpoint.');
    picker.show(item);
    document.body.classList.add('ready');
    if (fromURL() !== item) history.replaceState(null, '', '#' + item.id);
    audio.play(item.audio);
}

function draw() {
    renderer.draw(scene, eye, time, $('weather').checked, calibration);
    dirty = false;
}

async function select(item) {
    requested = item;
    picker.loading(renderer && current !== item ? item : null);
    if (current === item) return;
    if (!renderer || !scene) {
        $('stage').style.backgroundImage = 'url("' + item.preview + '")';
        if (!renderer) {
            view.hidden = true;
            caption(item);
            return;
        }
    }
    try {
        const next = await loadScene(item);
        if (requested !== item || current === item) return;
        if (scene && !reduced) {
            const canvas = $('dissolve');
            canvas.width = view.width;
            canvas.height = view.height;
            draw();
            canvas.getContext('2d').drawImage(view, 0, 0);
            canvas.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 540, easing: 'ease-in-out' });
        }
        renderer.draw(next, eye, 0, $('weather').checked, calibration);
        scene = next;
        frames = slowFrames = 0;
        time = 0;
        caption(item);
    } catch (error) {
        console.error(error);
        if (requested === item) notice('This scene couldn’t load. Select it again to retry.');
    } finally {
        if (requested === item) picker.loading(null);
        trimScenes(current, requested);
    }
}

addEventListener('hashchange', () => select(fromURL()));

document.addEventListener('keydown', event => {
    if (event.ctrlKey || event.altKey || event.metaKey || event.target.matches('input')) return;
    const key = event.key.toLowerCase();
    picker.shortcut(key);
    if (!event.repeat) {
        if (key === 'c') $('camera').click();
        if (key === 'm' && !$('sound').hidden) $('sound').click();
        if (key === 'f') fullscreen.click();
        if (key === 'escape' && hideInWindow) setAutoHide(false);
        if (key === 'r') reset();
    }
    if (tracker.session) return;
    const change = {
        arrowleft: ['x', -.12], arrowright: ['x', .12], arrowup: ['y', .12], arrowdown: ['y', -.12],
        '+': ['z', .12], '=': ['z', .12], '-': ['z', -.12],
    }[key];
    if (change) {
        event.preventDefault();
        const [axis, delta] = change;
        target[axis] = clamp(target[axis] + delta, -1, 1);
    }
});

function frame(now) {
    requestAnimationFrame(frame);
    const dt = clamp((now - last) / 1000, 0, .09);
    last = now;
    if (!scene || document.hidden) return;
    const tracked = tracker.motion.at(performance.now());
    if ($('animate').checked) {
        time += dt;
        dirty = true;
    }
    // Prioritize responsiveness when tracking. Reduce fill rate only after
    // a sustained run of slow frames, keeping DOM controls crisp.
    if (quality > .63 && (tracked || dirty)) {
        if (dt > (tracked ? .024 : .039)) slowFrames++;
        if (++frames === 26 || (frames >= 9 && slowFrames === frames && dt >= .08)) {
            if (slowFrames > frames * .6) {
                quality = Math.max(.63, quality - (dt >= .08 ? .37 : .2));
                renderer.resize(quality);
                dirty = true;
            }
            frames = slowFrames = 0;
        }
    }
    const sensitivity = $('sensitivity').valueAsNumber / 100;
    const response = tracked ? 1 : 1 - Math.exp(-dt * (tracker.session ? 19 : 26));
    for (const axis of ['x', 'y', 'z']) {
        const goal = clamp((tracked ?? target)[axis] * sensitivity, -1.15, 1.15);
        const diff = goal - eye[axis];
        if (Math.abs(diff) > .0001) {
            eye[axis] += diff * response;
            dirty = true;
        }
    }
    if (tracker.session?.processed) updateStats(now, dirty);
    if (dirty) draw();
}
addEventListener('resize', () => {
    quality = 1;
    frames = slowFrames = 0;
    renderer?.resize();
    dirty = true;
});
view.addEventListener('webglcontextlost', () => {
    if (tracker.session) tracker.stop();
    notice('Restoring the 3D view…', 0);
});
view.addEventListener('webglcontextrestored', () => {
    notice('');
    dirty = true;
});
document.addEventListener('visibilitychange', () => {
    if (document.hidden && tracker.session) tracker.stop();
    audio.pause(document.hidden);
});
addEventListener('pagehide', () => {
    if (tracker.session) tracker.stop();
    audio.pause(true);
});

try {
    renderer = new WindowRenderer(view);
    requestAnimationFrame(frame);
} catch (error) {
    console.warn(error);
    $('camera').disabled = $('settings').disabled = true;
    $('hint').textContent = 'Preview only. Enable WebGL 2 for the 3D view.';
}
select(fromURL());
