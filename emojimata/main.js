import { Rule, C } from './cells.js';
import { Swarm, TICK } from './flight.js';
import { View } from './view.js';
import { bindGuide, bindPositions } from './guide.js';
import { MotorSound } from '../drone-racing/audio.js';

const $ = id => document.getElementById(id);
const shapes = [...document.querySelectorAll('[data-shape]')];
const linkedShape = () => shapes.find(b => b.dataset.shape === location.hash.slice(1)) || shapes[0];
const icon = (id, name) => $(id).querySelector('use').setAttribute('href','#'+name);
const pressed = (id, enabled) => $(id).setAttribute('aria-pressed',String(enabled));
const coarse = matchMedia('(pointer: coarse)');
const canvas = $('sky'), guide = $('guide');
const channels = Array.from({length:C},() => $('channels').appendChild(document.createElement('i')));
const speeds = [1,2,.5];
let speed = 0, paused = false, seed = 2026, sim, view, rules;
let toastTimer, needsSeed = false, lastFrame = 0, accumulator = 0, lastRead = 0, lastGust = 0;

function notify(text) {
    clearTimeout(toastTimer);
    $('feedback').textContent = text;
    $('feedback').classList.add('show');
    toastTimer = setTimeout(() => $('feedback').classList.remove('show'), 1850);
}

// Spatial audio samples the nearest quad and five distributed across the
// swarm. All use the same motor RPM and air attenuation as Drone Racing.
const voices = [];
let audio = null, audible = false;
function syncSound() {
    if (!audio) return;
    if (audible && !paused && !document.hidden && !guide.open) audio.resume();
    else audio.suspend();
}
function toggleAudio() {
    if (!audio) {
        audio = new AudioContext();
        for (let i = 0; i < 6; i++) {
            const sound = new MotorSound();
            sound.setVolume(.32);
            sound.start(audio);
            voices.push(sound);
        }
    }
    audible = !audible;
    syncSound();
    icon('sound',audible?'audio-on':'audio-off');
    pressed('sound',audible);
    $('sound').title = audible?'Mute rotor sound':'Turn on rotor sound';
}
function updateAudio() {
    if (!audible || audio.state !== 'running') return;
    const {position, matrixWorld} = view.camera;
    const listener = {position:position.toArray(), right:matrixWorld.elements.slice(0,3)};
    let closest = 0, min = Infinity;
    sim.bodies.forEach(({p},i) => {
        const d = (position.x-p[0])**2+(position.y-p[1])**2+(position.z-p[2])**2;
        if (d < min) { min = d; closest = i; }
    });
    voices.forEach((voice,i) => {
        const id = i ? Math.floor((i-.5)*sim.bodies.length/(voices.length-1)) : closest;
        const b = sim.bodies[id];
        voice.update(b.thrust,{position:b.p, velocity:b.v},listener,false);
    });
}

function pause(on) {
    paused = on;
    icon('toggle',paused?'play':'pause');
    $('toggle').setAttribute('aria-label',paused?'Play':'Pause');
    $('toggle').title = paused?'Play (Space)':'Pause (Space)';
    document.body.classList.toggle('paused',paused);
    syncSound();
    readout();
}

function showHint() {
    const touch = coarse.matches;
    $('hint').textContent = needsSeed ? 'All cells erased · Choose a drone to seed it' : view.selected >= 0
        ? (touch ? 'Tap another drone to see its neighbors' : 'Click another drone to see its neighbors')
        : (touch ? 'Drag to orbit  ·  Pinch to zoom  ·  Tap to disrupt' : 'Drag to orbit  ·  Scroll to zoom  ·  Click to disrupt');
}

function follow(on) {
    view.follow = on;
    view.zoom = 1;
    pressed('follow',on);
    $('follow').querySelector('span').textContent = on?'Unfollow':'Follow';
}

function fitView() {
    const small = matchMedia('(max-width:815px) and (min-height:551px), (max-width:459px)').matches;
    const top = small ? document.querySelector('.telemetry').getBoundingClientRect().bottom + 9 :
        Math.min(innerHeight*.09, 80);
    const bottom = small && view.selected >= 0 ? $('inspector') :
        innerHeight>550 ? $('hint') : document.querySelector('.shapes');
    const left = !small && view.selected >= 0 && innerWidth < 1140
        ? $('inspector').getBoundingClientRect().right+8 : 0;
    view.frameBetween(top, bottom.getBoundingClientRect().top-14, left);
}

function isolate(on) {
    const {cells} = sim;
    // Compare erasing a connected cell with erasing the same cell in
    // isolation. The life mask itself keeps it empty until reconnection.
    if (on) cells.erase(view.selected);
    cells.offline = on ? view.selected : -1;
    cells.sense(sim.bodies);
    $('isolate').textContent = on ? 'Rejoin' : 'Isolate';
    $('isolate').title = on ? 'Reconnect to nearby drones' : 'Clear its state and disconnect its radio';
    $('erase').disabled = on;
    pressed('isolate',on);
}

function inspect(i) {
    if (sim.cells.offline >= 0 && i !== view.selected) isolate(false);
    view.selected = i;
    const show = i >= 0;
    if (!show && view.follow) follow(false);
    $('inspector').hidden = !show;
    $('focus-ring').hidden = !show;
    document.body.classList.toggle('inspecting',show);
    pressed('inspect',show);
    showHint();
    fitView();
    readout();
}

function regrow() {
    needsSeed = false;
    inspect(-1);
    view.home();
    sim.reset(++seed);
    lastGust = accumulator = 0;
    render(5);
    pause(false);
    notify('Growing from one seed');
}

function changeShape(button) {
    const name = button.dataset.shape;
    if (name === view.shape) { view.home(); follow(false); return; }
    for (const b of shapes) b.setAttribute('aria-pressed',String(b===button));
    history.replaceState(history.state,'','#'+name);
    needsSeed = false;
    inspect(-1);
    view.choose(name);
    sim.reseed(rules[name],Math.floor(sim.random()*sim.bodies.length));
    pause(false);
}

function gust(id = view.selected >= 0 ? view.selected : view.nearby()) {
    if (id < 0) return;
    const hits = view.gust(id);
    lastGust = sim.time;
    pause(false);
    notify(`Gust · ${hits} ${hits===1?'cell':'cells'} erased`);
}

function seedCell(id) {
    if (sim.cells.offline === id) isolate(false);
    sim.bodies[id].blackout = 0;
    sim.cells.seed(id);
    needsSeed = false;
    showHint();
    pause(false);
    notify(`Seeded drone ${id+1}`);
}

function readout() {
    const { live, altitude, rms } = sim.stats();
    $('active').textContent = paused ? 'Paused' : live+' / '+sim.bodies.length+' active';
    $('alt').textContent = altitude.toFixed(1)+' m';
    $('velocity').textContent = rms.toFixed(2)+' m/s';
    if (live===0 && !needsSeed && sim.time-lastGust>1 && !paused) {
        // No living cell can regenerate a completely blank swarm.
        needsSeed = true;
        showHint();
        notify('All cells erased · Tap a drone to seed it');
    }
    if (view.selected < 0) return;
    const i = view.selected;
    $('drone-title').textContent = 'Drone '+String(i+1).padStart(3,'0');
    $('readings').textContent = sim.cells.degree[i]+' links · '+Math.hypot(...sim.bodies[i].v).toFixed(2)+' m/s';
    channels.forEach((bar,c) => {
        const x = sim.cells.state[C*i+c], pct = Math.min(50,Math.abs(x)*23);
        bar.style.setProperty('--top',(x>0?50-pct:50)+'%');
        bar.style.setProperty('--height',Math.max(1,pct)+'%');
        bar.title = ['East','North','Up','Life'][c] || 'Memory '+(c-3);
        bar.title += '  '+x.toFixed(3);
    });
}

function render(dt) {
    view.render(dt,paused);
    if (view.selected >= 0) {
        const p = view.project(view.selected);
        $('focus-ring').hidden = p.z>=1 || p.z<0 || view.follow;
        $('focus-ring').style.transform = `translate(${p.x}px,${p.y}px)`;
    }
    $('home').hidden = !view.moved;
}

function frame(now) {
    const dt = lastFrame ? Math.min((now-lastFrame)*.001,.1) : .016;
    lastFrame = now;
    if (!guide.open && !document.hidden) {
        if (!paused) {
            accumulator += dt*speeds[speed];
            while (accumulator >= TICK) {
                sim.tick();
                accumulator -= TICK;
            }
        }
        render(dt);
        if (!paused && now-lastRead >= 85) {
            readout();
            updateAudio();
            lastRead = now;
        }
    }
    requestAnimationFrame(frame);
}

function bind() {
    $('toggle').onclick = () => pause(!paused);
    $('restart').onclick = regrow;
    $('rate').onclick = () => {
        speed = (speed+1)%speeds.length;
        $('rate').textContent = speeds[speed]+'×';
    };
    $('sound').onclick = toggleAudio;
    $('blast').onclick = () => gust();
    $('inspect').onclick = () => inspect(view.selected >= 0 ? -1 : view.nearby());
    $('close-inspector').onclick = () => inspect(-1);
    $('follow').onclick = () => follow(!view.follow);
    $('isolate').onclick = () => {
        const off = sim.cells.offline < 0;
        isolate(off);
        pause(false);
        notify(off?'Radio off · Memory erased':'Radio restored');
    };
    $('erase').onclick = () => {
        const i = view.selected;
        sim.cells.erase(i);
        sim.bodies[i].blackout = .85;
        sim.bodies[i].flash = 1;
        pause(false);
        notify('Cell memory erased');
    };
    $('home').onclick = () => { view.home(); follow(false); };
    $('grow-smile').hidden = false;
    $('grow-smile').onclick = () => {
        guide.close();
        changeShape(document.querySelector('[data-shape="poop"]'));
        regrow();
    };
    $('fullscreen').hidden = !document.fullscreenEnabled;
    $('fullscreen').onclick = async () => {
        try {
            if (document.fullscreenElement) await document.exitFullscreen();
            else await document.documentElement.requestFullscreen();
        } catch { notify('Full screen unavailable'); }
    };
    document.addEventListener('fullscreenchange',() => {
        const full = !!document.fullscreenElement;
        icon('fullscreen',full?'shrink':'expand');
        $('fullscreen').setAttribute('aria-label',full?'Exit full screen':'Full screen');
        $('fullscreen').title = full?'Exit full screen (F)':'Full screen (F)';
    });
    for (const b of shapes) b.onclick = () => changeShape(b);
    window.addEventListener('hashchange',() => changeShape(linkedShape()));
    view.bind((id,shift) => {
        if (shift || needsSeed) seedCell(id);
        else if (view.selected >= 0) inspect(id);
        else gust(id);
    });
    window.addEventListener('resize',() => { view.resize(); fitView(); });
    document.addEventListener('visibilitychange',() => { lastFrame=0; syncSound(); });
    window.addEventListener('keydown',e => {
        if (guide.open || e.ctrlKey || e.altKey || e.metaKey) return;
        if (e.code==='Space' && e.target.tagName==='BUTTON' && e.target.matches(':focus-visible')) return;
        const actions = {Space:'toggle',KeyR:'restart',KeyF:'fullscreen',KeyG:'blast',KeyC:'home',KeyI:'inspect'};
        if (e.code in actions) {
            e.preventDefault();
            if (!e.repeat) $(actions[e.code]).click();
        } else if (/^[1-9]$/.test(e.key)) shapes[Number(e.key)-1]?.click();
        else if (e.key==='Escape') inspect(-1);
        else if (e.key==='+' || e.key==='=') view.scale(.91);
        else if (e.key==='-') view.scale(1.1);
        else if (e.key==='ArrowLeft') view.orbit(-.085,0);
        else if (e.key==='ArrowRight') view.orbit(.085,0);
        else if (e.key==='ArrowUp') view.orbit(0,.08);
        else if (e.key==='ArrowDown') view.orbit(0,-.08);
    });
}

async function load(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error('Could not load '+path);
    return response;
}

async function init() {
    const [track,...models] = await Promise.all([
        load('../drone-racing/model/track.json').then(r=>r.json()),
        ...shapes.map(async b => {
            const response = await load('model/'+b.dataset.shape+'.bin');
            return [b.dataset.shape,new Rule(await response.arrayBuffer())];
        }),
    ]);
    rules = Object.fromEntries(models);
    bindPositions(guide, track.plant, rules.poop);
    const initial = linkedShape();
    sim = new Swarm(track.plant,rules[initial.dataset.shape],seed);
    view = new View(canvas,sim,track.plant.rotor_sites);
    view.choose(initial.dataset.shape);
    for (const b of shapes) b.setAttribute('aria-pressed',String(b===initial));
    bind();
    showHint();
    fitView();
    readout();
    render(5);
    $('loading').hidden = true;
    requestAnimationFrame(frame);
}

// Keep the illustrated guide usable even if WebGL is unavailable.
bindGuide(guide, syncSound);
init().catch(error => {
    console.error(error);
    $('active').textContent = 'Flight unavailable';
    $('loading').textContent = 'Couldn’t start the simulator. Check WebGL 2 and reload the page.';
    const retry = document.createElement('button');
    retry.textContent = 'Retry';
    retry.className = 'glass';
    retry.onclick = () => location.reload();
    $('loading').append(retry);
});
