import { C, Cells, RANGE } from './cells.js';
import { Swarm, TICK } from './flight.js';

const $ = id => document.getElementById(id);

// Three cells on the east-west axis. Use the flight's sensing functions,
// without advancing the network or changing a single cell in the live swarm.
function experiment() {
    const slider = $('separation'), axis = $('axis');
    const fixed = Number(slider.defaultValue);
    const bodies = [0, -fixed, fixed].map(x => ({p:[x, 0, 0]}));
    const cells = new Cells(bodies.length);
    cells.seed(1);
    function sense() {
        cells.sense(bodies);
        // 16 state entries, then the x readings. Life is channel index 3.
        return cells.perceive(bodies, 0)[C+3];
    }
    const left = sense();
    cells.seed(2);
    const signed = n => Math.abs(n) < .0005 ? '0.000' : (n < 0 ? '−' : '+') + Math.abs(n).toFixed(3);
    // 30% of the axis is west of the observer. Each metre takes 1/6 of its width.
    const position = x => (30 + x * 100/6) + '%';
    axis.style.setProperty('--start', position(Number(slider.min)));
    axis.style.setProperty('--end', position(Number(slider.max)));
    axis.style.setProperty('--fixed', position(-fixed));
    function show() {
        const d = Number(slider.value);
        bodies[2].p[0] = d;
        const x = sense();
        const connected = cells.degree[0] === 2;
        const value = d.toFixed(2) + ' m';
        axis.style.setProperty('--right', position(d));
        axis.classList.toggle('disconnected', !connected);
        $('distance').textContent = value;
        slider.setAttribute('aria-valuetext', value + (connected ? '' : ', out of range'));
        $('strength').style.left = (50 + Math.min(0,x)*50) + '%';
        $('strength').style.width = Math.abs(x)*50 + '%';
        $('gradient').textContent = signed(x);
        $('calculation').textContent = signed(left)+' + '+(x-left).toFixed(3)+' ≈ '+signed(x);
        $('interpretation').textContent = d >= RANGE ? 'The right neighbor is out of range. Only the left signal reaches you.'
            : d === fixed ? 'The two signals cancel. Both neighbors are still there.'
            : d < fixed ? 'The right neighbor is closer. Its signal outweighs the left one.'
            : 'The right neighbor is farther away. The left signal wins.';
    }
    slider.oninput = show;
    $('balance').onclick = () => { slider.value = slider.defaultValue; show(); };
    show();
}

// Read out the supervised memory channels from train.py's emoji_loss.
// The measured centroid is used only to score the estimates in this figure.
function snapshot({bodies, cells}) {
    const center = [0,1,2].map(a => bodies.reduce((sum,b) => sum+b.p[a],0)/bodies.length);
    const actual = [], inferred = [];
    let error = 0;
    bodies.forEach(({p}, i) => {
        const [x,y,z] = p.map((v,k) => v-center[k]);
        const s = cells.state.subarray(i*C,(i+1)*C);
        const active = s[3] > .1, white = active && s[7] > 1.5;
        actual.push({x,y,z,active,white});
        if (!active) return;
        const [u,v,w] = [4,5,6].map(k => (s[k]-1)/.24);
        inferred.push({x:u,y:v,z:w,active,white});
        error += Math.hypot(x-u, y-v, z-w);
    });
    return {actual, inferred, error:error/Math.max(1,inferred.length)};
}

function drawCloud(canvas, dots) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0,0,600,600);
    // A fixed front view, with the same scale and projection on both sides.
    for (const {x,y,z,active,white} of dots) {
        ctx.globalAlpha = white ? 1 : Math.min(1, Math.max(.18, .67-y*.17));
        ctx.fillStyle = !active ? '#d5dee2' : white ? '#ff903e' : '#30cfbb';
        ctx.strokeStyle = !active ? '#aebfc9' : '#102841';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(300+53*x, 320-53*(.975*z-.223*y), white ? 12 : 7, 0, Math.PI*2);
        ctx.fill();
        ctx.stroke();
    }
}

export function bindPositions(guide, plant, rule) {
    const slider = $('elapsed'), step = Number(slider.step);
    const frames = [], end = Math.round(Number(slider.max)/step);
    let demo, running = false;
    function draw() {
        const i = Math.min(Math.round(Number(slider.value)/step), frames.length-1);
        const {actual, inferred, error} = frames[i];
        drawCloud($('actual'), actual);
        drawCloud($('inferred'), inferred);
        $('seconds').textContent = (i*step).toFixed(1)+' s';
        slider.setAttribute('aria-valuetext', $('seconds').textContent);
        $('accuracy').textContent = inferred.length+' active · Mean 3D error '+error.toFixed(2)+' m';
    }
    // Run one independent, deterministic emoji flight. Spread the work over
    // frames while the article is open and retain only the samples for scrubbing.
    function advance() {
        if (!guide.open) { running = false; return; }
        const start = performance.now();
        do {
            if (demo.ticks === Math.round(frames.length*step/TICK)) {
                const frame = snapshot(demo);
                for (const dots of [frame.actual, frame.inferred]) {
                    dots.sort((a,b) => Number(a.white)-Number(b.white) || b.y-a.y);
                }
                frames.push(frame);
                if (frames.length > end) break;
            }
            demo.tick();
        } while (performance.now()-start < 6);
        if (frames.length > end || $('positions').getBoundingClientRect().top < innerHeight) draw();
        if (frames.length <= end) requestAnimationFrame(advance);
        else {
            running = false;
            slider.disabled = false;
            demo = null;
        }
    }
    function start() {
        if (!guide.open || running || frames.length > end) return;
        running = true;
        demo ??= new Swarm(plant,rule,2026);
        $('positions').hidden = false;
        requestAnimationFrame(advance);
    }
    slider.oninput = draw;
    $('about').addEventListener('click',start);
    start();
}

export function bindGuide(guide, syncSound) {
    experiment();
    function link(open) {
        const url = new URL(location.href);
        if (open) url.searchParams.set('explain','1');
        else url.searchParams.delete('explain');
        history.replaceState(history.state, '', url);
    }
    $('about').onclick = () => {
        // Fetch all figures on first opening, even on a short phone screen.
        for (const image of guide.querySelectorAll('img')) image.loading = 'eager';
        guide.showModal();
        guide.scrollTop = 0;
        link(true);
        syncSound();
    };
    $('close').onclick = () => guide.close();
    guide.addEventListener('click', e => {
        if (e.target !== guide) return;
        const rect = guide.getBoundingClientRect();
        if (e.clientX < rect.left || e.clientX > rect.right ||
            e.clientY < rect.top || e.clientY > rect.bottom) guide.close();
    });
    guide.addEventListener('close', () => {
        link(false);
        syncSound();
    });
    if (new URLSearchParams(location.search).has('explain')) $('about').click();
}
