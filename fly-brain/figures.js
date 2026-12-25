// The article's data figures: whole-brain recovery after input (data/rest.json, tools/fig_rest.mjs)
// and the live compound-eye readout in #hand (691 ommatidia per eye + measured T4/T5 motion responses).
import { buildFacetCoords } from './eye.js';

const SERIES = [
    { key: 'original', name: 'Original rule', color: '#b7791f', dash: '' },
    { key: 'noSerotonin', name: 'No serotonin synapses', color: '#c2185b', dash: '6 3' },
    { key: 'adapting', name: 'No serotonin synapses, with adaptation (this page)', color: '#1f6fa8', dash: '' },
];
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent?.appendChild(e); return e; };
const nice = v => { const p = 10 ** Math.floor(Math.log10(v)), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };

function panel(root, data, k, tip) {
    const W = 460, H = 220, M = { l: 52, r: 12, t: 24, b: 34 }, input = data.inputs[k], n = data.seconds * 1000 / data.binMs;
    const top = nice(Math.max(...SERIES.flatMap(s => data.series[s.key][k])));
    const x = i => M.l + (W - M.l - M.r) * (i + 0.5) / n, y = v => H - M.b - (H - M.t - M.b) * v / top;
    const box = document.createElement('div'); box.className = 'fig-panel'; root.appendChild(box);
    const title = document.createElement('p'); title.className = 'fig-title'; title.textContent = input.name; box.appendChild(title);
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Spikes per second over ${data.seconds} seconds: ${input.name}, on for ${input.on} s. The table below has the values.` }, box);
    el('rect', { x: M.l, y: M.t, width: (W - M.l - M.r) * input.on / data.seconds, height: H - M.t - M.b, fill: 'rgba(0,0,0,0.05)' }, svg);
    el('text', { x: M.l + 6, y: M.t + 14, class: 'fig-note' }, svg).textContent = 'input on';
    for (let i = 0; i <= 2; i++) {
        const v = top * i / 2;
        el('line', { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: 'rgba(0,0,0,0.1)' }, svg);
        el('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end', class: 'fig-axis' }, svg).textContent = v.toLocaleString('en-US');
    }
    for (let s = 0; s <= data.seconds; s++) el('text', { x: M.l + (W - M.l - M.r) * s / data.seconds, y: H - M.b + 16, 'text-anchor': 'middle', class: 'fig-axis' }, svg).textContent = s;
    el('text', { x: (W + M.l - M.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'fig-axis' }, svg).textContent = 'seconds';
    for (const s of SERIES) el('polyline', { points: data.series[s.key][k].map((v, i) => `${x(i)},${y(v)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dash, 'stroke-linejoin': 'round' }, svg);
    const cross = el('line', { y1: M.t, y2: H - M.b, stroke: 'rgba(0,0,0,0.35)', visibility: 'hidden' }, svg);
    const dots = SERIES.map(s => el('circle', { r: 4, fill: s.color, stroke: '#fff', 'stroke-width': 2, visibility: 'hidden' }, svg));
    const hit = el('rect', { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: 'transparent' }, svg);
    const move = e => {
        const r = svg.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - r.left) * W / r.width - M.l) / (W - M.l - M.r) * n - 0.5)));
        cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
        SERIES.forEach((s, j) => { dots[j].setAttribute('cx', x(i)); dots[j].setAttribute('cy', y(data.series[s.key][k][i])); dots[j].setAttribute('visibility', 'visible'); });
        tip.innerHTML = `<b>${((i + 0.5) * data.binMs / 1000).toFixed(2)} s</b>` + SERIES.map(s => `<span><i style="background:${s.color}"></i>${s.name}: ${data.series[s.key][k][i].toLocaleString('en-US')}</span>`).join('');
        tip.hidden = false;
        const host = root.getBoundingClientRect(), left = e.clientX - host.left;
        tip.style.left = `${Math.min(left + 12, host.width - tip.offsetWidth)}px`; tip.style.top = `${e.clientY - host.top + 12}px`;
    };
    hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
    hit.addEventListener('pointerleave', () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.forEach(d => d.setAttribute('visibility', 'hidden')); });
}

export async function restFigure(id) {
    const root = document.getElementById(id), data = await fetch('data/rest.json').then(r => r.json());
    const legend = root.querySelector('.fig-legend'), panels = root.querySelector('.fig-panels'), table = root.querySelector('tbody');
    legend.innerHTML = SERIES.map(s => `<span><svg width="26" height="8" aria-hidden="true"><line x1="0" x2="26" y1="4" y2="4" stroke="${s.color}" stroke-width="2" stroke-dasharray="${s.dash}"/></svg>${s.name}</span>`).join('');
    const tip = document.createElement('div'); tip.className = 'fig-tip'; tip.hidden = true; root.appendChild(tip);
    for (const k of Object.keys(data.inputs)) panel(panels, data, k, tip);
    // the same numbers as a table: during input, and in the last 0.5 s
    const during = (v, on) => { const b = on * 1000 / data.binMs, a = v.slice(Math.floor(b / 2), b); return a.reduce((x, y) => x + y, 0) / a.length; };
    const end = v => { const a = v.slice(-Math.round(500 / data.binMs)); return a.reduce((x, y) => x + y, 0) / a.length; };
    const f = v => (Math.round(v / 100) * 100).toLocaleString('en-US');
    table.innerHTML = Object.keys(data.inputs).flatMap(k => SERIES.map(s => `<tr><td>${data.inputs[k].name}</td><td class="word">${s.name}</td><td>${f(during(data.series[s.key][k], data.inputs[k].on))}</td><td>${f(end(data.series[s.key][k]))}</td></tr>`)).join('');
}

// Live compound-eye figure in #hand: post-optical brightness (Voronoi ommatidia, warm white to charcoal)
// and measured T4/T5 motion-cell responses (fixed scale, oriented along each cell's measured preferred direction).
export function createEyeFigure(lumCanvas, motCanvas) {
    if (!lumCanvas || !motCanvas) return null;
    const W = lumCanvas.width, H = lumCanvas.height;
    const lumCtx = lumCanvas.getContext('2d'), motCtx = motCanvas.getContext('2d');
    const left = buildFacetCoords('left'), right = buildFacetCoords('right');

    const RX = W * 0.205, RY = H * 0.435, CY = H * 0.505;
    const CX_L = W * 0.262, CX_R = W * 0.738;
    const fx = new Float32Array(1382), fy = new Float32Array(1382);

    // Bijective elliptical-grid mapping of [-90..90 deg] x [-72..72 deg] onto the compound-eye ellipse:
    // U = u * sqrt(1 - 0.5 * v^2), V = v * sqrt(1 - 0.5 * u^2) => U^2 + V^2 = 1 - (1 - u^2)(1 - v^2) <= 1.
    const projectEye = (coords, base, cx, azCenter) => {
        for (let i = 0; i < coords.count; i++) {
            const u = Math.max(-1, Math.min(1, -(coords.az[i] - azCenter) / 90));
            const v = Math.max(-1, Math.min(1, -coords.el[i] / 72));
            const U = u * Math.sqrt(1 - 0.5 * v * v);
            const V = v * Math.sqrt(1 - 0.5 * u * u);
            fx[base + i] = cx + U * RX;
            fy[base + i] = CY + V * RY;
        }
    };
    projectEye(left, 0, CX_L, 72);
    projectEye(right, 691, CX_R, -72);

    // Precompute Voronoi facet lookup + subtle facet-seam flag for every pixel inside both compound-eye ellipses
    const activePx = [], activeFacet = [], activeSeam = [];
    const rxPad = RX + 2.5, ryPad = RY + 2.5;
    for (let y = 0; y < H; y++) {
        const ny = (y - CY) / ryPad;
        if (Math.abs(ny) > 1) continue;
        const spanX = rxPad * Math.sqrt(Math.max(0, 1 - ny * ny));
        for (let side = 0; side < 2; side++) {
            const cx = side === 0 ? CX_L : CX_R, f0 = side * 691, f1 = f0 + 691;
            const xMin = Math.max(0, Math.floor(cx - spanX)), xMax = Math.min(W - 1, Math.ceil(cx + spanX));
            for (let x = xMin; x <= xMax; x++) {
                let b1 = 1e12, b2 = 1e12, best = f0;
                for (let f = f0; f < f1; f++) {
                    const dx = x - fx[f], dy = y - fy[f], d2 = dx * dx + dy * dy;
                    if (d2 < b1) { b2 = b1; b1 = d2; best = f; }
                    else if (d2 < b2) b2 = d2;
                }
                activePx.push(y * W + x);
                activeFacet.push(best);
                activeSeam.push(Math.sqrt(b2) - Math.sqrt(b1) < 0.7 ? 1 : 0);
            }
        }
    }
    const pxIdx = Uint32Array.from(activePx), pxFac = Uint16Array.from(activeFacet), pxSeam = Uint8Array.from(activeSeam);
    const offCanvas = document.createElement('canvas');
    offCanvas.width = W; offCanvas.height = H;
    const offCtx = offCanvas.getContext('2d');
    const img = offCtx.createImageData(W, H), img32 = new Uint32Array(img.data.buffer);
    img32.fill(0xffffffff); // --surface (#ffffff)

    // Precompute 256-entry warm-charcoal (#222426) -> warm-paper (#faf9f5) ramp (little-endian ABGR)
    const lutNorm = new Uint32Array(256), lutSeam = new Uint32Array(256);
    for (let v = 0; v < 256; v++) {
        const u = Math.pow(v / 255, 0.88);
        const r = Math.round(34 + 216 * u), g = Math.round(36 + 213 * u), b = Math.round(38 + 207 * u);
        lutNorm[v] = (255 << 24) | (b << 16) | (g << 8) | r;
        const rs = Math.round(r * 0.92 + 205 * 0.08), gs = Math.round(g * 0.92 + 202 * 0.08), bs = Math.round(b * 0.92 + 198 * 0.08);
        lutSeam[v] = (255 << 24) | (bs << 16) | (gs << 8) | rs;
    }

    const traceEyes = ctx => {
        ctx.beginPath();
        ctx.ellipse(CX_L, CY, RX, RY, 0, 0, 2 * Math.PI);
        ctx.moveTo(CX_R + RX, CY);
        ctx.ellipse(CX_R, CY, RX, RY, 0, 0, 2 * Math.PI);
    };

    const parseHex = hex => {
        const s = hex.replace('#', '').trim();
        if (s.length === 6) return [parseInt(s.slice(0, 2), 16), parseInt(s.slice(2, 4), 16), parseInt(s.slice(4, 6), 16)];
        return [209, 59, 16];
    };

    return {
        update(eye) {
            if (!eye?.lum || !eye?.motion) return;
            const { lum, motion } = eye;
            for (let i = 0; i < pxIdx.length; i++) {
                const lv = lum[pxFac[i]];
                img32[pxIdx[i]] = pxSeam[i] ? lutSeam[lv] : lutNorm[lv];
            }
            offCtx.putImageData(img, 0, 0);
            lumCtx.fillStyle = '#ffffff';
            lumCtx.fillRect(0, 0, W, H);
            lumCtx.save();
            traceEyes(lumCtx);
            lumCtx.clip();
            lumCtx.drawImage(offCanvas, 0, 0);
            lumCtx.restore();
            lumCtx.strokeStyle = 'rgba(29, 31, 33, 0.22)';
            lumCtx.lineWidth = 1.5;
            traceEyes(lumCtx);
            lumCtx.stroke();

            motCtx.fillStyle = '#ffffff';
            motCtx.fillRect(0, 0, W, H);
            motCtx.save();
            traceEyes(motCtx);
            motCtx.clip();

            // Quiet resting ommatidia
            motCtx.fillStyle = 'rgba(29, 31, 33, 0.13)';
            motCtx.beginPath();
            for (let f = 0; f < 1382; f++) {
                motCtx.moveTo(fx[f] + 1.25, fy[f]);
                motCtx.arc(fx[f], fy[f], 1.25, 0, 2 * Math.PI);
            }
            motCtx.fill();

            // Live measured T4/T5 activity on a fixed scale (oriented along each cell's measured preferred direction)
            const [ar, ag, ab] = parseHex(getComputedStyle(document.body).getPropertyValue('--accent') || '#d13b10');
            motCtx.lineCap = 'round';
            for (let f = 0; f < 1382; f++) {
                const b4 = 4 * f;
                const m0 = motion[b4] / 255, m1 = motion[b4 + 1] / 255, m2 = motion[b4 + 2] / 255, m3 = motion[b4 + 3] / 255;
                const tot = m0 + m1 + m2 + m3;
                if (tot < 0.025) continue;
                const amp = Math.min(1, tot * 1.25);
                // 0 = front-to-back (away from midline), 1 = back-to-front (toward midline), 2 = upward, 3 = downward
                const sgnX = f < 691 ? 1 : -1;
                const vx = (m1 - m0) * sgnX, vy = m3 - m2;
                const mag = Math.hypot(vx, vy);
                const alpha = (0.22 + 0.78 * amp).toFixed(3);
                const col = `rgba(${ar}, ${ag}, ${ab}, ${alpha})`;
                const x = fx[f], y = fy[f];
                if (mag > 0.02) {
                    const ux = vx / mag, uy = vy / mag, len = 4.5 + 7.5 * amp;
                    const x0 = x - ux * len * 0.35, y0 = y - uy * len * 0.35;
                    const x1 = x + ux * len * 0.65, y1 = y + uy * len * 0.65;
                    motCtx.strokeStyle = col;
                    motCtx.lineWidth = 1.4 + 1.5 * amp;
                    motCtx.beginPath();
                    motCtx.moveTo(x0, y0);
                    motCtx.lineTo(x1, y1);
                    motCtx.stroke();
                    motCtx.fillStyle = col;
                    motCtx.beginPath();
                    motCtx.arc(x1, y1, 1.5 + 1.1 * amp, 0, 2 * Math.PI);
                    motCtx.fill();
                } else {
                    motCtx.fillStyle = col;
                    motCtx.beginPath();
                    motCtx.arc(x, y, 1.8 + 2.0 * amp, 0, 2 * Math.PI);
                    motCtx.fill();
                }
            }
            motCtx.restore();
            motCtx.strokeStyle = 'rgba(29, 31, 33, 0.22)';
            motCtx.lineWidth = 1.5;
            traceEyes(motCtx);
            motCtx.stroke();
        },
    };
}
