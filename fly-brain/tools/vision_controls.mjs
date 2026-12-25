// Does BANC's graded optic-lobe connectome separate an approaching hand from receding, translating, rotating,
// dimming, stationary, walking/saccade self-motion and scrambled wiring?
// Uses the shipped Eye (eye.js, engine.wasm, model/retina.gz) at 2 ms (500 Hz) and brain settings (day.js), with no body.
//   node tools/vision_controls.mjs [seeds]
import fs from 'node:fs';
import zlib from 'node:zlib';
import { Eye, headMatrix, loadRetina, SILENCED_NAN } from '../eye.js';
import { ADAPT, FOODS, SLOW_DNP04, SLOW_DNP11, START } from '../day.js';
import { HAND } from '../things.js';

const nSeeds = +(process.argv[2] || 8);
const neurons = JSON.parse(fs.readFileSync('model/neurons.json', 'utf8'));
const bancBytes = zlib.gunzipSync(fs.readFileSync('model/banc.gz'));
const baseRetinaBytes = new Uint8Array(zlib.gunzipSync(fs.readFileSync(process.env.RETINA || 'model/retina.gz')));
const wasm = await WebAssembly.compile(fs.readFileSync('engine.wasm'));

const typeIdx = name => neurons.cell_type.names.indexOf(name);
const sideOf = i => neurons.side.names[neurons.side.index[i]];
const typed = (...names) => {
    const ks = names.map(typeIdx);
    return neurons.cell_type.index.flatMap((v, i) => (ks.includes(v) ? [i] : []));
};

const TTM = new Set(typed('tergotrochanter_extensor_TT', 'tergotrochanter_extensor_TT_PDMN'));
const GF = neurons.life.GF, PSI = typed('PSI'), DLM = typed('DLM1-4', 'DLM5');
const LPLC2_L = neurons.life.LPLC2.left, LPLC2_R = neurons.life.LPLC2.right;
const LC4_L = neurons.looms.LC4.left, LC4_R = neurons.looms.LC4.right;
const [ID04L] = neurons.named.DNp04.left, [ID04R] = neurons.named.DNp04.right;
const [ID11L] = neurons.named.DNp11.left, [ID11R] = neurons.named.DNp11.right;
const [ID03L] = neurons.named.DNp03.left, [ID03R] = neurons.named.DNp03.right;

function makeRng(seed) {
    let s = (seed >>> 0) || 1;
    return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 2 ** 32; };
}

function permuteInPlace(arr, rng) {
    for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
    return arr;
}

// Parse byte offsets inside RET1 so wiring controls (`interface_shuf`, `ct1_shuf`, `early_rewire`) can generate
// independent seeded realizations directly from `model/retina.gz` with zero extra model files.
function inspectRet1(buf) {
    const pad4 = x => (x % 4 ? x + 4 - (x % 4) : x);
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const nComp = dv.getUint32(4, true), nExc = dv.getUint32(8, true), nInh = dv.getUint32(12, true);
    const nLam = dv.getUint32(16, true), nOut = dv.getUint32(20, true), nGlow = dv.getUint32(24, true);
    let at = 28;
    const paramsOff = at; at += 36;
    const eOffAt = at; at += 4 * (nComp + 1);
    const eDstAt = at; at += 4 * nExc;
    const eWAt   = at; at += 4 * nExc;
    const iOffAt = at; at += 4 * (nComp + 1);
    const iDstAt = at; at += 4 * nInh;
    const iWAt   = at; at += 4 * nInh;
    const lamCompAt  = at; at += 4 * nLam;
    const lamFacetAt = at; at = pad4(at + 2 * nLam);
    const lamKindAt  = at; at = pad4(at + nLam);
    const outCompAt  = at; at += 4 * nOut;
    const outBidAt   = at; at += 4 * nOut;
    const outHzAt    = at; at += 4 * nOut;
    const outFacetAt = at; at = pad4(at + 2 * nOut);
    const outLayerAt = at; at = pad4(at + nOut);
    at += 8 * nGlow;
    const eLeakAt    = at; at += 4 * nComp;
    const tauMAt     = at; at += 4 * nComp;
    const tauSAt     = at; at += 4 * nComp;
    const relBaseAt  = at; at += 4 * nComp;
    const relSlopeAt = at; at += 4 * nComp;
    const relPow2At  = at;
    return {
        nComp, nExc, nInh, nLam, nOut, paramsOff,
        eOffAt, eDstAt, eWAt, iOffAt, iDstAt, iWAt,
        lamCompAt, lamFacetAt, lamKindAt,
        outCompAt, outBidAt, outHzAt, outFacetAt, outLayerAt,
        eLeakAt, tauMAt, tauSAt, relBaseAt, relSlopeAt, relPow2At,
    };
}

const RET_LAYOUT = inspectRet1(baseRetinaBytes);

// Permute outgoing CSC bundles `col -> dst[off[col]..off[col+1]]` across each group of compartments `cols`.
function shuffleCscColumns(offArr, dstArr, wArr, groups, rng) {
    const nComp = offArr.length - 1;
    const colMap = new Uint32Array(nComp);
    for (let j = 0; j < nComp; j++) colMap[j] = j;
    for (const grp of groups) {
        if (grp.length <= 1) continue;
        const perm = permuteInPlace(Uint32Array.from(grp), rng);
        for (let k = 0; k < grp.length; k++) colMap[grp[k]] = perm[k];
    }
    const newOff = new Uint32Array(nComp + 1);
    let cur = 0;
    for (let j = 0; j < nComp; j++) {
        newOff[j] = cur;
        const src = colMap[j];
        cur += offArr[src + 1] - offArr[src];
    }
    newOff[nComp] = cur;
    const newDst = new Uint32Array(dstArr.length);
    const newW = new Float32Array(wArr.length);
    for (let j = 0; j < nComp; j++) {
        const src = colMap[j], a = offArr[src], b = offArr[src + 1], dst0 = newOff[j];
        for (let k = 0; k < b - a; k++) {
            newDst[dst0 + k] = dstArr[a + k];
            newW[dst0 + k] = wArr[a + k];
        }
    }
    offArr.set(newOff); dstArr.set(newDst); wArr.set(newW);
}

function buildVariantRetina(kind, seed) {
    if (!kind || kind === 'anatomical') return baseRetinaBytes;
    const copy = baseRetinaBytes.slice();
    const L = RET_LAYOUT, rng = makeRng(seed);
    const b = copy.buffer, o = copy.byteOffset;

    if (kind === 'interface_shuf') {
        // Exact within-class, within-eye output permutation (`out_brain_id`), preserving every compartment's time series.
        const outBid = new Uint32Array(b, o + L.outBidAt, L.nOut);
        const outHz  = new Float32Array(b, o + L.outHzAt, L.nOut);
        const outFac = new Uint16Array(b, o + L.outFacetAt, L.nOut);
        const outLay = new Uint8Array(b, o + L.outLayerAt, L.nOut);
        const buckets = new Map();
        for (let k = 0; k < L.nOut; k++) {
            const eye = outFac[k] < 691 ? 0 : 1;
            const key = `${eye}_${outLay[k]}_${Math.round(outHz[k])}`;
            if (!buckets.has(key)) buckets.set(key, []);
            buckets.get(key).push(k);
        }
        for (const idxs of buckets.values()) {
            if (idxs.length <= 1) continue;
            const vals = permuteInPlace(idxs.map(k => outBid[k]), rng);
            for (let m = 0; m < idxs.length; m++) outBid[idxs[m]] = vals[m];
        }
        return copy;
    }

    const eOff = new Uint32Array(b, o + L.eOffAt, L.nComp + 1);
    const eDst = new Uint32Array(b, o + L.eDstAt, L.nExc);
    const eW   = new Float32Array(b, o + L.eWAt, L.nExc);
    const iOff = new Uint32Array(b, o + L.iOffAt, L.nComp + 1);
    const iDst = new Uint32Array(b, o + L.iDstAt, L.nInh);
    const iW   = new Float32Array(b, o + L.iWAt, L.nInh);
    const lamComp = new Uint32Array(b, o + L.lamCompAt, L.nLam);
    const lamFac  = new Uint16Array(b, o + L.lamFacetAt, L.nLam);
    const eLeak   = new Float32Array(b, o + L.eLeakAt, L.nComp);
    const tauM    = new Float32Array(b, o + L.tauMAt, L.nComp);
    const tauS    = new Float32Array(b, o + L.tauSAt, L.nComp);
    const relBase = new Float32Array(b, o + L.relBaseAt, L.nComp);
    const relSlp  = new Float32Array(b, o + L.relSlopeAt, L.nComp);
    const relPow2 = new Uint8Array(b, o + L.relPow2At, L.nComp);
    const params  = new Float32Array(b, o + L.paramsOff, 9);

    let rightStart = L.nComp;
    for (let k = 0; k < L.nLam; k++) if (lamFac[k] >= 691 && lamComp[k] < rightStart) rightStart = lamComp[k];
    const eyeSpans = [[0, rightStart], [rightStart, L.nComp]];

    if (kind === 'ct1_shuf') {
        // Destroy local CT1 input->output column correspondence (`W_out[:, P(c)]`) within each eye & neuropil.
        const groups = [];
        for (const [a, z] of eyeSpans) {
            const me = [], lo = [];
            for (let c = a; c < z; c++) {
                if (Math.abs(tauM[c] - 3.5) < 0.05 && Math.abs(tauS[c] - 9.0) < 0.05) {
                    if (Math.abs(relSlp[c] - 2.50) < 0.03) me.push(c);
                    else if (Math.abs(relSlp[c] - 2.60) < 0.03) lo.push(c);
                }
            }
            groups.push(me, lo);
        }
        shuffleCscColumns(iOff, iDst, iW, groups, rng);
        return copy;
    }

    if (kind === 'early_rewire') {
        // Permute outgoing bundles within every early lamina/medulla/lobula cell class (`L1..Tm9, CT1_ME, CT1_LO`) per eye,
        // then recompute homeostatic gray `e_leak` by the identical procedure as `tools/export_retina.py`.
        const isCt1Me = c => Math.abs(tauM[c] - 3.5) < 0.05 && Math.abs(tauS[c] - 9.0) < 0.05 && Math.abs(relSlp[c] - 2.50) < 0.03;
        const isTm2Out = c => Math.abs(tauM[c] - 6.0) < 0.05 && Math.abs(relBase[c] - (-0.23)) < 0.02;
        const groups = [];
        for (const [a, z] of eyeSpans) {
            const buckets = new Map();
            for (let c = a; c < z; c++) {
                // Early lamina/medulla/lobula classes all have `relPow2 == 0` and `relBase >= 0`
                if (relPow2[c] !== 0 || relBase[c] < -1e-4) continue;
                let tag = `${tauM[c].toFixed(1)}_${tauS[c].toFixed(1)}_${relBase[c].toFixed(2)}_${relSlp[c].toFixed(2)}`;
                // Separate Mi1 (projects to CT1_ME) from L5, and Tm2 (projects to Tm2_term) from Tm1
                if (Math.abs(tauM[c] - 8.0) < 0.05 && Math.abs(tauS[c] - 8.0) < 0.05) {
                    let toCt1 = 0, toTm2t = 0;
                    for (let e = eOff[c]; e < eOff[c + 1]; e++) {
                        if (isCt1Me(eDst[e])) toCt1 = 1;
                        if (isTm2Out(eDst[e]) && Math.abs(eW[e] - 2.0) < 0.05) toTm2t = 1;
                    }
                    tag += `_${toCt1}_${toTm2t}`;
                }
                if (!buckets.has(tag)) buckets.set(tag, []);
                buckets.get(tag).push(c);
            }
            for (const g of buckets.values()) groups.push(g);
        }
        shuffleCscColumns(eOff, eDst, eW, groups, rng);
        shuffleCscColumns(iOff, iDst, iW, groups, rng);

        // Recompute gray homeostatic `e_leak` for first-order targets of L1 (relBase=0.45) and L3 (relBase=0.30)
        const gPhoto0 = params[6], eExc = params[7], eInh = params[8];
        const ge0 = new Float32Array(L.nComp), gi0 = new Float32Array(L.nComp);
        const isL1 = new Uint8Array(L.nComp), isL3 = new Uint8Array(L.nComp);
        for (let c = 0; c < L.nComp; c++) {
            if (Math.abs(relBase[c] - 0.45) < 0.01) isL1[c] = 1;
            else if (Math.abs(relBase[c] - 0.30) < 0.01) isL3[c] = 1;
        }
        for (let c = 0; c < L.nComp; c++) {
            const q = isL1[c] ? 0.45 : isL3[c] ? 0.30 : 0;
            if (!q) continue;
            for (let e = eOff[c]; e < eOff[c + 1]; e++) ge0[eDst[e]] += eW[e] * q;
            for (let e = iOff[c]; e < iOff[c + 1]; e++) gi0[iDst[e]] += iW[e] * q;
        }
        for (let c = 0; c < L.nComp; c++) {
            if (isL1[c] || isL3[c] || (Math.abs(tauM[c] - 6.0) < 0.05 && Math.abs(tauS[c] - 4.0) < 0.05)) {
                eLeak[c] = -gPhoto0 * eInh;
            } else if (Math.abs(tauM[c] - 15.0) < 0.05 && Math.abs(tauS[c] - 45.0) < 0.05) {
                // Mi9 (v_rest = 0.16 when driven by L3)
                eLeak[c] = ge0[c] > 1e-5 ? 0.16 * (1 + ge0[c] + gi0[c]) - ge0[c] * eExc - gi0[c] * eInh : 0;
            } else if ((Math.abs(tauM[c] - 8.0) < 0.05 && Math.abs(tauS[c] - 8.0) < 0.05 && relSlp[c] > 2.39 && (ge0[c] + gi0[c]) > 1e-5)
                    || (Math.abs(tauM[c] - 15.0) < 0.05 && Math.abs(tauS[c] - 50.0) < 0.05)) {
                // Mi1, L5, Tm3, Tm9
                eLeak[c] = -ge0[c] * eExc - gi0[c] * eInh;
            }
        }
        return copy;
    }
    throw new Error(`Unknown retina variant: ${kind}`);
}

function makeBrain(seed) {
    const w = new WebAssembly.Instance(wasm).exports, p = w.alloc(bancBytes.length);
    new Uint8Array(w.memory.buffer, p, bancBytes.length).set(bancBytes);
    w.init(p, bancBytes.length, seed);
    w.set_adaptation(ADAPT.step, ADAPT.tau);
    for (const i of SILENCED_NAN) w.set_silenced(i, true);
    for (const g of GF) {
        for (const h of GF) if (h !== g) w.link(g, h, 2);
        for (const t of TTM) if (sideOf(t) === sideOf(g)) w.link(g, t, 8);
        for (const q of PSI) w.link(g, q, 5);
    }
    for (const q of PSI) for (const m of DLM) if (sideOf(m) !== sideOf(q)) w.link(q, m, 9);
    return w;
}

const STOPS = 7, BRAKE = 4, HOLD = 0.6, FAN = 0.3, FAN_HZ = 3;
const BASE_FOODS = FOODS.map(([x, y]) => ({ x, y, r: 0.45, amount: 1 }));
const HEAD_POS = [START.x, START.y, 0.16], HEAD_MAT = headMatrix(START.heading);

function handAxes(from, a, t, swish = true) {
    const g = swish ? FAN * Math.sin(2 * Math.PI * FAN_HZ * t) : 0, tg = [-Math.sin(a), Math.cos(a), 0];
    const x = tg.map((v, i) => Math.cos(g) * v + Math.sin(g) * from[i]);
    const z = from.map((v, i) => Math.cos(g) * v - Math.sin(g) * tg[i]);
    const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    return [...x, ...y, ...z];
}

function makeStim(kind, { fromSide = 0, speed = 30, degPerSec = 55 } = {}) {
    const aim = [START.x, START.y, 0.16 + HAND.half[1]], up = 0.1, a = START.heading + fromSide;
    const from = [Math.cos(up) * Math.cos(a), Math.cos(up) * Math.sin(a), Math.sin(up)];
    const deg = s => 2 * Math.atan2(HAND.half[1], Math.max(s - HAND.half[2], 0.5)) * 180 / Math.PI;

    if (kind === 'wave') {
        let s = 30, held = 0;
        const traj = [];
        for (let ms = 0; ms <= 2500; ms++) {
            traj.push(s);
            if (s > STOPS + 0.05) s -= speed * Math.min(1, Math.sqrt((s - STOPS) / BRAKE)) * 0.001;
            else { held += 0.001; if (held > HOLD) break; }
        }
        const dur = traj.length * 0.001;
        return {
            dur,
            deg: t => deg(traj[Math.min(traj.length - 1, Math.max(0, Math.floor(t * 1000)))]),
            pose: t => {
                if (t < 0 || t > dur) return { headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS, object: null };
                const sNow = traj[Math.min(traj.length - 1, Math.max(0, Math.floor(t * 1000)))];
                return {
                    headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS,
                    object: { at: aim.map((v, i) => v + sNow * from[i]), axes: handAxes(from, a, t, true) },
                };
            },
        };
    }
    if (kind === 'recede') {
        const dur = 0.85;
        return {
            dur,
            deg: t => deg(Math.min(30, STOPS + speed * Math.max(0, t))),
            pose: t => {
                if (t > dur) return { headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS, object: null };
                const sNow = t <= 0 ? STOPS : Math.min(30, STOPS + speed * t);
                return {
                    headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS,
                    object: { at: aim.map((v, i) => v + sNow * from[i]), axes: handAxes(from, a, 0, false) },
                };
            },
        };
    }
    if (kind === 'translate') {
        const span = 90, dur = span / degPerSec, d = 16;
        return {
            dur, deg: () => deg(d),
            pose: t => {
                if (t > dur) return { headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS, object: null };
                const az = START.heading + (-115 + span * Math.max(0, Math.min(1, t / dur))) * Math.PI / 180;
                const fr = [Math.cos(up) * Math.cos(az), Math.cos(up) * Math.sin(az), Math.sin(up)];
                return {
                    headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS,
                    object: { at: aim.map((v, i) => v + d * fr[i]), axes: handAxes(fr, az, 0, false) },
                };
            },
        };
    }
    if (kind === 'stationary') {
        const dur = 0.85, d = 14, obj = { at: aim.map((v, i) => v + d * from[i]), axes: handAxes(from, a, 0, false) };
        return { dur, deg: () => deg(d), pose: () => ({ headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS, object: obj }) };
    }
    if (kind === 'dimming') {
        const dur = 0.6;
        return {
            dur, deg: () => 180,
            lumScale: t => t <= 0 ? 1 : t <= 0.5 ? 1 - 0.82 * (t / 0.5) : t <= dur ? 0.18 : 1,
        };
    }
    if (kind === 'rotation') {
        const dur = 0.7, om = degPerSec * Math.PI / 180;
        return {
            dur, deg: () => 180,
            pose: t => ({
                headPos: HEAD_POS,
                headXmat: headMatrix(START.heading + (t > 0 ? om * Math.min(t, dur) : 0)),
                foods: BASE_FOODS, object: null,
            }),
        };
    }
    if (kind === 'saccade') {
        // Real fly flight saccade in the 3D kitchen: peak 43 rad/s (2,464 deg/s), FWHM 40 ms, 27 deg banked roll (day.js)
        const dur = 0.45, sd = 0.04 / 2.355, tMid = 0.15;
        let yaw = 0;
        const yaws = [], rolls = [];
        for (let ms = 0; ms <= 500; ms++) {
            const u = ms * 0.001 - tMid, g = Math.exp(-u * u / (2 * sd * sd));
            yaw += 43 * g * 0.001;
            yaws.push(yaw);
            rolls.push(27 * (Math.PI / 180) * g);
        }
        return {
            dur, deg: () => 180,
            pose: t => {
                const idx = Math.max(0, Math.min(yaws.length - 1, Math.floor(Math.max(0, t) * 1000)));
                return {
                    headPos: [START.x, START.y, 4.0],
                    headXmat: headMatrix(START.heading + yaws[idx], 0.6, rolls[idx]),
                    foods: BASE_FOODS, object: null,
                };
            },
        };
    }
    if (kind === 'walk_rock') {
        // 12.3 Hz tripod walking across the 3D wood table (2.2 cm/s translation + unstabilized head rocking ~750 deg/s)
        const dur = 0.85, w = 2 * Math.PI * 12.3;
        return {
            dur, deg: () => 180,
            pose: t => {
                const u = Math.max(0, Math.min(t, dur));
                return {
                    headPos: [START.x + 2.2 * u * Math.cos(START.heading), START.y + 2.2 * u * Math.sin(START.heading), 0.16 + 0.012 * Math.sin(2 * w * u)],
                    headXmat: headMatrix(START.heading + 0.14 * Math.sin(w * u), 0.09 * Math.cos(2 * w * u), 0.12 * Math.sin(w * u + 0.7)),
                    foods: BASE_FOODS, object: null,
                };
            },
        };
    }
    throw new Error(kind);
}

const CASES = [
    ['Wave right 30 cm/s',            makeStim('wave', { fromSide: -1.2, speed: 30 }), () => 'anatomical'],
    ['Wave front 30 cm/s',            makeStim('wave', { fromSide:  0.0, speed: 30 }), () => 'anatomical'],
    ['Wave left 30 cm/s',             makeStim('wave', { fromSide: +1.2, speed: 30 }), () => 'anatomical'],
    ['Interface shuf right 30 cm/s',  makeStim('wave', { fromSide: -1.2, speed: 30 }), s => ['interface_shuf', 100 + s]],
    ['Interface shuf front 30 cm/s',  makeStim('wave', { fromSide:  0.0, speed: 30 }), s => ['interface_shuf', 200 + s]],
    ['Interface shuf left 30 cm/s',   makeStim('wave', { fromSide: +1.2, speed: 30 }), s => ['interface_shuf', 300 + s]],
    ['CT1 shuf right 30 cm/s',        makeStim('wave', { fromSide: -1.2, speed: 30 }), s => ['ct1_shuf', 400 + s]],
    ['CT1 shuf front 30 cm/s',        makeStim('wave', { fromSide:  0.0, speed: 30 }), s => ['ct1_shuf', 500 + s]],
    ['CT1 shuf left 30 cm/s',         makeStim('wave', { fromSide: +1.2, speed: 30 }), s => ['ct1_shuf', 600 + s]],
    ['Early rewire right 30 cm/s',    makeStim('wave', { fromSide: -1.2, speed: 30 }), s => ['early_rewire', 700 + s]],
    ['Early rewire front 30 cm/s',    makeStim('wave', { fromSide:  0.0, speed: 30 }), s => ['early_rewire', 800 + s]],
    ['Early rewire left 30 cm/s',     makeStim('wave', { fromSide: +1.2, speed: 30 }), s => ['early_rewire', 900 + s]],
    ['Receding hand right 30 cm/s',   makeStim('recede', { fromSide: -1.2, speed: 30 }), () => 'anatomical'],
    ['Receding hand front 30 cm/s',   makeStim('recede', { fromSide:  0.0, speed: 30 }), () => 'anatomical'],
    ['Translating hand 55 deg/s',     makeStim('translate', { degPerSec: 55 }), () => 'anatomical'],
    ['Translating hand 120 deg/s',    makeStim('translate', { degPerSec: 120 }), () => 'anatomical'],
    ['Stationary hand 14 cm',         makeStim('stationary', { fromSide: -1.2 }), () => 'anatomical'],
    ['Whole-eye dimming',             makeStim('dimming'), () => 'anatomical'],
    ['Whole-field yaw 115 deg/s',     makeStim('rotation', { degPerSec: 115 }), () => 'anatomical'],
    ['Whole-field yaw 230 deg/s',     makeStim('rotation', { degPerSec: 230 }), () => 'anatomical'],
    ['Flight saccade 2464 deg/s',     makeStim('saccade'), () => 'anatomical'],
    ['Walking tripod head rock',      makeStim('walk_rock'), () => 'anatomical'],
];

const avg = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
const a50 = Math.exp(-0.001 / 0.05);

for (const [label, stim, variantFn] of CASES) {
    let jumps = 0, fast = 0;
    const degs = [], lplc2 = [], lc4 = [], pk04 = [], pk11 = [], pk03L = [], pk03R = [], tails = [];
    const stimMs = Math.round(stim.dur * 1000), totalMs = stimMs + 400;
    for (let s = 1; s <= nSeeds; s++) {
        const vSpec = variantFn(s);
        const retBytes = Array.isArray(vSpec) ? buildVariantRetina(vSpec[0], vSpec[1]) : baseRetinaBytes;
        const brain = makeBrain(s);
        loadRetina(brain, retBytes);
        const eye = new Eye();
        let baseLum = null;
        if (stim.lumScale) {
            eye.reset(brain, { headPos: HEAD_POS, headXmat: HEAD_MAT, foods: BASE_FOODS, object: null });
            baseLum = Float32Array.from(new Float32Array(brain.memory.buffer, brain.retina_lum(), 1382));
        } else {
            eye.reset(brain, stim.pose(-0.002));
        }

        const counts = new Uint32Array(neurons.count);
        let f04L = 0, f04R = 0, f11L = 0, f11R = 0, f03L = 0, f03R = 0;
        let m04 = 0, m11 = 0, m03L = 0, m03R = 0, trig = null, isFast = false, tail = 0, cleared = false;
        for (let ms = 0; ms < totalMs; ms++) {
            const t = ms * 0.001;
            if (ms % 2 === 0) {
                if (ms < stimMs) {
                    if (stim.lumScale) {
                        const scale = stim.lumScale(t);
                        const lum = new Float32Array(brain.memory.buffer, brain.retina_lum(), 1382);
                        for (let k = 0; k < 1382; k++) lum[k] = baseLum[k] * scale;
                        brain.retina_step_lum();
                    } else {
                        eye.step(brain, stim.pose(t));
                    }
                } else if (!cleared) {
                    cleared = true;
                    eye.clear(brain);
                }
            }
            const m = brain.run(10), sp = new Uint32Array(brain.memory.buffer, brain.spikes(), 2 * m);
            let c04L = 0, c04R = 0, c11L = 0, c11R = 0, c03L = 0, c03R = 0;
            for (let j = 1; j < sp.length; j += 2) {
                const id = sp[j];
                if (ms < stimMs) {
                    counts[id]++;
                    if (TTM.has(id)) { if (trig === null) trig = stim.deg(t); isFast = true; }
                    if (id === ID04L) c04L++; else if (id === ID04R) c04R++;
                    else if (id === ID11L) c11L++; else if (id === ID11R) c11R++;
                    else if (id === ID03L) c03L++; else if (id === ID03R) c03R++;
                } else if (ms >= totalMs - 250) tail++;
            }
            if (ms < stimMs) {
                f04L = f04L * a50 + (1 - a50) * c04L * 1000; f04R = f04R * a50 + (1 - a50) * c04R * 1000;
                f11L = f11L * a50 + (1 - a50) * c11L * 1000; f11R = f11R * a50 + (1 - a50) * c11R * 1000;
                f03L = f03L * a50 + (1 - a50) * c03L * 1000; f03R = f03R * a50 + (1 - a50) * c03R * 1000;
                m04 = Math.max(m04, f04L, f04R); m11 = Math.max(m11, f11L, f11R);
                m03L = Math.max(m03L, f03L); m03R = Math.max(m03R, f03R);
                if (trig === null && (Math.max(f04L, f04R) > SLOW_DNP04 || Math.max(f11L, f11R) > SLOW_DNP11)) trig = stim.deg(t);
            }
        }
        if (trig !== null) { jumps++; if (isFast) fast++; degs.push(trig); }
        const rateOf = arr => arr.reduce((p, i) => p + counts[i] / stim.dur, 0) / arr.length;
        lplc2.push(Math.max(rateOf(LPLC2_L), rateOf(LPLC2_R)));
        lc4.push(Math.max(rateOf(LC4_L), rateOf(LC4_R)));
        pk04.push(m04); pk11.push(m11); pk03L.push(m03L); pk03R.push(m03R); tails.push(tail / 0.25);
    }
    console.log(
        `${label.padEnd(28)} | jumps ${String(jumps).padStart(2)}/${nSeeds} (fast ${String(fast).padStart(2)}) ` +
        `at ${(degs.length ? avg(degs).toFixed(0) + ' deg' : '-').padStart(6)} | ` +
        `LPLC2 ${avg(lplc2).toFixed(1).padStart(4)} Hz  LC4 ${avg(lc4).toFixed(1).padStart(4)} Hz  ` +
        `DNp04 ${avg(pk04).toFixed(0).padStart(3)}  DNp11 ${avg(pk11).toFixed(0).padStart(3)}  ` +
        `DNp03 ${avg(pk03L).toFixed(0).padStart(2)}/${avg(pk03R).toFixed(0).padStart(2)}  ` +
        `tail ${avg(tails).toFixed(0)}/s`
    );
}
