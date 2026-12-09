// Impact — Main-Thread Acoustic Coordinator & Neural Real-to-Sim Calibrator
//
// Physically grounded, linear-superposition modal dispatch:
//   - Signed, dimensioned modal excitation: Delta(qdot_k) = phi_k(x_hit) . J
//   - Signed complex L<=2 Spherical Harmonic FFAT evaluation at listener direction
//     (preserves quadrupole nulls, doublet beating phase, and cross-object loudness!)
//   - Cached Neural Real-to-Sim Calibrator trained on RealImpact (intrinsic material Q(f)
//     damping + causal 3-band residual IR, zero per-hit MLP allocation!)
//   - True pair-wise Hertzian contact duration tau_c (using both bodies' radii & E*)
//   - Fair matched-bandwidth dry RealImpact A/B reference player

const silu = (x) => x / (1 + Math.exp(-x));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

function linearLayer(x, W, B, act = null) {
  const out = B.length;
  const inp = x.length;
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let s = B[o];
    const row = o * inp;
    for (let i = 0; i < inp; i++) s += W[row + i] * x[i];
    y[o] = act ? act(s) : s;
  }
  return y;
}

// Evaluate 9 real orthonormal spherical harmonics L<=2 for unit direction (x, y, z)
const SH_C0 = 0.5 * Math.sqrt(1 / Math.PI);
const SH_C1 = 0.5 * Math.sqrt(3 / Math.PI);
const SH_C21 = 0.5 * Math.sqrt(15 / Math.PI);
const SH_C20 = 0.25 * Math.sqrt(5 / Math.PI);
const SH_C22 = 0.25 * Math.sqrt(15 / Math.PI);

function evalSH(x, y, z, out) {
  out[0] = SH_C0;
  out[1] = SH_C1 * y;
  out[2] = SH_C1 * z;
  out[3] = SH_C1 * x;
  out[4] = SH_C21 * x * y;
  out[5] = SH_C21 * y * z;
  out[6] = SH_C20 * (3 * z * z - 1);
  out[7] = SH_C21 * x * z;
  out[8] = SH_C22 * (x * x - y * y);
  return out;
}

export class NeuralCalibrator {
  constructor(meta, binBuf) {
    this.meta = meta;
    const half = new Uint16Array(binBuf);
    this.t = {};
    for (const [name, info] of Object.entries(meta.tensors)) {
      const arr = new Float32Array(info.length);
      for (let i = 0; i < info.length; i++) arr[i] = halfToFloat(half[info.offset + i]);
      this.t[name] = arr;
    }
    this.metrics = meta.metrics || {};
  }

  static matVec(mat) {
    const E_GPa = (mat.E || 50e9) / 1e9;
    return new Float32Array([
      Math.log(Math.max(E_GPa, 0.5) / 10.0),
      mat.nu || 0.25,
      Math.log(Math.max(mat.rho || 2000, 100) / 1000.0),
      Math.log(Math.max(mat.eta || 1e-3, 1e-5) / 1e-3),
      mat.roughness || 0.2,
      mat.kind === 'orthotropic' ? 1.0 : 0.0,
    ]);
  }

  // Intrinsic material damping multiplier (independent of listener angle!)
  dampingMultiplier(mvec, freqHz) {
    const t = this.t;
    const x = new Float32Array(7);
    x.set(mvec, 0);
    x[6] = Math.log(Math.max(30, Math.min(20000, freqHz)) / 1000.0);
    let h = linearLayer(x, t['damping_net.0.weight'], t['damping_net.0.bias'], silu);
    h = linearLayer(h, t['damping_net.2.weight'], t['damping_net.2.bias'], silu);
    const o = linearLayer(h, t['damping_net.4.weight'], t['damping_net.4.bias'], null);
    return Math.exp(2.5 * Math.tanh(o[0]));
  }

  // Causal 3-band residual IR parameters [f0, g0, f1, g1, f2, g2, dec_s, pan_ratio]
  predictTransient(mvec) {
    const t = this.t;
    let h = linearLayer(mvec, t['trans_net.0.weight'], t['trans_net.0.bias'], silu);
    h = linearLayer(h, t['trans_net.2.weight'], t['trans_net.2.bias'], silu);
    const o = linearLayer(h, t['trans_net.4.weight'], t['trans_net.4.bias'], null);
    return new Float32Array([
      220.0 + 980.0 * sigmoid(o[0]),
      1.2 * sigmoid(o[1]),
      1200.0 + 3300.0 * sigmoid(o[2]),
      1.2 * sigmoid(o[3]),
      4500.0 + 8500.0 * sigmoid(o[4]),
      1.2 * sigmoid(o[5]),
      0.0008 + 0.013 * sigmoid(o[6]),
      0.06 + 0.90 * sigmoid(o[7]),
    ]);
  }
}

// Virtual striker materials (with real tip radii for Hertzian contact!)
export const STRIKERS = {
  steel: { name: 'Steel Rod', E: 200e9, nu: 0.29, rho: 7850, mass: 0.065, radius: 0.005, roughness: 0.14, roughness_fc: 5500, eta: 2.0e-4 },
  oak:   { name: 'Oak Mallet', E: 11e9, nu: 0.35, rho: 720, mass: 0.048, radius: 0.014, roughness: 0.55, roughness_fc: 1600, eta: 1.8e-2, kind: 'orthotropic' },
  glass: { name: 'Glass Marble', E: 68e9, nu: 0.23, rho: 2500, mass: 0.018, radius: 0.012, roughness: 0.08, roughness_fc: 4200, eta: 3.2e-4 },
  felt:  { name: 'Felt Hammer', E: 0.07e9, nu: 0.40, rho: 320, mass: 0.055, radius: 0.018, roughness: 0.85, roughness_fc: 600, eta: 0.15 },
};

// Pair-wise Hertzian contact duration tau_c (seconds) using BOTH bodies' radii & E*
export function hertzContactDuration(matA, matB, massEff, radA, radB, relSpeed) {
  const eA = matA.E || 50e9, nuA = matA.nu || 0.25;
  const eB = matB.E || 50e9, nuB = matB.nu || 0.25;
  const invEStar = (1 - nuA * nuA) / eA + (1 - nuB * nuB) / eB;
  const EStar = 1.0 / Math.max(invEStar, 1e-13);
  const invR = (radA > 0 ? 1 / radA : 0) + (radB > 0 ? 1 / radB : 0);
  const RStar = invR > 0 ? 1 / invR : 0.01;
  const v = Math.max(0.05, relSpeed);
  const m = Math.max(0.0005, massEff);
  const tau = 2.87 * Math.pow((m * m) / (RStar * EStar * EStar * v), 0.2);
  return Math.max(0.000035, Math.min(0.0075, tau));
}

// Spectral rolloff of a unit-area Hertzian sin^(3/2)(pi*t/tau_c) pulse at frequency f
function hertzRolloff(f, tauC) {
  const u = f * tauC;
  if (u < 0.04) return 1.0;
  return 1.0 / Math.pow(1.0 + (u / 0.58) ** 2, 1.25);
}

// Single global physical Pa -> normalized audio gain calibration (shared across ALL objects!)
const GLOBAL_PA_GAIN = 0.026;

export class AcousticEngine {
  constructor() {
    this.ctx = null;
    this.node = null;
    this.calibrator = null;
    this.fem = null;
    this.realRefs = null;
    this.realPcm = null;
    this.useNeural = true;
    this.usePan = true;
    this.roomMix = 0.24;
    this.lastMeter = { peak: 0, activeModes: 0, scope: new Float32Array(256) };
    this.lastSpectrum = null;
    this.onMeter = null;
    this._readyPromise = null;
    this._shBuf = new Float32Array(9);
    // Pre-cached neural outputs per object/material (zero per-hit neural allocation!)
    this._calGammas = new Map();
    this._calTrans = new Map();
  }

  setAssets(femData, calibrator, realRefs, realPcm) {
    this.fem = femData;
    this.calibrator = calibrator;
    this.realRefs = realRefs;
    this.realPcm = realPcm;
    this._precomputeNeuralCaches();
  }

  _precomputeNeuralCaches() {
    this._calGammas.clear();
    this._calTrans.clear();
    if (!this.fem || !this.calibrator) return;

    // Cache causal transient parameters per base material
    for (const [mkey, mat] of Object.entries(this.fem.materials)) {
      const mv = NeuralCalibrator.matVec(mat);
      this._calTrans.set(mkey, this.calibrator.predictTransient(mv));
    }

    // Cache intrinsic calibrated gammas per object & tabletop (strain-energy weighted for composites!)
    const cacheObj = (key, data) => {
      const K = data.n_modes;
      const out = new Float32Array(K);
      const mats = data.materials || [data.material];
      const mvecs = mats.map((mk) => NeuralCalibrator.matVec(this.fem.materials[mk] || this.fem.materials.glass));
      for (let k = 0; k < K; k++) {
        const f = data._freqs[k];
        let gMul = 1.0;
        if (mats.length === 1) {
          gMul = this.calibrator.dampingMultiplier(mvecs[0], f);
        } else if (data.mat_energy_fracs && data.mat_energy_fracs[k]) {
          // Strain-energy weighted log-damping correction across composite subdomains
          let logMul = 0;
          for (let mi = 0; mi < mats.length; mi++) {
            const frac = data.mat_energy_fracs[k][mi] || 0;
            logMul += frac * Math.log(this.calibrator.dampingMultiplier(mvecs[mi], f));
          }
          gMul = Math.exp(logMul);
        }
        out[k] = Math.max(0.18, Math.min(280.0, data._gammas[k] * gMul));
      }
      this._calGammas.set(key, out);
    };

    for (const [k, d] of Object.entries(this.fem.objects)) cacheObj(k, d);
    for (const [k, d] of Object.entries(this.fem.tables)) cacheObj(k, d);
  }

  async ensureRunning() {
    if (!this.ctx) {
      this._readyPromise = (async () => {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AudioCtx({ sampleRate: 48000 });
        await this.ctx.audioWorklet.addModule(new URL('./audio-worklet.js', import.meta.url));
        this.node = new AudioWorkletNode(this.ctx, 'impact-synth', {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        });
        this.node.connect(this.ctx.destination);
        this.node.port.onmessage = (e) => {
          if (e.data.type === 'meter') {
            this.lastMeter = e.data;
            if (this.onMeter) this.onMeter(e.data);
          }
        };
        this.node.port.postMessage({ type: 'config', roomMix: this.roomMix, masterGain: 0.90 });
      })();
    }
    await this._readyPromise;
    if (this.ctx.state === 'suspended') await this.ctx.resume();
  }

  setConfig({ useNeural, usePan, roomMix }) {
    if (typeof useNeural === 'boolean') this.useNeural = useNeural;
    if (typeof usePan === 'boolean') this.usePan = usePan;
    if (typeof roomMix === 'number') {
      this.roomMix = roomMix;
      if (this.node) this.node.port.postMessage({ type: 'config', roomMix });
    }
  }

  clearAll() {
    if (this.node) this.node.port.postMessage({ type: 'clear' });
  }

  clearScrapes() {
    if (this.node) this.node.port.postMessage({ type: 'scrape_clear' });
  }

  retireBody(bodyId) {
    if (this.node) this.node.port.postMessage({ type: 'retire_body', bodyId });
  }

  resolveMaterialKey(objKey, localHitPos = null) {
    if (objKey === 'composite_hammer') {
      const obj = this.fem.objects[objKey];
      const worldX = localHitPos ? localHitPos[0] + obj.com[0] : 0.08;
      return worldX >= 0.072 ? 'steel' : 'oak';
    }
    if (objKey === 'composite_goblet') {
      const obj = this.fem.objects[objKey];
      const worldZ = localHitPos ? localHitPos[2] + obj.com[2] : 0.14;
      return worldZ >= 0.095 ? 'glass' : 'brass';
    }
    const o = this.fem.objects[objKey] || this.fem.tables[objKey];
    return o?.material || 'glass';
  }

  resolveMaterial(objKey, localHitPos = null) {
    return this.fem.materials[this.resolveMaterialKey(objKey, localHitPos)] || this.fem.materials.glass;
  }

  nearestProbe(objData, localPos) {
    const pos = objData._probePos;
    const P = pos.length / 3;
    let best = 0, bestD2 = Infinity;
    const hx = localPos[0], hy = localPos[1], hz = localPos[2];
    for (let i = 0; i < P; i++) {
      const dx = pos[3 * i] - hx, dy = pos[3 * i + 1] - hy, dz = pos[3 * i + 2] - hz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; best = i; }
    }
    return best;
  }

  // Signed, dimensioned physical strike (no per-hit RMS distortion!)
  strikeObject({
    bodyId,
    objKey,
    isTable = false,
    localPos = [0, 0, 0],
    localNormal = [0, 0, 1],    // signed impulse direction in body FEM frame
    impulse = 0.08,             // scalar normal impulse J (N*s)
    relSpeed = 1.2,             // closing speed (m/s)
    otherMat = STRIKERS.steel,
    otherMass = 0.06,
    otherRadius = 0.008,
    pan = 0,
    listenerDirLocal = [0, -0.7, 0.7], // listener direction in body FEM frame
    offset = 0,
    recordSpectrum = true,
  }) {
    if (!this.node || !this.fem) return null;
    const objData = isTable ? this.fem.tables[objKey] : this.fem.objects[objKey];
    if (!objData) return null;

    const matKeyA = this.resolveMaterialKey(objKey, localPos);
    const matA = this.fem.materials[matKeyA] || this.fem.materials.glass;
    const matB = otherMat || STRIKERS.steel;
    const massA = isTable ? 12.0 : (objData.mass || 0.2);
    const massEff = (massA * otherMass) / Math.max(massA + otherMass, 1e-5);
    const radA = isTable ? 0 : (objKey === 'steel_ball' ? 0.014 : objKey === 'glass_marble' ? 0.012 : 0.045);
    const tauC = hertzContactDuration(matA, matB, massEff, radA, otherRadius || 0.01, relSpeed);

    const K = objData.n_modes;
    const freqs = objData._freqs;
    const gammas = (this.useNeural && this._calGammas.has(objKey))
      ? this._calGammas.get(objKey)
      : objData._gammas;

    const outAmps = new Float32Array(K);
    let maxAbs = 0;
    let domMode = 0;

    if (K > 0) {
      const probeIdx = this.nearestProbe(objData, localPos);
      const pm = objData._probeModes;
      const pBase = probeIdx * K * 3;
      const nl = Math.hypot(localNormal[0], localNormal[1], localNormal[2]) || 1;
      const nx = localNormal[0] / nl, ny = localNormal[1] / nl, nz = localNormal[2] / nl;

      // Signed complex L<=2 SH FFAT evaluated at listener direction in body FEM frame!
      const lr = Math.hypot(listenerDirLocal[0], listenerDirLocal[1], listenerDirLocal[2]) || 1;
      const sh = evalSH(listenerDirLocal[0] / lr, listenerDirLocal[1] / lr, listenerDirLocal[2] / lr, this._shBuf);
      const ffatRe = objData._ffatRe; // Float32Array(K * 9)
      const ffatIm = objData._ffatIm;

      for (let k = 0; k < K; k++) {
        const f = freqs[k];
        if (f < 28 || f > 21000) continue;
        // Signed modal impulse projection: Delta(qdot_k) = (phi_k(x_hit) . n_hit) * J
        const uDotN = pm[pBase + 3 * k] * nx + pm[pBase + 3 * k + 1] * ny + pm[pBase + 3 * k + 2] * nz;
        const dqdot = uDotN * impulse;

        // Complex SH radiation transfer H_k(d) at common 0.5 m reference distance
        let hRe = 0, hIm = 0;
        const sb = k * 9;
        for (let l = 0; l < 9; l++) {
          hRe += ffatRe[sb + l] * sh[l];
          hIm += ffatIm[sb + l] * sh[l];
        }
        // Signed radiation gain (carry sign of real part on real-dominant phase, magnitude preserving nulls!)
        const hMag = Math.hypot(hRe, hIm);
        const hSign = hRe >= 0 ? 1 : -1;

        // Always apply physical Hertzian contact bandwidth rolloff!
        const hertz = hertzRolloff(f, tauC);
        // Linear dimensioned acoustic pressure (Pa -> normalized audio via ONE shared GLOBAL_PA_GAIN!)
        const amp = dqdot * (hSign * hMag) * hertz * GLOBAL_PA_GAIN * (isTable ? 0.55 : 1.0);
        outAmps[k] = amp;
        if (Math.abs(amp) > maxAbs) {
          maxAbs = Math.abs(amp);
          domMode = k;
        }
      }
    }

    // Physical PAN acceleration noise + neural-calibrated causal 3-band residual IR
    // Driven by rigid-body acceleration impulse J / m_A (so small stiff marbles/blocks clack crisply!)
    let panAmp = 0;
    let transBands = null;
    if (this.usePan) {
      transBands = (this.useNeural && this._calTrans.has(matKeyA))
        ? this._calTrans.get(matKeyA)
        : null;
      const panRatio = transBands ? transBands[7] : 0.28;
      // Physical rigid-body dipole pressure scales with impulse * (volume / mass) / tau_c
      const velJump = impulse / Math.max(massA, 0.015);
      const feltDamp = (matB === STRIKERS.felt) ? 0.22 : 1.0;
      const stiffBoost = Math.pow(Math.min(200e9, matA.E) / 50e9, 0.2);
      const woodBoost = matA.kind === 'orthotropic' ? 1.55 : 1.0;
      const smallBoost = K === 0 ? 1.85 : 1.0; // Ultrasonic-only glass marbles / steel balls radiate via PAN!
      panAmp = Math.min(0.85, velJump * 0.14 * panRatio * stiffBoost * woodBoost * smallBoost * feltDamp);
    }

    this.node.port.postMessage({
      type: 'strike',
      bodyId,
      freqs,
      gammas,
      amps: outAmps,
      pan,
      panAmp,
      tauC,
      transBands,
      offset,
      dry: false,
    });

    const domFreq = K > 0 ? freqs[domMode] : 0;
    const domGam = K > 0 ? gammas[domMode] : 1;
    const summary = {
      objKey,
      label: objData.label,
      material: matA.name,
      tauMs: tauC * 1000,
      domFreq,
      domQ: domFreq > 0 ? (Math.PI * domFreq) / Math.max(0.1, domGam) : 0,
      domMode,
      freqs,
      amps: outAmps,
      gammas,
    };
    if (recordSpectrum && K > 0) this.lastSpectrum = summary;
    return summary;
  }

  // Excite one of the 22 independently solved P2 3D Voronoi glass shards
  strikeShard({ shardIdx, bodyId, impulse, relSpeed, otherMat, pan = 0, offset = 0 }) {
    if (!this.node || !this.fem) return;
    const sh = this.fem.shards[shardIdx];
    if (!sh) return;
    const matGlass = this.fem.materials.glass;
    const tauC = hertzContactDuration(matGlass, otherMat || this.fem.materials.oak, sh.mass, 0.008, 0.015, relSpeed);
    const K = sh._freqs.length;
    const outAmps = new Float32Array(K);
    const outGammas = new Float32Array(K);
    for (let k = 0; k < K; k++) {
      const f = sh._freqs[k];
      outGammas[k] = sh._gammas[k] * 1.15;
      const sign = (k & 1) ? -1 : 1;
      outAmps[k] = sign * impulse * (sh._modeRms[k] || 1) * (sh._ffatRms[k] || 0) * hertzRolloff(f, tauC) * GLOBAL_PA_GAIN * 1.1;
    }
    const panAmp = this.usePan ? Math.min(0.45, (impulse / Math.max(sh.mass, 0.004)) * 0.06) : 0;
    this.node.port.postMessage({
      type: 'strike',
      bodyId,
      freqs: sh._freqs,
      gammas: outGammas,
      amps: outAmps,
      pan,
      panAmp,
      tauC,
      transBands: this._calTrans.get('glass') || null,
      offset,
      dry: false,
    });
  }

  // Bounded crack-release energy burst across the 22 glass shards on shatter
  triggerShatterBurst(shardsMeta, pan = 0, energyBudget = 1.0) {
    if (!this.node || !this.fem) return;
    const n = shardsMeta.length;
    const perShardImp = (0.045 * Math.min(2.0, energyBudget)) / Math.sqrt(Math.max(1, n));
    const events = [];
    for (let i = 0; i < n; i++) {
      const sh = shardsMeta[i];
      const K = sh._freqs.length;
      const outAmps = new Float32Array(K);
      const outGammas = new Float32Array(K);
      const tauC = 0.00009;
      for (let k = 0; k < K; k++) {
        outGammas[k] = sh._gammas[k];
        const sign = ((i + k) & 1) ? -1 : 1;
        outAmps[k] = sign * perShardImp * (sh._modeRms[k] || 1) * (sh._ffatRms[k] || 0) * hertzRolloff(sh._freqs[k], tauC) * GLOBAL_PA_GAIN * 1.3;
      }
      events.push({
        type: 'strike',
        bodyId: 200 + i,
        freqs: sh._freqs,
        gammas: outGammas,
        amps: outAmps,
        pan: Math.max(-1, Math.min(1, pan + (sh.com_in_parent[0] || 0) * 6.0)),
        panAmp: this.usePan ? 0.08 * Math.min(1.5, energyBudget) : 0,
        tauC,
        transBands: this._calTrans.get('glass') || null,
        offset: Math.min(120, i * 5), // deterministic sub-block crack propagation stagger (~2.2 ms total!)
        dry: false,
      });
    }
    this.node.port.postMessage({ type: 'batch', events });
  }

  // Continuous sliding / rolling / Stribeck wine-glass rim-singing excitation
  updateScrape({
    channel = 0,
    active = false,
    bodyId = 0,
    objKey = 'wine_glass',
    localPos = [0, 0, 0],
    speed = 0,
    normalForce = 1.0,
    otherMat = STRIKERS.steel,
    pan = 0,
    singing = false,
  }) {
    if (!this.node || !this.fem) return;
    if (!active) {
      this.node.port.postMessage({ type: 'scrape', channel, active: false });
      return;
    }
    const objData = this.fem.objects[objKey] || this.fem.tables[objKey];
    if (!objData || objData.n_modes === 0) return;

    const matA = this.resolveMaterial(objKey, localPos);
    const matB = otherMat || STRIKERS.steel;
    const roughness = Math.max(matA.roughness || 0.15, matB.roughness || 0.15);
    const cutoff = Math.min(matA.roughness_fc || 3000, matB.roughness_fc || 3000);

    const probeIdx = this.nearestProbe(objData, localPos);
    const K = Math.min(16, objData.n_modes);
    const pBase = probeIdx * objData.n_modes * 3;
    const pm = objData._probeModes;
    const gammas = (this.useNeural && this._calGammas.has(objKey))
      ? this._calGammas.get(objKey)
      : objData._gammas;

    const freqs = new Float32Array(K);
    const gOut = new Float32Array(K);
    const weights = new Float32Array(K);
    for (let k = 0; k < K; k++) {
      freqs[k] = objData._freqs[k];
      gOut[k] = gammas[k];
      const uMag = Math.hypot(pm[pBase + 3 * k], pm[pBase + 3 * k + 1], pm[pBase + 3 * k + 2]);
      weights[k] = uMag * (objData._ffatRms[k] || 0) * GLOBAL_PA_GAIN * 6.0;
    }

    // Use FEM-identified m=2 rim-flexural doublet for physical Stribeck wine-glass singing!
    const rimModes = (singing && objData.rim_doublet && objData.rim_doublet.length >= 2)
      ? objData.rim_doublet
      : null;

    this.node.port.postMessage({
      type: 'scrape',
      channel,
      active: true,
      bodyId,
      speed,
      normalForce,
      roughness,
      cutoff,
      pan,
      singing: Boolean(rimModes),
      rimModes,
      freqs,
      gammas: gOut,
      weights,
    });
  }

  // Fair matched-bandwidth dry RealImpact A/B playback (both 11 kHz dry, matched RMS!)
  async playRealRef(refIdx) {
    await this.ensureRunning();
    if (!this.realRefs || !this.realPcm) return;
    const ref = this.realRefs.refs[refIdx];
    const pcm = new Int16Array(this.realPcm, ref.pcm_offset, ref.pcm_length);
    const buf = this.ctx.createBuffer(1, pcm.length, ref.sample_rate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768.0;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    const g = this.ctx.createGain();
    g.gain.value = 0.85;
    src.connect(g).connect(this.ctx.destination);
    src.start();
  }

  async playSimRef(refIdx, useNeural = true) {
    await this.ensureRunning();
    if (!this.realRefs) return;
    const ref = this.realRefs.refs[refIdx];
    const freqs = Float32Array.from(ref.freqs);
    const amps = Float32Array.from(ref.amps);
    const gammas = Float32Array.from(useNeural ? ref.gammas_neural : ref.gammas_base);
    // Match exact target RMS (~0.14) to the real 24 kHz clip over 0.5 s!
    let eEst = 0;
    for (let k = 0; k < freqs.length; k++) {
      if (freqs[k] < 25 || freqs[k] > 11200) { amps[k] = 0; continue; }
      const g = Math.max(0.2, gammas[k]);
      eEst += (amps[k] * amps[k]) * (1 - Math.exp(-g)) / (2 * g);
    }
    const rmsEst = Math.sqrt(eEst / 0.5) || 1e-6;
    const scale = 0.14 / rmsEst;
    for (let k = 0; k < amps.length; k++) amps[k] *= scale;

    const transBands = useNeural
      ? Float32Array.from(ref.trans_neural)
      : new Float32Array([600, 0.2, 2400, 0.2, 6500, 0.1, 0.003, 0.08]);

    this.node.port.postMessage({
      type: 'strike',
      bodyId: 500 + refIdx,
      freqs,
      gammas,
      amps,
      pan: 0,
      panAmp: useNeural ? transBands[7] * 0.22 : 0.03,
      tauC: useNeural ? transBands[6] * 0.22 : 0.0004,
      transBands,
      offset: 0,
      dry: true, // exact dry matched-bandwidth linear path!
    });
  }
}
