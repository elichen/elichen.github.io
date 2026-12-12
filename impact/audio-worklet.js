// Impact — 48 kHz Physically-Based & Neural-Calibrated Rigid-Body AudioWorklet
//
// Sample-synchronous, block-size-invariant DSP architecture:
//   1. Up to 384 simultaneous 2nd-order modal IIR resonators (signed superposition,
//      pinned scrape targets, sample-offset scheduling across render blocks)
//   2. Finite Hertzian contact pulse + Precomputed Acceleration Noise (PAN) dipole
//      + exact Transposed Direct Form II 3-band causal neural residual IR
//   3. Distance-traversed surface micro-roughness for both sliding AND pure rolling,
//      injected sample-synchronously into each body's modal resonators
//   4. Physical Stribeck stick-slip wine-glass singing driven by (v_finger - v_rim)
//      on the FEM-identified m=2 rim-flexural doublet
//   5. Dry linear path (overload-only soft-knee limiter above 0.85) + stereo ITD
//      + Schroeder allpass/comb early-reflection studio ambience

const MAX_MODES = 384;
const MAX_PULSES = 64;
const MAX_SCRAPES = 12;
const MAX_TARGETS = 16;
const BLOCK_MAX = 256;

function nextNoise(x) {
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  return x >>> 0;
}

// Smooth deterministic 1D micro-roughness heightfield h(s) sampled by contact distance s (meters)
// Multi-octave band-limited spatial spectrum (asperities at 0.2 mm .. 4 mm wavelengths)
function sampleRoughness(s) {
  const k1 = s * 1900.0;
  const k2 = s * 4730.0 + 1.3;
  const k3 = s * 11200.0 + 2.7;
  const k4 = s * 23800.0 + 0.8;
  return (
    0.45 * Math.sin(k1) +
    0.30 * Math.sin(k2) +
    0.16 * Math.sin(k3) +
    0.09 * Math.sin(k4)
  );
}

// Soft-knee overload-only limiter: 100% linear for |x| <= 0.85, smoothly saturates toward +-1.0
function softLimit(x) {
  const ax = Math.abs(x);
  if (ax <= 0.85) return x;
  const excess = ax - 0.85;
  const y = 0.85 + 0.145 * Math.tanh(excess / 0.145);
  return x < 0 ? -y : y;
}

class ImpactSynthProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.sr = sampleRate;
    this.invSr = 1.0 / sampleRate;

    // --- Modal resonator bank ---
    this.mActive = new Uint8Array(MAX_MODES);
    this.mPinned = new Uint8Array(MAX_MODES);    // pinned while actively scraped/rubbed
    this.mDry = new Uint8Array(MAX_MODES);       // bypass room reverb (for fair A/B ref playback)
    this.mBody = new Int16Array(MAX_MODES);
    this.mModeIdx = new Int16Array(MAX_MODES);
    this.mFreq = new Float32Array(MAX_MODES);
    this.mC1 = new Float32Array(MAX_MODES);      // 2 * r * cos(w)
    this.mC2 = new Float32Array(MAX_MODES);      // -r * r
    this.mRSinW = new Float32Array(MAX_MODES);   // r * sin(w) for exact impulse onset & synchronous forcing
    this.mY1 = new Float32Array(MAX_MODES);
    this.mY2 = new Float32Array(MAX_MODES);
    // Collisions from one video frame can span several audio quanta. Defer
    // allocation until onset so a future hit can't steal a ringing voice.
    this.pending = [];
    this.mDriven = new Uint8Array(MAX_MODES);
    this.mImpulse = new Float32Array(MAX_MODES * BLOCK_MAX);
    this.mGainL = new Float32Array(MAX_MODES);
    this.mGainR = new Float32Array(MAX_MODES);
    this.mAge = new Uint32Array(MAX_MODES);
    this.allocClock = 1;

    // --- Hertzian + PAN + 3-band causal TDF-II residual IR pulses ---
    this.pActive = new Uint8Array(MAX_PULSES);
    this.pSeed = new Uint32Array(MAX_PULSES);
    this.nextSeed = 2463534242;
    this.pDry = new Uint8Array(MAX_PULSES);
    this.pOffset = new Int16Array(MAX_PULSES);
    this.pAge = new Int32Array(MAX_PULSES);
    this.pLen = new Int32Array(MAX_PULSES);
    this.pHertzLen = new Int32Array(MAX_PULSES);
    this.pAmp = new Float32Array(MAX_PULSES);
    this.pDecay = new Float32Array(MAX_PULSES);
    this.pPanL = new Float32Array(MAX_PULSES);
    this.pPanR = new Float32Array(MAX_PULSES);
    // Exact Transposed Direct Form II bandpass state (z1, z2) for 3 neural residual bands
    this.pB0 = new Float32Array(MAX_PULSES * 3);
    this.pA1 = new Float32Array(MAX_PULSES * 3);
    this.pA2 = new Float32Array(MAX_PULSES * 3);
    this.pZ1 = new Float32Array(MAX_PULSES * 3);
    this.pZ2 = new Float32Array(MAX_PULSES * 3);
    this.pBandG = new Float32Array(MAX_PULSES * 3);
    this.pLpState = new Float32Array(MAX_PULSES);
    this.pLpAlpha = new Float32Array(MAX_PULSES);

    // --- Continuous contact (sliding, rolling, rim-singing) channels ---
    this.sActive = new Uint8Array(MAX_SCRAPES);
    this.sSeed = new Uint32Array(MAX_SCRAPES);
    for (let i = 0; i < MAX_SCRAPES; i++) this.sSeed[i] = 2463534242 + i;
    this.sBodyId = new Int16Array(MAX_SCRAPES);
    this.sSpeed = new Float32Array(MAX_SCRAPES);       // |v_slip| + |v_roll| (m/s)
    this.sNormalForce = new Float32Array(MAX_SCRAPES); // N
    this.sRoughness = new Float32Array(MAX_SCRAPES);
    this.sCutoff = new Float32Array(MAX_SCRAPES);
    this.sDist = new Float64Array(MAX_SCRAPES);        // distance traversed (m) for block-invariant roughness
    this.sPrevH = new Float64Array(MAX_SCRAPES);
    this.sLpY = new Float64Array(MAX_SCRAPES);
    this.sPanL = new Float32Array(MAX_SCRAPES);
    this.sPanR = new Float32Array(MAX_SCRAPES);
    // Physical Stribeck stick-slip state for singing wine glass rim doublet
    this.sSinging = new Uint8Array(MAX_SCRAPES);
    this.sRimSlot0 = new Int16Array(MAX_SCRAPES);
    this.sRimSlot1 = new Int16Array(MAX_SCRAPES);
    this.sRimSlot0.fill(-1);
    this.sRimSlot1.fill(-1);
    // Pinned modal target slots (validated by bodyId + modeIdx)
    this.sTargets = new Int16Array(MAX_SCRAPES * MAX_TARGETS);
    this.sTargetW = new Float32Array(MAX_SCRAPES * MAX_TARGETS);
    this.sTargetN = new Uint8Array(MAX_SCRAPES);
    // Pre-allocated per-channel sample-synchronous force buffers (zero GC!)
    this.sForceBuf = Array.from({ length: MAX_SCRAPES }, () => new Float32Array(BLOCK_MAX));
    // Reverse lookup: which scrape channel & weight drives a given modal slot during this block
    this.mScrapeCh = new Int8Array(MAX_MODES);
    this.mScrapeW = new Float32Array(MAX_MODES);

    // --- Studio room early reflections (4 stereo combs + 2 Schroeder allpass diffusers) ---
    this.roomMix = 0.24;
    this.masterGain = 0.90;
    this.combLens = [1487, 1789, 2111, 2503];
    this.combsL = this.combLens.map((n) => new Float32Array(n));
    this.combsR = this.combLens.map((n) => new Float32Array(n + 29));
    this.combIdxL = new Int32Array(4);
    this.combIdxR = new Int32Array(4);
    this.combLpL = new Float32Array(4);
    this.combLpR = new Float32Array(4);
    this.apLens = [241, 557];
    this.apBufL = this.apLens.map((n) => new Float32Array(n));
    this.apBufR = this.apLens.map((n) => new Float32Array(n + 17));
    this.apIdxL = new Int32Array(2);
    this.apIdxR = new Int32Array(2);

    // Scratch buffers for dry vs wet mix
    this.wetInL = new Float32Array(BLOCK_MAX);
    this.wetInR = new Float32Array(BLOCK_MAX);

    // Telemetry
    this.scopeBuf = new Float32Array(256);
    this.scopePos = 0;
    this.frameCounter = 0;
    this.peakMeter = 0;

    this.port.onmessage = (e) => this.handleMessage(e.data);
    // Start offline A/B renders on sample zero, independent of port timing.
    if (options?.processorOptions?.strike) {
      this.roomMix = 0;
      this.handleMessage(options.processorOptions.strike);
    }
  }

  handleMessage(msg) {
    if (msg.type === 'strike') {
      // Give each contact an independent noise stream, in submission order.
      // Overlapping pulses must sound the same at different render block sizes.
      if (msg.panAmp > 1e-5) {
        this.nextSeed = (Math.imul(this.nextSeed, 1664525) + 1013904223) >>> 0;
        msg.seed = this.nextSeed || 1;
      }
      this.pending.push(msg);
    } else if (msg.type === 'batch') {
      for (let i = 0; i < msg.events.length; i++) this.handleMessage(msg.events[i]);
    } else if (msg.type === 'scrape') {
      this.updateScrape(msg);
    } else if (msg.type === 'scrape_clear') {
      this.sActive.fill(0);
      this.mPinned.fill(0);
    } else if (msg.type === 'retire_body') {
      const bid = msg.bodyId;
      for (let i = this.pending.length - 1; i >= 0; i--) {
        if (this.pending[i].bodyId === bid) this.pending.splice(i, 1);
      }
      for (let i = 0; i < MAX_MODES; i++) {
        if (this.mActive[i] && this.mBody[i] === bid) {
          this.mActive[i] = 0;
          this.mPinned[i] = 0;
          this.mY1[i] = 0;
          this.mY2[i] = 0;
        }
      }
      for (let ch = 0; ch < MAX_SCRAPES; ch++) {
        if (this.sActive[ch] && this.sBodyId[ch] === bid) this.sActive[ch] = 0;
      }
    } else if (msg.type === 'clear') {
      this.mActive.fill(0);
      this.mPinned.fill(0);
      this.mY1.fill(0);
      this.mY2.fill(0);
      this.pending.length = 0;
      this.mDriven.fill(0);
      this.pActive.fill(0);
      this.sActive.fill(0);
      for (const bank of [this.combsL, this.combsR, this.apBufL, this.apBufR]) {
        for (const buf of bank) buf.fill(0);
      }
      this.combLpL.fill(0);
      this.combLpR.fill(0);
      this.peakMeter = 0;
      this.scopeBuf.fill(0);
    } else if (msg.type === 'config') {
      if (typeof msg.roomMix === 'number') this.roomMix = msg.roomMix;
      if (typeof msg.masterGain === 'number') this.masterGain = msg.masterGain;
    }
  }

  allocModeSlot(bodyId, modeIdx) {
    let freeSlot = -1;
    let quietSlot = -1;
    let quietScore = Infinity;
    for (let i = 0; i < MAX_MODES; i++) {
      if (this.mActive[i]) {
        if (this.mBody[i] === bodyId && this.mModeIdx[i] === modeIdx) return i;
        if (this.mPinned[i]) continue; // never steal a pinned active scrape/singing mode!
        const energy = Math.abs(this.mY1[i]) + Math.abs(this.mY2[i]);
        const score = energy * 1e4 - (this.allocClock - this.mAge[i]) * 1e-4;
        if (score < quietScore) {
          quietScore = score;
          quietSlot = i;
        }
      } else if (freeSlot < 0) {
        freeSlot = i;
      }
    }
    const slot = freeSlot >= 0 ? freeSlot : (quietSlot >= 0 ? quietSlot : 0);
    this.mY1[slot] = 0;
    this.mY2[slot] = 0;
    this.mDriven[slot] = 0;
    return slot;
  }

  triggerStrike(msg) {
    const {
      bodyId = 0,
      freqs,
      gammas,
      amps,         // SIGNED modal amplitudes! (opposite impulses cancel linearly!)
      pan = 0,
      panAmp = 0,
      tauC = 0.0004,
      transBands = null,
      offset = 0,
      dry = false,  // true for matched-bandwidth RealImpact A/B comparison
    } = msg;

    const panAngle = (Math.max(-1, Math.min(1, pan)) + 1) * 0.25 * Math.PI;
    const gL = Math.cos(panAngle);
    const gR = Math.sin(panAngle);
    const sr = this.sr;
    const nyq = dry ? 11200 : sr * 0.46;
    const sampOff = Math.max(0, offset | 0);

    if (freqs && freqs.length) {
      for (let k = 0; k < freqs.length; k++) {
        const f = freqs[k];
        const a = amps[k];
        if (f < 25 || f > nyq || Math.abs(a) < 1e-7) continue;
        const slot = this.allocModeSlot(bodyId, k);
        const gamma = Math.max(0.15, gammas[k]);
        const r = Math.exp(-gamma * this.invSr);
        const w = 2.0 * Math.PI * f * this.invSr;
        const rSinW = r * Math.sin(w);
        this.mActive[slot] = 1;
        this.mDry[slot] = dry ? 1 : 0;
        this.mBody[slot] = bodyId;
        this.mModeIdx[slot] = k;
        this.mFreq[slot] = f;
        this.mC1[slot] = 2.0 * r * Math.cos(w);
        this.mC2[slot] = -r * r;
        this.mRSinW[slot] = rSinW;
        this.mGainL[slot] = gL;
        this.mGainR[slot] = gR;
        this.mAge[slot] = ++this.allocClock;
        // Several shards may hit the SAME table mode within one block.
        const start = slot * BLOCK_MAX;
        if (!this.mDriven[slot]) {
          this.mImpulse.fill(0, start, start + BLOCK_MAX);
          this.mDriven[slot] = 1;
        }
        this.mImpulse[start + sampOff] += a;
      }
    }

    // Hertzian + PAN dipole + causal 3-band TDF-II neural residual IR
    if (panAmp > 1e-5) {
      let ps = -1;
      let oldest = -1;
      for (let i = 0; i < MAX_PULSES; i++) {
        if (!this.pActive[i]) { ps = i; break; }
        if (this.pAge[i] > oldest) { oldest = this.pAge[i]; ps = i; }
      }
      this.pActive[ps] = 1;
      this.pSeed[ps] = msg.seed;
      this.pDry[ps] = dry ? 1 : 0;
      this.pOffset[ps] = sampOff;
      this.pAge[ps] = 0;
      const hertzN = Math.max(6, Math.min(320, Math.round(tauC * sr)));
      this.pHertzLen[ps] = hertzN;
      const decaySec = (transBands && transBands.length >= 7) ? transBands[6] : Math.max(0.0018, tauC * 2.5);
      this.pLen[ps] = Math.max(hertzN + 24, Math.min(2400, Math.round(decaySec * 5.0 * sr)));
      this.pAmp[ps] = Math.min(1.4, panAmp);
      this.pDecay[ps] = Math.exp(-1.0 / (Math.max(0.0005, decaySec) * sr));
      this.pPanL[ps] = gL;
      this.pPanR[ps] = gR;
      this.pLpState[ps] = 0;
      const fc = Math.min(nyq, 0.72 / Math.max(tauC, 5e-5));
      this.pLpAlpha[ps] = 1.0 - Math.exp(-2.0 * Math.PI * fc * this.invSr);

      const defBands = [600, 0.45, 2400, 0.35, 6800, 0.25];
      const tb = (transBands && transBands.length >= 6) ? transBands : defBands;
      for (let b = 0; b < 3; b++) {
        const idx = ps * 3 + b;
        const bf = Math.max(80, Math.min(nyq, tb[2 * b]));
        const bg = tb[2 * b + 1];
        const Q = 1.3 + b * 0.35;
        const w0 = 2.0 * Math.PI * bf * this.invSr;
        const alpha = Math.sin(w0) / (2.0 * Q);
        const a0 = 1.0 + alpha;
        // Exact TDF-II bandpass coefficients (b0 = alpha/a0, b1 = 0, b2 = -b0)
        this.pB0[idx] = alpha / a0;
        this.pA1[idx] = (-2.0 * Math.cos(w0)) / a0;
        this.pA2[idx] = (1.0 - alpha) / a0;
        this.pBandG[idx] = bg;
        this.pZ1[idx] = 0;
        this.pZ2[idx] = 0;
      }
    }
  }

  updateScrape(msg) {
    const {
      channel = 0,
      active = false,
      bodyId = 0,
      speed = 0,
      normalForce = 0,
      roughness = 0.2,
      cutoff = 3000,
      pan = 0,
      singing = false,
      rimModes = null, // [idx0, idx1] of FEM m=2 rim-flexural doublet
      freqs = null,
      gammas = null,
      weights = null,
    } = msg;
    const ch = Math.max(0, Math.min(MAX_SCRAPES - 1, channel));
    if (!active || speed < 0.0025 || normalForce < 0.01) {
      // Unpin previous slots for this channel
      const prevN = this.sTargetN[ch];
      for (let k = 0; k < prevN; k++) {
        const sl = this.sTargets[ch * MAX_TARGETS + k];
        if (sl >= 0 && this.mBody[sl] === this.sBodyId[ch]) this.mPinned[sl] = 0;
      }
      this.sActive[ch] = 0;
      this.sSinging[ch] = 0;
      return;
    }

    const panAngle = (Math.max(-1, Math.min(1, pan)) + 1) * 0.25 * Math.PI;
    this.sActive[ch] = 1;
    this.sBodyId[ch] = bodyId;
    this.sSpeed[ch] = speed;
    this.sNormalForce[ch] = normalForce;
    this.sRoughness[ch] = roughness;
    this.sCutoff[ch] = cutoff;
    this.sPanL[ch] = Math.cos(panAngle);
    this.sPanR[ch] = Math.sin(panAngle);
    this.sSinging[ch] = singing ? 1 : 0;
    this.sRimSlot0[ch] = -1;
    this.sRimSlot1[ch] = -1;

    if (freqs && weights) {
      const n = Math.min(MAX_TARGETS, freqs.length);
      this.sTargetN[ch] = n;
      const nyq = this.sr * 0.46;
      for (let k = 0; k < n; k++) {
        const f = freqs[k];
        if (f < 25 || f > nyq) {
          this.sTargets[ch * MAX_TARGETS + k] = -1;
          continue;
        }
        const slot = this.allocModeSlot(bodyId, k);
        const gamma = Math.max(0.15, gammas[k]);
        const r = Math.exp(-gamma * this.invSr);
        const w = 2.0 * Math.PI * f * this.invSr;
        this.mActive[slot] = 1;
        this.mPinned[slot] = 1;
        this.mDry[slot] = 0;
        this.mBody[slot] = bodyId;
        this.mModeIdx[slot] = k;
        this.mFreq[slot] = f;
        this.mC1[slot] = 2.0 * r * Math.cos(w);
        this.mC2[slot] = -r * r;
        this.mRSinW[slot] = r * Math.sin(w);
        this.mGainL[slot] = this.sPanL[ch];
        this.mGainR[slot] = this.sPanR[ch];
        this.mAge[slot] = ++this.allocClock;
        this.sTargets[ch * MAX_TARGETS + k] = slot;
        this.sTargetW[ch * MAX_TARGETS + k] = weights[k];
        if (singing && rimModes) {
          if (k === rimModes[0]) this.sRimSlot0[ch] = slot;
          if (k === rimModes[1]) this.sRimSlot1[ch] = slot;
        }
      }
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const outL = out[0];
    const outR = out[1] || out[0];
    const N = outL.length;
    const sr = this.sr;
    const invSr = this.invSr;

    outL.fill(0);
    if (outR !== outL) outR.fill(0);
    this.wetInL.fill(0, 0, N);
    this.wetInR.fill(0, 0, N);

    let waiting = 0;
    for (let i = 0; i < this.pending.length; i++) {
      const msg = this.pending[i];
      if (msg.offset >= N) {
        msg.offset -= N;
        this.pending[waiting++] = msg;
      } else {
        this.triggerStrike(msg);
      }
    }
    if (waiting !== this.pending.length) this.pending.length = waiting;

    // Clear per-block modal forcing map
    this.mScrapeCh.fill(-1);

    // 1. Pre-fill block-size-invariant distance-traversed roughness force buffers for active scrapes/rolls
    for (let ch = 0; ch < MAX_SCRAPES; ch++) {
      if (!this.sActive[ch]) continue;
      const speed = this.sSpeed[ch];
      const fn = this.sNormalForce[ch];
      const rough = this.sRoughness[ch];
      const fc = Math.min(sr * 0.42, Math.max(160, this.sCutoff[ch] * Math.min(2.4, 0.35 + speed * 2.2)));
      const aLp = 1.0 - Math.exp(-2.0 * Math.PI * fc * invSr);
      const gain = rough * Math.sqrt(Math.max(0, fn)) * Math.min(1.6, speed * 1.8) * 0.0028;
      const fBuf = this.sForceBuf[ch];
      let sDist = this.sDist[ch];
      let prevH = this.sPrevH[ch];
      let lp = this.sLpY[ch];
      let seed = this.sSeed[ch];
      const ds = speed * invSr;
      const gL = this.sPanL[ch];
      const gR = this.sPanR[ch];

      for (let i = 0; i < N; i++) {
        sDist += ds;
        // Distance-traversed spatial heightfield + tiny stochastic micro-asperity texture
        seed = nextNoise(seed);
        const h = sampleRoughness(sDist) + 0.32 * (seed / 2147483648 - 1);
        const dh = (h - prevH) * 0.5;
        prevH = h;
        lp += aLp * (dh - lp);
        const f = lp * gain;
        fBuf[i] = f;
        // Subtle direct dry friction radiation
        const dryF = f * 0.45;
        outL[i] += dryF * gL;
        if (outR !== outL) outR[i] += dryF * gR;
        this.wetInL[i] += dryF * gL;
        this.wetInR[i] += dryF * gR;
      }
      this.sDist[ch] = sDist;
      this.sPrevH[ch] = prevH;
      this.sLpY[ch] = lp;
      this.sSeed[ch] = seed;

      // Map this channel's force buffer onto its pinned target modal slots
      const nT = this.sTargetN[ch];
      const base = ch * MAX_TARGETS;
      for (let k = 0; k < nT; k++) {
        const sl = this.sTargets[base + k];
        if (sl >= 0 && this.mActive[sl] && this.mBody[sl] === this.sBodyId[ch]) {
          this.mScrapeCh[sl] = ch;
          this.mScrapeW[sl] = this.sTargetW[base + k];
        }
      }
    }

    // 2. Sample-synchronous modal resonator integration (exact block-size invariance!)
    for (let s = 0; s < MAX_MODES; s++) {
      if (!this.mActive[s]) continue;
      const c1 = this.mC1[s];
      const c2 = this.mC2[s];
      const rSinW = this.mRSinW[s];
      const gL = this.mGainL[s];
      const gR = this.mGainR[s];
      const isDry = this.mDry[s];
      const driven = this.mDriven[s];
      const start = s * BLOCK_MAX;
      const scCh = this.mScrapeCh[s];
      const scW = this.mScrapeW[s];
      let y1 = this.mY1[s];
      let y2 = this.mY2[s];

      // Sleep silent unpinned voices with no pending onset
      if (!this.mPinned[s] && !driven && Math.abs(y1) + Math.abs(y2) < 1e-7) {
        this.mActive[s] = 0;
        this.mY1[s] = 0;
        this.mY2[s] = 0;
        continue;
      }

      const fBuf = scCh >= 0 ? this.sForceBuf[scCh] : null;
      const isRimSing = scCh >= 0 && this.sSinging[scCh] &&
        (s === this.sRimSlot0[scCh] || s === this.sRimSlot1[scCh]);
      const vFinger = isRimSing ? this.sSpeed[scCh] : 0;
      const fnSing = isRimSing ? Math.min(2.5, this.sNormalForce[scCh]) : 0;

      for (let i = 0; i < N; i++) {
        let drive = driven ? this.mImpulse[start + i] * rSinW : 0;
        if (fBuf !== null) {
          drive += fBuf[i] * scW * rSinW;
        }
        if (isRimSing && vFinger > 0.04) {
          // Physical regularized Stribeck stick-slip friction on the m=2 rim-flexural doublet!
          // Relative velocity v_rel = v_finger - v_rim (where v_rim ~ (y1 - y2)*sr*scale).
          // Negative slope of Stribeck friction curve (mu_s > mu_k) feeds bounded positive
          // energy into the mode above onset speed, naturally locking in and saturating!
          const vRim = (y1 - y2) * 14.0;
          const vRel = vFinger - vRim;
          const v0 = 0.08;
          const stribeck = Math.tanh(vRel / 0.025) * (0.35 + 0.65 * Math.exp(-Math.abs(vRel) / v0));
          // Extract only the AC destabilizing component (bounded power)
          const fSlip = (stribeck - 0.35) * fnSing * 0.00075;
          drive += fSlip * rSinW;
        }

        const y0 = c1 * y1 + c2 * y2 + drive;
        y2 = y1;
        y1 = y0;

        outL[i] += y0 * gL;
        if (outR !== outL) outR[i] += y0 * gR;
        if (!isDry) {
          this.wetInL[i] += y0 * gL;
          this.wetInR[i] += y0 * gR;
        }
      }

      this.mDriven[s] = 0;

      if (!Number.isFinite(y1) || Math.abs(y1) > 40) {
        this.mActive[s] = 0;
        this.mY1[s] = 0;
        this.mY2[s] = 0;
      } else {
        this.mY1[s] = y1;
        this.mY2[s] = y2;
      }
    }

    // 3. Hertzian + PAN dipole + exact TDF-II causal 3-band residual IR
    for (let p = 0; p < MAX_PULSES; p++) {
      if (!this.pActive[p]) continue;
      let age = this.pAge[p];
      const len = this.pLen[p];
      const hLen = this.pHertzLen[p];
      const off = this.pOffset[p];
      const isDry = this.pDry[p];
      let amp = this.pAmp[p];
      const decay = this.pDecay[p];
      const gL = this.pPanL[p];
      const gR = this.pPanR[p];
      const lpA = this.pLpAlpha[p];
      let lp = this.pLpState[p];
      let seed = this.pSeed[p];

      const idx0 = p * 3;
      const b0_0 = this.pB0[idx0], a1_0 = this.pA1[idx0], a2_0 = this.pA2[idx0], bg0 = this.pBandG[idx0];
      const b0_1 = this.pB0[idx0 + 1], a1_1 = this.pA1[idx0 + 1], a2_1 = this.pA2[idx0 + 1], bg1 = this.pBandG[idx0 + 1];
      const b0_2 = this.pB0[idx0 + 2], a1_2 = this.pA1[idx0 + 2], a2_2 = this.pA2[idx0 + 2], bg2 = this.pBandG[idx0 + 2];
      let z1_0 = this.pZ1[idx0], z2_0 = this.pZ2[idx0];
      let z1_1 = this.pZ1[idx0 + 1], z2_1 = this.pZ2[idx0 + 1];
      let z1_2 = this.pZ1[idx0 + 2], z2_2 = this.pZ2[idx0 + 2];

      for (let i = 0; i < N; i++) {
        if (age === 0 && i < off) continue;
        if (age >= len) {
          this.pActive[p] = 0;
          break;
        }
        // Physical PAN dipole acceleration pulse: derivative of sin^(3/2)(pi*t/tau_c)
        let panDipole = 0;
        if (age < hLen) {
          const u = (age + 0.5) / hLen;
          const s = Math.sin(Math.PI * u);
          const c = Math.cos(Math.PI * u);
          panDipole = Math.sqrt(Math.max(0, s)) * c * amp * 0.42;
        }

        const env = (age < 8 ? (age / 8.0) : 1.0) * amp;
        amp *= decay;
        seed = nextNoise(seed);
        const n = seed / 2147483648 - 1;
        lp += lpA * (n - lp);
        const x = lp * env;

        // Exact Transposed Direct Form II bandpass (b1 = 0, b2 = -b0)
        const y0 = b0_0 * x + z1_0;
        z1_0 = -a1_0 * y0 + z2_0;
        z2_0 = -b0_0 * x - a2_0 * y0;

        const y1 = b0_1 * x + z1_1;
        z1_1 = -a1_1 * y1 + z2_1;
        z2_1 = -b0_1 * x - a2_1 * y1;

        const y2 = b0_2 * x + z1_2;
        z1_2 = -a1_2 * y2 + z2_2;
        z2_2 = -b0_2 * x - a2_2 * y2;

        const sig = panDipole + y0 * bg0 + y1 * bg1 + y2 * bg2;
        outL[i] += sig * gL;
        if (outR !== outL) outR[i] += sig * gR;
        if (!isDry) {
          this.wetInL[i] += sig * gL;
          this.wetInR[i] += sig * gR;
        }
        age++;
      }

      this.pOffset[p] = 0;
      this.pAge[p] = age;
      this.pAmp[p] = amp;
      this.pLpState[p] = lp;
      this.pSeed[p] = seed;
      this.pZ1[idx0] = z1_0; this.pZ2[idx0] = z2_0;
      this.pZ1[idx0 + 1] = z1_1; this.pZ2[idx0 + 1] = z2_1;
      this.pZ1[idx0 + 2] = z1_2; this.pZ2[idx0 + 2] = z2_2;
    }

    // 4. Diffused studio room (4 cross-coupled damped combs + 2 Schroeder allpass diffusers)
    const rm = this.roomMix;
    const mg = this.masterGain;
    let peak = 0;

    for (let i = 0; i < N; i++) {
      let wetL = 0, wetR = 0;
      if (rm > 0.001) {
        const inL = this.wetInL[i];
        const inR = this.wetInR[i];
        for (let c = 0; c < 4; c++) {
          const bL = this.combsL[c], bR = this.combsR[c];
          const iL = this.combIdxL[c], iR = this.combIdxR[c];
          const rL = bL[iL], rR = bR[iR];
          this.combLpL[c] = 0.56 * rL + 0.44 * this.combLpL[c];
          this.combLpR[c] = 0.56 * rR + 0.44 * this.combLpR[c];
          bL[iL] = inL + this.combLpR[c] * 0.48;
          bR[iR] = inR + this.combLpL[c] * 0.48;
          this.combIdxL[c] = (iL + 1) % bL.length;
          this.combIdxR[c] = (iR + 1) % bR.length;
          wetL += rL;
          wetR += rR;
        }
        wetL *= 0.26;
        wetR *= 0.26;
        // 2-stage Schroeder allpass diffusion for smooth studio room tail
        for (let a = 0; a < 2; a++) {
          const apL = this.apBufL[a], apR = this.apBufR[a];
          const idxL = this.apIdxL[a], idxR = this.apIdxR[a];
          const dL = apL[idxL], dR = apR[idxR];
          const vL = wetL + 0.5 * dL;
          const vR = wetR + 0.5 * dR;
          apL[idxL] = vL;
          apR[idxR] = vR;
          wetL = dL - 0.5 * vL;
          wetR = dR - 0.5 * vR;
          this.apIdxL[a] = (idxL + 1) % apL.length;
          this.apIdxR[a] = (idxR + 1) % apR.length;
        }
      }

      const sL = softLimit((outL[i] + wetL * rm) * mg);
      const sR = softLimit(((outR !== outL ? outR[i] : outL[i]) + wetR * rm) * mg);
      outL[i] = sL;
      if (outR !== outL) outR[i] = sR;

      const m = 0.5 * (sL + sR);
      const am = Math.abs(m);
      if (am > peak) peak = am;
      if ((i & 1) === 0) {
        this.scopeBuf[this.scopePos] = m;
        this.scopePos = (this.scopePos + 1) & 255;
      }
    }

    this.peakMeter = Math.max(peak, this.peakMeter * 0.88);
    this.frameCounter++;
    if ((this.frameCounter & 7) === 0) {
      let activeCount = 0;
      for (let s = 0; s < MAX_MODES; s++) activeCount += this.mActive[s];
      this.port.postMessage({
        type: 'meter',
        peak: this.peakMeter,
        activeModes: activeCount,
        scope: this.scopeBuf.slice(),
      });
    }
    return true;
  }
}

registerProcessor('impact-synth', ImpactSynthProcessor);
