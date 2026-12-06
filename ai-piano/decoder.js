// Pure-JS real-time Piano Genie causal LSTM decoder + optional velocity head.
// Zero dependencies, zero per-step allocations, bit-for-bit timing parity with training/common.py.

export class CausalTimingTracker {
  constructor(timingSpec) {
    this.chordWindowSec = timingSpec.chord_window_sec;
    this.dtMinSec = timingSpec.dt_min_sec;
    this.dtMaxSec = timingSpec.dt_max_sec;
    this.numDtBuckets = timingSpec.num_dt_buckets;
    this.edges = Float64Array.from(timingSpec.dt_edges);
    this.reset();
  }

  reset() {
    this.hasStarted = false;
    this.lastTime = 0;
    this.groupStart = 0;
  }

  dtToBucket(dtPrev) {
    if (dtPrev <= this.dtMinSec) return 1;
    if (dtPrev > this.dtMaxSec) return this.numDtBuckets - 1;
    let lo = 0;
    let hi = this.edges.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (dtPrev <= this.edges[mid]) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    return lo + 2;
  }

  step(timeSec) {
    if (!this.hasStarted) {
      this.hasStarted = true;
      this.lastTime = timeSec;
      this.groupStart = timeSec;
      return { timingId: 0, dtPrev: 0, isChordCont: 0 };
    }
    const dt = Math.max(0, timeSec - this.lastTime);
    let cc = 0;
    if (timeSec - this.groupStart <= this.chordWindowSec) {
      cc = 1;
    } else {
      cc = 0;
      this.groupStart = timeSec;
    }
    this.lastTime = timeSec;
    const b = this.dtToBucket(dt);
    return { timingId: b * 2 + cc, dtPrev: dt, isChordCont: cc };
  }
}

export function sampleFromLogits(logits, temperature, u, excludeSet = null) {
  const n = logits.length;
  if (temperature <= 1e-6) {
    let bestIdx = -1;
    let bestVal = -Infinity;
    for (let i = 0; i < n; i++) {
      if (excludeSet && excludeSet.has(i)) continue;
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) return bestIdx;
    // Fallback if everything excluded
    bestIdx = 0;
    for (let i = 1; i < n; i++) {
      if (logits[i] > logits[bestIdx]) bestIdx = i;
    }
    return bestIdx;
  }

  let maxScaled = -Infinity;
  for (let i = 0; i < n; i++) {
    if (excludeSet && excludeSet.has(i)) continue;
    const s = logits[i] / temperature;
    if (s > maxScaled) maxScaled = s;
  }
  const probs = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    if (excludeSet && excludeSet.has(i)) {
      probs[i] = 0;
    } else {
      const e = Math.exp(logits[i] / temperature - maxScaled);
      probs[i] = e;
      sum += e;
    }
  }
  if (sum <= 0) {
    return sampleFromLogits(logits, 0, u, null);
  }
  const target = u * sum;
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += probs[i];
    if (target < acc) return i;
  }
  return n - 1;
}

export class PianoGenieDecoder {
  constructor(meta, arrayBuffer) {
    this.meta = meta;
    this.H = meta.hidden_dim;
    this.I = meta.input_dim;
    this.pitchEmbDim = meta.pitch_emb_dim;
    this.timingEmbDim = meta.timing_emb_dim;
    this.midiMin = meta.timing.midi_min;
    this.numPitches = meta.timing.num_pitches;
    this.bosPitch = meta.timing.bos_pitch;
    this.buttonScalars = Float32Array.from(meta.timing.button_scalars);
    this.hasVelocityHead = Boolean(meta.has_velocity_head);
    this.numVelBins = meta.timing.num_vel_bins || 32;

    const getView = (name) => {
      const info = meta.tensors[name];
      if (!info) throw new Error(`Missing tensor '${name}' in decoder.json`);
      return new Float32Array(arrayBuffer, info.offset, info.length);
    };

    this.prevPitchEmb = getView("prev_pitch_emb");
    this.timingEmb = getView("timing_emb");
    this.lstm1Wih = getView("lstm1_w_ih");
    this.lstm1Whh = getView("lstm1_w_hh");
    this.lstm1B = getView("lstm1_b");
    this.lstm2Wih = getView("lstm2_w_ih");
    this.lstm2Whh = getView("lstm2_w_hh");
    this.lstm2B = getView("lstm2_b");
    this.headW = getView("head_w");
    this.headB = getView("head_b");

    if (this.hasVelocityHead) {
      this.velPitchEmb = getView("vel_pitch_emb");
      this.velPitchEmbDim = meta.tensors["vel_pitch_emb"].shape[1];
      this.velFc1W = getView("vel_fc1_w");
      this.velFc1B = getView("vel_fc1_b");
      this.velMlpDim = meta.tensors["vel_fc1_w"].shape[0];
      this.velFc2W = getView("vel_fc2_w");
      this.velFc2B = getView("vel_fc2_b");
      this.velCenters = new Float64Array(this.numVelBins);
      for (let b = 0; b < this.numVelBins; b++) {
        this.velCenters[b] = Math.round(1 + ((b + 0.5) * 127.0) / this.numVelBins);
      }
      this.vx = new Float32Array(this.H + this.velPitchEmbDim);
      this.vh = new Float32Array(this.velMlpDim);
      this.vlogits = new Float32Array(this.numVelBins);
    }

    // Persistent state & zero-allocation scratch buffers
    this.h1 = new Float32Array(this.H);
    this.c1 = new Float32Array(this.H);
    this.h2 = new Float32Array(this.H);
    this.c2 = new Float32Array(this.H);
    this.x = new Float32Array(this.I);
    this.gates = new Float32Array(4 * this.H);
    this.logits = new Float32Array(this.numPitches);
    this.probs = new Float32Array(this.numPitches);

    // Scratch for non-mutating peek
    this._pH1 = new Float32Array(this.H);
    this._pC1 = new Float32Array(this.H);
    this._pH2 = new Float32Array(this.H);
    this._pC2 = new Float32Array(this.H);

    this.timing = new CausalTimingTracker(meta.timing);
    this.prevPitch = this.bosPitch;
    this.chordGroupPitches = new Set();
  }

  static async load(jsonUrl, binUrl) {
    const [metaRes, binRes] = await Promise.all([fetch(jsonUrl), fetch(binUrl)]);
    if (!metaRes.ok) throw new Error(`Failed to fetch ${jsonUrl}: ${metaRes.status}`);
    if (!binRes.ok) throw new Error(`Failed to fetch ${binUrl}: ${binRes.status}`);
    const [meta, buf] = await Promise.all([metaRes.json(), binRes.arrayBuffer()]);
    return new PianoGenieDecoder(meta, buf);
  }

  reset() {
    this.h1.fill(0);
    this.c1.fill(0);
    this.h2.fill(0);
    this.c2.fill(0);
    this.timing.reset();
    this.prevPitch = this.bosPitch;
    this.chordGroupPitches.clear();
  }

  _buildInput(buttonIdx, prevPitch, timingId) {
    const x = this.x;
    x[0] = this.buttonScalars[buttonIdx];
    const pOff = prevPitch * this.pitchEmbDim;
    let dst = 1;
    for (let k = 0; k < this.pitchEmbDim; k++) {
      x[dst++] = this.prevPitchEmb[pOff + k];
    }
    const tOff = timingId * this.timingEmbDim;
    for (let k = 0; k < this.timingEmbDim; k++) {
      x[dst++] = this.timingEmb[tOff + k];
    }
  }

  _lstmCell(inp, inpLen, hIn, cIn, hOut, cOut, wIh, wHh, b) {
    const H = this.H;
    const H4 = 4 * H;
    const gates = this.gates;

    for (let r = 0; r < H4; r++) {
      let s = b[r];
      const o1 = r * inpLen;
      for (let k = 0; k < inpLen; k++) s += wIh[o1 + k] * inp[k];
      const o2 = r * H;
      for (let k = 0; k < H; k++) s += wHh[o2 + k] * hIn[k];
      gates[r] = s;
    }
    for (let j = 0; j < H; j++) {
      const ig = 1.0 / (1.0 + Math.exp(-gates[j]));
      const fg = 1.0 / (1.0 + Math.exp(-gates[H + j]));
      const gg = Math.tanh(gates[2 * H + j]);
      const og = 1.0 / (1.0 + Math.exp(-gates[3 * H + j]));
      const cn = fg * cIn[j] + ig * gg;
      cOut[j] = cn;
      hOut[j] = og * Math.tanh(cn);
    }
  }

  _computeLogits(h2, outLogits) {
    const H = this.H;
    const P = this.numPitches;
    const headW = this.headW;
    const headB = this.headB;
    for (let o = 0; o < P; o++) {
      let s = headB[o];
      const off = o * H;
      for (let k = 0; k < H; k++) s += headW[off + k] * h2[k];
      outLogits[o] = s;
    }
  }

  _predictVelocity(h2, pitchIdx) {
    if (!this.hasVelocityHead) {
      return { velBin: -1, velMidi: 84 };
    }
    const H = this.H;
    const pDim = this.velPitchEmbDim;
    const vx = this.vx;
    for (let k = 0; k < H; k++) vx[k] = h2[k];
    const pOff = pitchIdx * pDim;
    for (let k = 0; k < pDim; k++) vx[H + k] = this.velPitchEmb[pOff + k];

    const M = this.velMlpDim;
    const inLen = H + pDim;
    const vh = this.vh;
    for (let r = 0; r < M; r++) {
      let s = this.velFc1B[r];
      const off = r * inLen;
      for (let k = 0; k < inLen; k++) s += this.velFc1W[off + k] * vx[k];
      vh[r] = s > 0 ? s : 0;
    }

    const V = this.numVelBins;
    const vlogits = this.vlogits;
    let maxV = -Infinity;
    let bestBin = 0;
    for (let o = 0; o < V; o++) {
      let s = this.velFc2B[o];
      const off = o * M;
      for (let k = 0; k < M; k++) s += this.velFc2W[off + k] * vh[k];
      vlogits[o] = s;
      if (s > maxV) {
        maxV = s;
        bestBin = o;
      }
    }
    // Smooth expected velocity at T=0.5 (matches export.py golden reference)
    let sumP = 0;
    let expVel = 0;
    for (let o = 0; o < V; o++) {
      const p = Math.exp((vlogits[o] - maxV) / 0.5);
      sumP += p;
      expVel += p * this.velCenters[o];
    }
    return { velBin: bestBin, velMidi: expVel / sumP };
  }

  step(buttonIdx, timeSec, opts = {}) {
    const temperature = opts.temperature !== undefined ? opts.temperature : 0.25;
    const uniform = opts.uniform !== undefined ? opts.uniform : Math.random();
    const avoidChordDuplicates = Boolean(opts.avoidChordDuplicates);

    const { timingId, dtPrev, isChordCont } = this.timing.step(timeSec);
    if (!isChordCont) {
      this.chordGroupPitches.clear();
    }

    this._buildInput(buttonIdx, this.prevPitch, timingId);
    this._lstmCell(this.x, this.I, this.h1, this.c1, this.h1, this.c1, this.lstm1Wih, this.lstm1Whh, this.lstm1B);
    this._lstmCell(this.h1, this.H, this.h2, this.c2, this.h2, this.c2, this.lstm2Wih, this.lstm2Whh, this.lstm2B);
    this._computeLogits(this.h2, this.logits);

    const exclude = avoidChordDuplicates && isChordCont ? this.chordGroupPitches : null;
    const emittedPitch = sampleFromLogits(this.logits, temperature, uniform, exclude);
    const { velBin, velMidi } = this._predictVelocity(this.h2, emittedPitch);

    // Populate softmax probs for visualization
    let maxL = -Infinity;
    for (let i = 0; i < this.numPitches; i++) if (this.logits[i] > maxL) maxL = this.logits[i];
    let sumP = 0;
    const tVis = Math.max(0.25, temperature);
    for (let i = 0; i < this.numPitches; i++) {
      const e = Math.exp((this.logits[i] - maxL) / tVis);
      this.probs[i] = e;
      sumP += e;
    }
    for (let i = 0; i < this.numPitches; i++) this.probs[i] /= sumP;

    this.prevPitch = emittedPitch;
    this.chordGroupPitches.add(emittedPitch);

    return {
      pitchIdx: emittedPitch,
      midi: emittedPitch + this.midiMin,
      velocity: velMidi,
      velBin,
      timingId,
      dtPrev,
      isChordCont,
    };
  }

  /** Non-mutating preview of the top/expected MIDI pitch for each of the 8 buttons from current state. */
  peekButtonMap(dtAssume = 0.2) {
    const timingId = this.timing.hasStarted ? this.timing.dtToBucket(dtAssume) * 2 : 0;
    const out = new Array(8);
    const tmpLogits = new Float32Array(this.numPitches);
    for (let b = 0; b < 8; b++) {
      this._buildInput(b, this.prevPitch, timingId);
      this._lstmCell(this.x, this.I, this.h1, this.c1, this._pH1, this._pC1, this.lstm1Wih, this.lstm1Whh, this.lstm1B);
      this._lstmCell(this._pH1, this.H, this.h2, this.c2, this._pH2, this._pC2, this.lstm2Wih, this.lstm2Whh, this.lstm2B);
      this._computeLogits(this._pH2, tmpLogits);
      let best = 0;
      for (let i = 1; i < this.numPitches; i++) {
        if (tmpLogits[i] > tmpLogits[best]) best = i;
      }
      out[b] = best + this.midiMin;
    }
    return out;
  }
}
