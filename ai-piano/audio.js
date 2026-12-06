// Zero-dependency polyphonic Salamander Grand Piano Web Audio engine.
// Supports exact keydown->voiceId binding, sustain pedal (Space), velocity-mapped
// timbre, subtle concert-hall reverb, and transparent sample-load status.

const SALAMANDER_BASE = "https://tonejs.github.io/audio/salamander/";

// Every minor third across A0..C8 (30 samples -> max pitch shift <= 1 semitone!)
const SAMPLE_SPECS = [
  [21, "A0.mp3"], [24, "C1.mp3"], [27, "Ds1.mp3"], [30, "Fs1.mp3"],
  [33, "A1.mp3"], [36, "C2.mp3"], [39, "Ds2.mp3"], [42, "Fs2.mp3"],
  [45, "A2.mp3"], [48, "C3.mp3"], [51, "Ds3.mp3"], [54, "Fs3.mp3"],
  [57, "A3.mp3"], [60, "C4.mp3"], [63, "Ds4.mp3"], [66, "Fs4.mp3"],
  [69, "A4.mp3"], [72, "C5.mp3"], [75, "Ds5.mp3"], [78, "Fs5.mp3"],
  [81, "A5.mp3"], [84, "C6.mp3"], [87, "Ds6.mp3"], [90, "Fs6.mp3"],
  [93, "A6.mp3"], [96, "C7.mp3"], [99, "Ds7.mp3"], [102, "Fs7.mp3"],
  [105, "A7.mp3"], [108, "C8.mp3"],
];

export class ConcertPianoAudio {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.dryGain = null;
    this.wetGain = null;
    this.convolver = null;
    this.samples = new Map(); // midi -> AudioBuffer
    this.loadState = "idle";  // idle | loading | ready | error
    this.loadedCount = 0;
    this.totalCount = SAMPLE_SPECS.length;
    this.loadPromise = null;

    this.sustainDown = false;
    this.nextVoiceId = 1;
    this.activeVoices = new Map();    // voiceId -> voice object
    this.sustainedVoices = new Set(); // voiceIds waiting for pedal up
    this.onProgress = null;
  }

  _ensureContext() {
    if (this.ctx) {
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();

    const compressor = this.ctx.createDynamicsCompressor();
    compressor.threshold.value = -10;
    compressor.knee.value = 12;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.003;
    compressor.release.value = 0.15;

    this.master = this.ctx.createGain();
    this.master.gain.value = 0.85;

    this.dryGain = this.ctx.createGain();
    this.dryGain.gain.value = 0.84;

    this.wetGain = this.ctx.createGain();
    this.wetGain.gain.value = 0.22;

    this.convolver = this.ctx.createConvolver();
    this.convolver.buffer = this._createHallImpulse(this.ctx, 2.2, 2.8);

    this.dryGain.connect(compressor);
    this.convolver.connect(this.wetGain);
    this.wetGain.connect(compressor);
    compressor.connect(this.master);
    this.master.connect(this.ctx.destination);
    return this.ctx;
  }

  _createHallImpulse(ctx, durationSec, decay) {
    const rate = ctx.sampleRate;
    const len = Math.floor(rate * durationSec);
    const impulse = ctx.createBuffer(2, len, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const t = i / len;
        // Soft early reflections + warm exponentially damped tail
        const env = Math.pow(1 - t, decay) * (i < rate * 0.025 ? i / (rate * 0.025) : 1);
        const white = Math.random() * 2 - 1;
        lp = 0.72 * lp + 0.28 * white;
        data[i] = lp * env;
      }
    }
    return impulse;
  }

  async preload(onProgress = null) {
    if (onProgress) this.onProgress = onProgress;
    if (this.loadPromise) return this.loadPromise;
    this.loadState = "loading";

    this.loadPromise = (async () => {
      // Decode using OfflineAudioContext or live AudioContext
      const ctx = this._ensureContext();
      const tasks = SAMPLE_SPECS.map(async ([midi, file]) => {
        const res = await fetch(SALAMANDER_BASE + file);
        if (!res.ok) throw new Error(`HTTP ${res.status} for ${file}`);
        const arr = await res.arrayBuffer();
        const buf = await ctx.decodeAudioData(arr);
        this.samples.set(midi, buf);
        this.loadedCount++;
        if (this.onProgress) this.onProgress(this.loadedCount, this.totalCount);
      });
      try {
        await Promise.all(tasks);
        this.loadState = "ready";
        return true;
      } catch (err) {
        console.error("Salamander sample preload failed:", err);
        this.loadState = "error";
        return false;
      }
    })();

    return this.loadPromise;
  }

  _nearestSample(midi) {
    let bestMidi = -1;
    let bestDist = Infinity;
    for (const sampleMidi of this.samples.keys()) {
      const d = Math.abs(sampleMidi - midi);
      if (d < bestDist) {
        bestDist = d;
        bestMidi = sampleMidi;
      }
    }
    return bestMidi >= 0 ? { sampleMidi: bestMidi, buffer: this.samples.get(bestMidi) } : null;
  }

  /** Trigger a piano voice and return a unique voiceId bound to this keydown. */
  noteOn(midi, velocity = 84) {
    const ctx = this._ensureContext();
    const now = ctx.currentTime;
    const velNorm = Math.max(0.08, Math.min(1.0, velocity / 127));
    const gainVal = Math.pow(velNorm, 1.55) * 0.85;
    const voiceId = this.nextVoiceId++;

    const nearest = this._nearestSample(midi);
    if (!nearest) {
      // Samples still loading or unavailable — synthesize a clean brief piano-like tone
      // while transparently showing loadState in the UI (never silent failure).
      const osc = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      const freq = 440 * Math.pow(2, (midi - 69) / 12);
      osc.type = "triangle";
      osc2.type = "sine";
      osc.frequency.setValueAtTime(freq, now);
      osc2.frequency.setValueAtTime(freq * 2, now);

      const g = ctx.createGain();
      const g2 = ctx.createGain();
      g2.gain.value = 0.25;
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(gainVal * 0.45, now + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0005, now + 2.4);

      osc.connect(g);
      osc2.connect(g2);
      g2.connect(g);
      g.connect(this.dryGain);
      g.connect(this.convolver);
      osc.start(now);
      osc2.start(now);
      osc.stop(now + 2.5);
      osc2.stop(now + 2.5);

      const voice = { voiceId, midi, nodes: [osc, osc2], gain: g, released: false };
      this.activeVoices.set(voiceId, voice);
      osc.onended = () => {
        this.activeVoices.delete(voiceId);
        this.sustainedVoices.delete(voiceId);
      };
      return voiceId;
    }

    const src = ctx.createBufferSource();
    src.buffer = nearest.buffer;
    src.playbackRate.setValueAtTime(Math.pow(2, (midi - nearest.sampleMidi) / 12), now);

    // Subtle velocity-responsive brightness filter (warmer pp, brighter ff)
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    const cutoff = 1400 + Math.pow(velNorm, 1.2) * 10500;
    filter.frequency.setValueAtTime(cutoff, now);

    const g = ctx.createGain();
    g.gain.setValueAtTime(gainVal, now);

    src.connect(filter);
    filter.connect(g);
    g.connect(this.dryGain);
    g.connect(this.convolver);
    src.start(now);

    const voice = { voiceId, midi, nodes: [src], gain: g, released: false };
    this.activeVoices.set(voiceId, voice);
    src.onended = () => {
      this.activeVoices.delete(voiceId);
      this.sustainedVoices.delete(voiceId);
    };
    return voiceId;
  }

  /** Release a specific voiceId (respects sustain pedal). */
  noteOff(voiceId) {
    const voice = this.activeVoices.get(voiceId);
    if (!voice || voice.released) return;
    if (this.sustainDown) {
      this.sustainedVoices.add(voiceId);
      return;
    }
    this._dampVoice(voice);
  }

  _dampVoice(voice) {
    if (!this.ctx || voice.released) return;
    voice.released = true;
    this.sustainedVoices.delete(voice.voiceId);
    const now = this.ctx.currentTime;
    // Realistic piano felt damper release (~0.22s; slightly longer in the bass)
    const relSec = voice.midi < 48 ? 0.34 : voice.midi < 72 ? 0.24 : 0.16;
    try {
      voice.gain.gain.cancelScheduledValues(now);
      voice.gain.gain.setValueAtTime(Math.max(0.0001, voice.gain.gain.value), now);
      voice.gain.gain.exponentialRampToValueAtTime(0.0001, now + relSec);
      for (const node of voice.nodes) {
        try {
          node.stop(now + relSec + 0.03);
        } catch {}
      }
    } catch {}
  }

  setSustain(down) {
    this.sustainDown = Boolean(down);
    if (!this.sustainDown) {
      const toDamp = Array.from(this.sustainedVoices);
      this.sustainedVoices.clear();
      for (const vid of toDamp) {
        const v = this.activeVoices.get(vid);
        if (v) this._dampVoice(v);
      }
    }
  }

  stopAll() {
    this.sustainDown = false;
    this.sustainedVoices.clear();
    for (const v of Array.from(this.activeVoices.values())) {
      this._dampVoice(v);
    }
  }
}
