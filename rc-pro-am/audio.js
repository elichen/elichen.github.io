// Authentic NES 2A03-style Web Audio Synthesizer for R.C. PRO-AM
(function (global) {
  'use strict';

  class NESAudio {
    constructor() {
      this.ctx = null;
      this.master = null;
      this.muted = false;
      this.noiseBuffer = null;

      // Engine synth nodes
      this.engineOsc = null;
      this.engineSub = null;
      this.engineGain = null;
      this.engineActive = false;

      // Tire screech nodes
      this.screechSrc = null;
      this.screechFilter = null;
      this.screechGain = null;

      // Title music scheduler
      this.musicTimer = null;
      this.musicStep = 0;
    }

    init() {
      if (this.ctx) {
        if (this.ctx.state === 'suspended') {
          this.ctx.resume().catch(() => {});
        }
        return true;
      }
      const AC = global.AudioContext || global.webkitAudioContext;
      if (!AC) return false;
      try {
        this.ctx = new AC();
        this.master = this.ctx.createGain();
        this.master.gain.value = this.muted ? 0 : 0.28;
        this.master.connect(this.ctx.destination);
        this.noiseBuffer = this._createNoiseBuffer();
        this._initEngine();
        return true;
      } catch (_) {
        return false;
      }
    }

    _createNoiseBuffer() {
      const rate = this.ctx.sampleRate;
      const len = rate * 1.5;
      const buf = this.ctx.createBuffer(1, len, rate);
      const data = buf.getChannelData(0);
      // 15-bit NES-like LFSR noise for authentic crunch
      let lfsr = 0x7FFF;
      for (let i = 0; i < len; i++) {
        if (i % 4 === 0) {
          const bit = ((lfsr >> 0) ^ (lfsr >> 1)) & 1;
          lfsr = (lfsr >> 1) | (bit << 14);
        }
        data[i] = (lfsr & 1) ? 0.8 : -0.8;
      }
      return buf;
    }

    _initEngine() {
      const ctx = this.ctx;
      this.engineOsc = ctx.createOscillator();
      this.engineOsc.type = 'sawtooth';
      this.engineOsc.frequency.value = 55;

      this.engineSub = ctx.createOscillator();
      this.engineSub.type = 'square';
      this.engineSub.frequency.value = 110;

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 520;

      this.engineGain = ctx.createGain();
      this.engineGain.gain.value = 0;

      const subGain = ctx.createGain();
      subGain.gain.value = 0.25;

      this.engineOsc.connect(filter);
      this.engineSub.connect(subGain);
      subGain.connect(filter);
      filter.connect(this.engineGain);
      this.engineGain.connect(this.master);

      this.engineOsc.start();
      this.engineSub.start();

      // Tire screech bandpass noise
      this.screechFilter = ctx.createBiquadFilter();
      this.screechFilter.type = 'bandpass';
      this.screechFilter.frequency.value = 2100;
      this.screechFilter.Q.value = 5.5;

      this.screechGain = ctx.createGain();
      this.screechGain.gain.value = 0;

      this.screechSrc = ctx.createBufferSource();
      this.screechSrc.buffer = this.noiseBuffer;
      this.screechSrc.loop = true;
      this.screechSrc.connect(this.screechFilter);
      this.screechFilter.connect(this.screechGain);
      this.screechGain.connect(this.master);
      this.screechSrc.start();
    }

    setMuted(muted) {
      this.muted = muted;
      if (this.master && this.ctx) {
        this.master.gain.setTargetAtTime(muted ? 0 : 0.28, this.ctx.currentTime, 0.02);
      }
    }

    toggleMute() {
      this.setMuted(!this.muted);
      return this.muted;
    }

    updateEngine(speedRatio, isBoosting, isDrifting, active) {
      if (!this.ctx || !this.engineGain) return;
      const now = this.ctx.currentTime;
      if (!active || this.muted) {
        this.engineGain.gain.setTargetAtTime(0, now, 0.04);
        this.screechGain.gain.setTargetAtTime(0, now, 0.03);
        return;
      }
      const clamped = Math.max(0, Math.min(1.4, speedRatio));
      const baseFreq = 52 + clamped * 142 + (isBoosting ? 48 : 0);
      this.engineOsc.frequency.setTargetAtTime(baseFreq, now, 0.03);
      this.engineSub.frequency.setTargetAtTime(baseFreq * 2.01, now, 0.03);
      const vol = 0.055 + Math.min(1, clamped) * 0.075 + (isBoosting ? 0.03 : 0);
      this.engineGain.gain.setTargetAtTime(vol, now, 0.04);

      const screechVol = isDrifting && clamped > 0.35 ? 0.095 : 0;
      this.screechGain.gain.setTargetAtTime(screechVol, now, 0.03);
      if (isDrifting) {
        this.screechFilter.frequency.setTargetAtTime(1850 + clamped * 600, now, 0.05);
      }
    }

    _tone(freq, dur, type = 'square', vol = 0.2, delay = 0, slideTo = null) {
      if (!this.ctx || this.muted) return;
      const now = this.ctx.currentTime + delay;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);
      if (slideTo !== null) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, slideTo), now + dur);
      }
      gain.gain.setValueAtTime(vol, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
      osc.connect(gain);
      gain.connect(this.master);
      osc.start(now);
      osc.stop(now + dur + 0.01);
    }

    _noise(dur, vol = 0.25, cutoff = 1800, delay = 0, endCutoff = null) {
      if (!this.ctx || !this.noiseBuffer || this.muted) return;
      const now = this.ctx.currentTime + delay;
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const flt = this.ctx.createBiquadFilter();
      flt.type = 'lowpass';
      flt.frequency.setValueAtTime(cutoff, now);
      if (endCutoff !== null) {
        flt.frequency.exponentialRampToValueAtTime(Math.max(60, endCutoff), now + dur);
      }
      const gain = this.ctx.createGain();
      gain.gain.setValueAtTime(vol, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
      src.connect(flt);
      flt.connect(gain);
      gain.connect(this.master);
      src.start(now);
      src.stop(now + dur + 0.02);
    }

    playCountdown(go = false) {
      if (!this.init()) return;
      if (go) {
        this._tone(880, 0.32, 'square', 0.24);
        this._tone(1318.5, 0.34, 'square', 0.16, 0.02);
      } else {
        this._tone(440, 0.14, 'square', 0.22);
      }
    }

    playZipper() {
      if (!this.init()) return;
      const notes = [330, 440, 554, 659, 880, 1108];
      notes.forEach((n, i) => this._tone(n, 0.06, 'square', 0.16, i * 0.032));
    }

    playPickup() {
      if (!this.init()) return;
      this._tone(587.3, 0.065, 'square', 0.2, 0);
      this._tone(880, 0.11, 'square', 0.22, 0.06);
    }

    playLetter() {
      if (!this.init()) return;
      const notes = [523.25, 659.25, 783.99, 1046.5];
      notes.forEach((n, i) => this._tone(n, 0.09, 'square', 0.22, i * 0.055));
    }

    playVehicleUpgrade() {
      if (!this.init()) return;
      const seq = [
        [523.25, 0.08, 0.0],
        [659.25, 0.08, 0.08],
        [783.99, 0.08, 0.16],
        [1046.5, 0.14, 0.24],
        [783.99, 0.08, 0.39],
        [1046.5, 0.32, 0.48],
      ];
      seq.forEach(([f, d, t]) => {
        this._tone(f, d, 'square', 0.22, t);
        this._tone(f * 0.5, d, 'triangle', 0.22, t);
      });
    }

    playMissile() {
      if (!this.init()) return;
      this._tone(920, 0.18, 'square', 0.16, 0, 220);
      this._noise(0.16, 0.18, 2800, 0, 600);
    }

    playBombDrop() {
      if (!this.init()) return;
      this._tone(240, 0.12, 'triangle', 0.26, 0, 90);
    }

    playExplosion() {
      if (!this.init()) return;
      this._noise(0.38, 0.38, 1600, 0, 140);
      this._tone(130, 0.28, 'sawtooth', 0.2, 0, 38);
    }

    playSpinout() {
      if (!this.init()) return;
      for (let i = 0; i < 6; i++) {
        this._tone(540 - i * 45, 0.07, 'square', 0.14, i * 0.075, 320 - i * 25);
      }
    }

    playWater() {
      if (!this.init()) return;
      this._noise(0.14, 0.15, 1100, 0, 350);
    }

    playBump() {
      if (!this.init()) return;
      this._tone(160, 0.08, 'triangle', 0.26, 0, 65);
      this._noise(0.06, 0.14, 900);
    }

    playRollCage() {
      if (!this.init()) return;
      const notes = [440, 554, 659, 880, 659, 880, 1108];
      notes.forEach((n, i) => this._tone(n, 0.065, 'square', 0.18, i * 0.05));
    }

    playLap(isFinal = false) {
      if (!this.init()) return;
      if (isFinal) {
        const notes = [659.25, 659.25, 783.99, 987.77, 1318.5];
        notes.forEach((n, i) => this._tone(n, 0.1, 'square', 0.22, i * 0.08));
      } else {
        this._tone(659.25, 0.08, 'square', 0.2, 0);
        this._tone(987.77, 0.16, 'square', 0.22, 0.08);
      }
    }

    playVictory(won = true) {
      if (!this.init()) return;
      if (won) {
        const melody = [
          [523.25, 0.11, 0.00],
          [659.25, 0.11, 0.11],
          [783.99, 0.11, 0.22],
          [1046.5, 0.24, 0.33],
          [880.00, 0.11, 0.58],
          [987.77, 0.11, 0.69],
          [1046.5, 0.42, 0.80],
        ];
        melody.forEach(([f, d, t]) => {
          this._tone(f, d, 'square', 0.2, t);
          this._tone(f * 0.5, d, 'triangle', 0.22, t);
        });
      } else {
        const sad = [
          [392.0, 0.16, 0.00],
          [349.2, 0.16, 0.17],
          [329.6, 0.16, 0.34],
          [261.6, 0.44, 0.51],
        ];
        sad.forEach(([f, d, t]) => {
          this._tone(f, d, 'square', 0.18, t);
          this._tone(f * 0.5, d, 'triangle', 0.2, t);
        });
      }
    }

    playMenuSelect() {
      if (!this.init()) return;
      this._tone(740, 0.055, 'square', 0.15);
    }

    startTitleMusic() {
      if (this.musicTimer) return;
      if (!this.init()) return;
      // Short catchy upbeat 16-step NES chiptune loop (original composition)
      const lead = [
        523.25, 0, 659.25, 783.99, 1046.5, 0, 783.99, 659.25,
        587.33, 0, 698.46, 880.00, 987.77, 880.00, 783.99, 0,
      ];
      const bass = [
        130.81, 130.81, 196.00, 130.81, 174.61, 174.61, 196.00, 174.61,
        146.83, 146.83, 220.00, 146.83, 196.00, 196.00, 246.94, 196.00,
      ];
      this.musicStep = 0;
      this.musicTimer = setInterval(() => {
        if (!this.ctx || this.muted || this.ctx.state !== 'running') return;
        const i = this.musicStep % lead.length;
        if (lead[i] > 0) this._tone(lead[i], 0.11, 'square', 0.09);
        this._tone(bass[i], 0.12, 'triangle', 0.13);
        if (i % 4 === 2) this._noise(0.04, 0.05, 3200);
        this.musicStep++;
      }, 155);
    }

    stopTitleMusic() {
      if (this.musicTimer) {
        clearInterval(this.musicTimer);
        this.musicTimer = null;
      }
    }
  }

  global.NESAudio = NESAudio;
})(window);
