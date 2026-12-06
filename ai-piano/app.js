// Magic Piano — Real-time pure-JS Piano Genie decoder (LSTM-384 + VelocityHead)
// wired 1:1 into the minimalist instrument interface.

import { PianoGenieDecoder } from "./decoder.js";
import { ConcertPianoAudio } from "./audio.js";

const keyboardEl = document.getElementById("piano-keyboard");
const canvas = document.getElementById("note-canvas");
const ctx2d = canvas.getContext("2d");
const sustainBtn = document.getElementById("sustain-toggle");
const sustainBox = document.getElementById("sustain-box");
const tempSlider = document.getElementById("temp-slider");
const tempVal = document.getElementById("temp-val");
const dynBtn = document.getElementById("dynamics-toggle");
const dynBox = document.getElementById("dynamics-box");
const resetBtn = document.getElementById("reset-btn");
const examplesListEl = document.getElementById("examples-list");

const BLACK_SEMITONES = new Set([1, 3, 6, 8, 10]); // C#, D#, F#, G#, A#
const keyElements = new Map();
const whiteMidiList = [];

/* ================= 1. BUILD 88-KEY GRAND PIANO (MIDI 21..108, A0..C8) ================= */
for (let midi = 21; midi <= 108; midi++) {
  if (!BLACK_SEMITONES.has(midi % 12)) {
    whiteMidiList.push(midi);
    const key = document.createElement("div");
    key.className = "key-white";
    key.dataset.midi = String(midi);
    key.setAttribute("role", "button");
    key.setAttribute("aria-label", "Piano key " + midi);
    keyboardEl.appendChild(key);
    keyElements.set(midi, key);
  }
}

const totalWhites = whiteMidiList.length; // 52
for (let midi = 21; midi <= 108; midi++) {
  if (BLACK_SEMITONES.has(midi % 12)) {
    const prevWhiteIndex = whiteMidiList.indexOf(midi - 1);
    const leftPct = ((prevWhiteIndex + 0.68) / totalWhites) * 100;
    const widthPct = (0.62 / totalWhites) * 100;

    const key = document.createElement("div");
    key.className = "key-black";
    key.dataset.midi = String(midi);
    key.style.left = leftPct + "%";
    key.style.width = widthPct + "%";
    key.setAttribute("role", "button");
    key.setAttribute("aria-label", "Piano key " + midi);
    keyboardEl.appendChild(key);
    keyElements.set(midi, key);
  }
}

/* ================= 2. RISING NOTE VISUALIZER (2D CANVAS) ================= */
const particles = [];
const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
}

resizeCanvas();
if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(resizeCanvas).observe(canvas);
} else {
  window.addEventListener("resize", resizeCanvas);
}

function spawnVisualNote(midi, velNorm) {
  const rect = canvas.getBoundingClientRect();
  const norm = Math.max(0, Math.min(1, (midi - 21) / 87));
  const x = norm * rect.width;
  // Blend rose (#d58599) on left to sky (#89badb) on right
  const r = Math.round(213 + (137 - 213) * norm);
  const g = Math.round(133 + (186 - 133) * norm);
  const b = Math.round(153 + (219 - 153) * norm);
  const v = Math.max(0.2, Math.min(1, velNorm));

  particles.push({
    x,
    y: rect.height - 6,
    w: 7 + v * 7,
    h: 10 + v * 14,
    vy: 0.7 + v * 0.85,
    alpha: 0.85,
    color: `rgb(${r}, ${g}, ${b})`,
  });
}

function drawVisualizer() {
  const rect = canvas.getBoundingClientRect();
  ctx2d.clearRect(0, 0, rect.width, rect.height);

  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    if (!prefersReduced) {
      p.y -= p.vy;
      p.alpha -= 0.014;
    } else {
      p.alpha -= 0.04;
    }

    if (p.alpha <= 0) {
      particles.splice(i, 1);
      continue;
    }

    ctx2d.save();
    ctx2d.globalAlpha = p.alpha;
    ctx2d.fillStyle = p.color;
    ctx2d.beginPath();
    ctx2d.roundRect(p.x - p.w / 2, p.y - p.h / 2, p.w, p.h, 4);
    ctx2d.fill();
    ctx2d.restore();
  }

  requestAnimationFrame(drawVisualizer);
}
requestAnimationFrame(drawVisualizer);

/* ================= 3. REAL DECODER + SALAMANDER CONCERT GRAND ================= */
const audio = new ConcertPianoAudio();
let decoder = null;
let realExamples = [];

const state = {
  sustain: false,
  temperature: 0.25,
  learnedDynamics: true,
};

// Track active key highlights per MIDI pitch (supports overlapping polyphonic retriggers)
const midiActiveCounts = new Map();
const heldKeyboardVoices = new Map(); // KeyboardEvent.code -> { voiceId, btnIndex, midi }
const heldPointerVoices = new Map();  // pointerId -> { voiceId, btnIndex, midi }
const btnActiveCounts = new Int32Array(8);

function setKeyLit(midi, delta) {
  const el = keyElements.get(midi);
  if (!el) return;
  const next = Math.max(0, (midiActiveCounts.get(midi) || 0) + delta);
  midiActiveCounts.set(midi, next);
  el.classList.toggle("active", next > 0);
}

function setBtnPressed(btnIndex, delta) {
  if (btnIndex < 0 || btnIndex > 7) return;
  btnActiveCounts[btnIndex] = Math.max(0, btnActiveCounts[btnIndex] + delta);
  const el = document.querySelector(`.magic-btn[data-btn="${btnIndex}"]`);
  if (el) el.classList.toggle("pressed", btnActiveCounts[btnIndex] > 0);
}

function triggerButtonDown(btnIndex, timeMs = performance.now(), externalVel = null) {
  if (!decoder) return null;
  stopExcerpt();

  const res = decoder.step(btnIndex, timeMs / 1000.0, { temperature: state.temperature });
  const velMidi =
    externalVel !== null
      ? externalVel
      : state.learnedDynamics && decoder.hasVelocityHead
        ? Math.round(res.velocity)
        : 86;

  const voiceId = audio.noteOn(res.midi, velMidi);
  setKeyLit(res.midi, +1);
  setBtnPressed(btnIndex, +1);
  spawnVisualNote(res.midi, velMidi / 127);

  return { voiceId, btnIndex, midi: res.midi, velocity: velMidi };
}

function triggerButtonUp(held) {
  if (!held) return;
  setBtnPressed(held.btnIndex, -1);
  setKeyLit(held.midi, -1);
  audio.noteOff(held.voiceId);
}

/* ================= 4. CONTROLS & INPUT BINDINGS ================= */
function setSustain(val) {
  state.sustain = Boolean(val);
  sustainBtn.setAttribute("aria-pressed", String(state.sustain));
  sustainBox.classList.toggle("checked", state.sustain);
  audio.setSustain(state.sustain);
}

sustainBtn.addEventListener("click", () => setSustain(!state.sustain));

tempSlider.addEventListener("input", () => {
  state.temperature = parseFloat(tempSlider.value);
  tempVal.textContent = state.temperature.toFixed(2);
});

dynBtn.addEventListener("click", () => {
  state.learnedDynamics = !state.learnedDynamics;
  dynBtn.setAttribute("aria-pressed", String(state.learnedDynamics));
  dynBox.classList.toggle("checked", state.learnedDynamics);
});

function resetInstrument() {
  stopExcerpt();
  audio.stopAll();
  setSustain(false);
  tempSlider.value = "0.25";
  state.temperature = 0.25;
  tempVal.textContent = "0.25";
  heldKeyboardVoices.clear();
  heldPointerVoices.clear();
  btnActiveCounts.fill(0);
  document.querySelectorAll(".magic-btn.pressed").forEach((b) => b.classList.remove("pressed"));
  midiActiveCounts.clear();
  keyElements.forEach((el) => el.classList.remove("active"));
  if (decoder) decoder.reset();
}

resetBtn.addEventListener("click", resetInstrument);

// 8 tactile buttons pointer bindings (with exact keydown -> keyup release)
document.querySelectorAll(".magic-btn").forEach((btn) => {
  const btnIndex = Number(btn.dataset.btn);
  btn.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    btn.setPointerCapture(e.pointerId);
    const held = triggerButtonDown(btnIndex, e.timeStamp);
    if (held) heldPointerVoices.set(e.pointerId, held);
  });
  const onUp = (e) => {
    const held = heldPointerVoices.get(e.pointerId);
    if (held) {
      heldPointerVoices.delete(e.pointerId);
      triggerButtonUp(held);
    }
  };
  btn.addEventListener("pointerup", onUp);
  btn.addEventListener("pointercancel", onUp);
});

// Direct 88-key clicks (real Salamander Grand Piano!)
const heldDirectKeys = new Map();
keyboardEl.addEventListener("pointerdown", (e) => {
  const key = e.target.closest("[data-midi]");
  if (!key) return;
  e.preventDefault();
  const midi = Number(key.dataset.midi);
  const voiceId = audio.noteOn(midi, 88);
  setKeyLit(midi, +1);
  spawnVisualNote(midi, 88 / 127);
  heldDirectKeys.set(e.pointerId, { voiceId, midi });
});
const endDirectKey = (e) => {
  const held = heldDirectKeys.get(e.pointerId);
  if (held) {
    heldDirectKeys.delete(e.pointerId);
    setKeyLit(held.midi, -1);
    audio.noteOff(held.voiceId);
  }
};
window.addEventListener("pointerup", endDirectKey);
window.addEventListener("pointercancel", endDirectKey);

// Keyboard shortcuts: 1-8, Numpad 1-8, A S D F J K L ;, Space (hold sustain), R (reset)
const CODE_TO_BTN = {
  Digit1: 0, Digit2: 1, Digit3: 2, Digit4: 3,
  Digit5: 4, Digit6: 5, Digit7: 6, Digit8: 7,
  Numpad1: 0, Numpad2: 1, Numpad3: 2, Numpad4: 3,
  Numpad5: 4, Numpad6: 5, Numpad7: 6, Numpad8: 7,
  KeyA: 0, KeyS: 1, KeyD: 2, KeyF: 3,
  KeyJ: 4, KeyK: 5, KeyL: 6, Semicolon: 7,
};

window.addEventListener("keydown", (e) => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;

  if (e.code in CODE_TO_BTN) {
    e.preventDefault();
    const held = triggerButtonDown(CODE_TO_BTN[e.code], e.timeStamp);
    if (held) heldKeyboardVoices.set(e.code, held);
  } else if (e.code === "Space") {
    e.preventDefault();
    setSustain(true);
  } else if (e.code === "KeyR") {
    e.preventDefault();
    resetInstrument();
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    setSustain(false);
    return;
  }
  const held = heldKeyboardVoices.get(e.code);
  if (held) {
    heldKeyboardVoices.delete(e.code);
    triggerButtonUp(held);
  }
});

window.addEventListener("blur", () => {
  for (const [, held] of heldKeyboardVoices) triggerButtonUp(held);
  heldKeyboardVoices.clear();
  setSustain(false);
});

// Optional Web MIDI controller support
if (navigator.requestMIDIAccess) {
  const midiVoices = new Map();
  navigator
    .requestMIDIAccess()
    .then((access) => {
      const bind = (inp) => {
        inp.onmidimessage = (msg) => {
          const [status, note, vel] = msg.data;
          const cmd = status & 0xf0;
          if (cmd === 0x90 && vel > 0) {
            const held = triggerButtonDown(note % 8, msg.timeStamp, vel);
            if (held) midiVoices.set(note, held);
          } else if (cmd === 0x80 || (cmd === 0x90 && vel === 0)) {
            const held = midiVoices.get(note);
            if (held) {
              midiVoices.delete(note);
              triggerButtonUp(held);
            }
          } else if (cmd === 0xb0 && note === 64) {
            setSustain(vel >= 64);
          }
        };
      };
      for (const inp of access.inputs.values()) bind(inp);
      access.onstatechange = () => {
        for (const inp of access.inputs.values()) bind(inp);
      };
    })
    .catch(() => {});
}

/* ================= 5. REAL HELD-OUT MAESTRO EXCERPTS PLAYBACK ================= */
let excerptTimers = [];
let activePlayBtn = null;

function stopExcerpt() {
  for (const id of excerptTimers) clearTimeout(id);
  excerptTimers = [];
  if (activePlayBtn) {
    activePlayBtn.classList.remove("playing");
    activePlayBtn = null;
  }
  btnActiveCounts.fill(0);
  document.querySelectorAll(".magic-btn.pressed").forEach((b) => b.classList.remove("pressed"));
  midiActiveCounts.clear();
  keyElements.forEach((el) => el.classList.remove("active"));
}

examplesListEl.addEventListener("click", (e) => {
  const btn = e.target.closest(".play-pill");
  if (!btn) return;
  const row = btn.closest(".example-row");
  const idx = Number(row.dataset.excerpt);
  const mode = btn.dataset.mode; // "orig" | "decode"

  if (activePlayBtn === btn) {
    stopExcerpt();
    audio.stopAll();
    return;
  }
  if (!realExamples[idx] || !decoder) return;

  stopExcerpt();
  audio.stopAll();
  decoder.reset();

  activePlayBtn = btn;
  btn.classList.add("playing");

  const ex = realExamples[idx];
  const N = ex.times.length;

  for (let i = 0; i < N; i++) {
    const delayMs = Math.max(0, Math.round(ex.times[i] * 1000) + 50);
    const id = setTimeout(() => {
      const btnIdx = ex.buttons[i];
      let midi, vel;
      if (mode === "orig") {
        midi = ex.original_midi[i];
        vel = ex.original_vel[i];
      } else {
        const res = decoder.step(btnIdx, ex.times[i], { temperature: state.temperature });
        midi = res.midi;
        vel = state.learnedDynamics && decoder.hasVelocityHead ? Math.round(res.velocity) : ex.original_vel[i];
      }

      const voiceId = audio.noteOn(midi, vel);
      setKeyLit(midi, +1);
      setBtnPressed(btnIdx, +1);
      spawnVisualNote(midi, vel / 127);

      const nextDtMs = i + 1 < N ? (ex.times[i + 1] - ex.times[i]) * 1000 : 550;
      const holdMs = Math.min(850, Math.max(140, nextDtMs * 1.1));
      const relId = setTimeout(() => {
        audio.noteOff(voiceId);
        setKeyLit(midi, -1);
        setBtnPressed(btnIdx, -1);
      }, holdMs);
      excerptTimers.push(relId);

      if (i === N - 1) {
        const endId = setTimeout(() => stopExcerpt(), holdMs + 250);
        excerptTimers.push(endId);
      }
    }, delayMs);
    excerptTimers.push(id);
  }
});

/* ================= 6. SCROLL REVEAL & DIAGRAM SIGNATURE ================= */
const revealEls = document.querySelectorAll(".reveal");
const diagramEl = document.getElementById("bottleneck-diagram");

if ("IntersectionObserver" in window && !prefersReduced) {
  const obs = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          obs.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12 }
  );
  revealEls.forEach((el) => obs.observe(el));

  const diagObs = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          diagramEl.classList.add("drawn");
          diagObs.unobserve(diagramEl);
        }
      });
    },
    { threshold: 0.3 }
  );
  diagObs.observe(diagramEl);
} else {
  revealEls.forEach((el) => el.classList.add("visible"));
  diagramEl.classList.add("drawn");
}

/* ================= 7. LOAD WEIGHTS, EXAMPLES & SALAMANDER SAMPLES ================= */
async function init() {
  audio.preload().catch((err) => console.error("Sample preload error:", err));

  try {
    decoder = await PianoGenieDecoder.load("model/decoder.json", "model/decoder.bin");
    window.magicPiano = {
      decoder,
      audio,
      particles,
      triggerButtonDown,
      triggerButtonUp,
      resetInstrument,
      setSustain,
    };
  } catch (err) {
    console.error("Failed to load Piano Genie decoder:", err);
  }

  try {
    const res = await fetch("model/examples.json");
    if (res.ok) {
      realExamples = await res.json();
    }
  } catch (err) {
    console.warn("Could not load MAESTRO examples:", err);
  }
}

init();
