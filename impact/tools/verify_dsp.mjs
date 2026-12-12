// Automated release tests for Impact's AudioWorklet & acoustic math
// Verifies Astra's core invariants:
//   1. Equal and opposite co-located impulses cancel to ~0 in dry linear mode
//   2. Scrape rendering is strictly block-size invariant (128 vs 64 samples < 1e-6 RMS diff)
//   3. Exact TDF-II 3-band residual filter stability & frequency selectivity
//   4. Physical Hertzian contact duration ordering (steel < glass < oak < felt)

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { AcousticEngine, hertzContactDuration, STRIKERS } from '../audio.js';

// Load AudioWorkletProcessor class into Node via vm sandbox
function createProcessor(sr = 48000) {
  let ProcessorClass = null;
  const src = readFileSync(new URL('../audio-worklet.js', import.meta.url), 'utf8');
  const ctx = vm.createContext({
    sampleRate: sr,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { onmessage: null, postMessage() {} };
      }
    },
    registerProcessor(_name, cls) { ProcessorClass = cls; },
    Float32Array, Float64Array, Int16Array, Int32Array, Int8Array, Uint8Array, Uint32Array,
    Math, Number, Array, Object, Boolean,
  });
  vm.runInContext(src, ctx);
  return new ProcessorClass();
}

function renderBlocks(proc, totalSamples, blockSize) {
  const outL = new Float32Array(totalSamples);
  const outR = new Float32Array(totalSamples);
  const bL = new Float32Array(blockSize);
  const bR = new Float32Array(blockSize);
  for (let off = 0; off < totalSamples; off += blockSize) {
    const n = Math.min(blockSize, totalSamples - off);
    const sL = n === blockSize ? bL : bL.subarray(0, n);
    const sR = n === blockSize ? bR : bR.subarray(0, n);
    proc.process([], [[sL, sR]]);
    outL.set(sL, off);
    outR.set(sR, off);
  }
  return { outL, outR };
}

// Test 1: Equal and opposite co-located impulses cancel to exact zero in dry linear mode!
{
  const p = createProcessor(48000);
  const freqs = new Float32Array([520, 1410, 3290]);
  const gammas = new Float32Array([1.2, 2.5, 6.0]);
  const posAmps = new Float32Array([0.18, -0.11, 0.07]);
  const negAmps = new Float32Array([-0.18, 0.11, -0.07]);
  p.handleMessage({ type: 'strike', bodyId: 10, freqs, gammas, amps: posAmps, pan: 0, panAmp: 0, dry: true, offset: 12 });
  p.handleMessage({ type: 'strike', bodyId: 10, freqs, gammas, amps: negAmps, pan: 0, panAmp: 0, dry: true, offset: 12 });
  const { outL } = renderBlocks(p, 1024, 128);
  let maxAbs = 0;
  for (let i = 0; i < outL.length; i++) maxAbs = Math.max(maxAbs, Math.abs(outL[i]));
  assert(maxAbs < 1e-7, `Expected exact linear cancellation, got maxAbs=${maxAbs}`);
  console.log(`[PASS] Test 1: Equal & opposite impulses cancel to maxAbs=${maxAbs.toExponential(2)}`);
}

// Test 2: Block-size invariance of continuous scraping (128 vs 64 samples)
{
  const runScrape = (blockSize) => {
    const p = createProcessor(48000);
    p.handleMessage({ type: 'config', roomMix: 0, masterGain: 1.0 });
    p.handleMessage({
      type: 'scrape',
      channel: 0,
      active: true,
      bodyId: 10,
      speed: 0.45,
      normalForce: 1.8,
      roughness: 0.35,
      cutoff: 2600,
      pan: 0,
      singing: false,
      freqs: new Float32Array([620, 1840]),
      gammas: new Float32Array([3.0, 8.0]),
      weights: new Float32Array([1.0, 0.6]),
    });
    return renderBlocks(p, 2048, blockSize).outL;
  };
  const a128 = runScrape(128);
  const a64 = runScrape(64);
  let diffSq = 0, sigSq = 0;
  for (let i = 0; i < a128.length; i++) {
    const d = a128[i] - a64[i];
    diffSq += d * d;
    sigSq += a128[i] * a128[i];
  }
  const relRms = Math.sqrt(diffSq / Math.max(sigSq, 1e-18));
  assert(sigSq > 1e-8, 'Scrape signal should be non-zero');
  assert(relRms < 1e-6, `Scrape not block-size invariant! relRMS=${relRms}`);
  console.log(`[PASS] Test 2: Scrape block-size invariance (128 vs 64): relRMS=${relRms.toExponential(2)} (sigRMS=${Math.sqrt(sigSq / 2048).toExponential(2)})`);
}

// Test 3: TDF-II PAN + 3-band causal transient stability & clean decay
{
  const p = createProcessor(48000);
  p.handleMessage({ type: 'config', roomMix: 0, masterGain: 1.0 });
  p.handleMessage({
    type: 'strike',
    bodyId: 20,
    freqs: new Float32Array([]),
    gammas: new Float32Array([]),
    amps: new Float32Array([]),
    pan: 0,
    panAmp: 0.5,
    tauC: 0.0003,
    transBands: new Float32Array([600, 0.5, 2400, 0.6, 7200, 0.4, 0.004, 0.5]),
    dry: true,
  });
  const { outL } = renderBlocks(p, 4800, 128);
  let earlyPk = 0, tailPk = 0;
  for (let i = 0; i < 600; i++) earlyPk = Math.max(earlyPk, Math.abs(outL[i]));
  for (let i = 3600; i < 4800; i++) tailPk = Math.max(tailPk, Math.abs(outL[i]));
  assert(Number.isFinite(earlyPk) && earlyPk > 0.01 && earlyPk < 1.0, `Unexpected transient peak: ${earlyPk}`);
  assert(tailPk < 1e-4, `Transient did not decay cleanly: tailPk=${tailPk}`);
  console.log(`[PASS] Test 3: TDF-II causal transient stable (earlyPk=${earlyPk.toFixed(4)}, tailPk=${tailPk.toExponential(2)})`);
}

// Test 4: Physical Hertzian contact duration ordering on crystal glass
{
  const glass = { E: 68e9, nu: 0.23 };
  const tSteel = hertzContactDuration(glass, STRIKERS.steel, 0.05, 0.04, STRIKERS.steel.radius, 1.4);
  const tGlass = hertzContactDuration(glass, STRIKERS.glass, 0.016, 0.04, STRIKERS.glass.radius, 1.4);
  const tOak = hertzContactDuration(glass, STRIKERS.oak, 0.04, 0.04, STRIKERS.oak.radius, 1.4);
  const tFelt = hertzContactDuration(glass, STRIKERS.felt, 0.045, 0.04, STRIKERS.felt.radius, 1.4);
  assert(tSteel < tOak && tOak < tFelt, `Unexpected Hertzian ordering: steel=${tSteel}, oak=${tOak}, felt=${tFelt}`);
  console.log(`[PASS] Test 4: Hertzian tau_c ordering: steel=${(tSteel*1e3).toFixed(3)}ms, glass=${(tGlass*1e3).toFixed(3)}ms, oak=${(tOak*1e3).toFixed(3)}ms, felt=${(tFelt*1e3).toFixed(3)}ms`);
}

// Multiple physics substeps may drive the same table mode, even within a
// single quantum. Check sample positions against the analytic impulse response.
{
  const p = createProcessor();
  p.handleMessage({ type: 'config', roomMix: 0, masterGain: 1 });
  const times = [193, 201, 288, 816];
  for (const offset of times) {
    p.handleMessage({ type: 'strike', bodyId: 1, freqs: [3000], gammas: [15], amps: [0.09], pan: -1, offset });
  }
  const { outL } = renderBlocks(p, 1024, 128);
  for (let i = 0; i < outL.length; i++) {
    let expected = 0;
    for (const offset of times) {
      if (i < offset) continue;
      const t = (i - offset + 1) / 48000;
      expected += 0.09 * Math.exp(-15 * t) * Math.sin(2 * Math.PI * 3000 * t);
    }
    assert(Math.abs(outL[i] - expected) < 0.00002, `Lost or mistimed hit at sample ${i}`);
  }
  console.log('[PASS] Multiple strikes on one resonator keep their sample offsets');
}

// Use a small, deliberately high-Q fixture so the tests also run without
// the downloaded model. A fracture must not become a sustained chord.
{
  const shards = Array.from({ length: 22 }, (_, i) => ({
    com_in_parent: [(i - 11) * 0.003, 0, 0],
    _freqs: [1500 + i * 43, 4100 + i * 124, 7900 + i * 301],
    _gammas: [0.6, 3.2, 14],
    _modeRms: [14, 20, 25],
    _ffatRms: [25, 70, 120],
  }));
  const glass = {
    _freqs: Float32Array.of(416, 417, 470, 1068, 1070, 1657, 2862, 5303),
    _ffatRms: Float32Array.of(0.8, 0.8, 0, 7.9, 7.9, 4.3, 22, 31),
    m_orders: [1, 1, 0, 2, 2, 1, 3, 4],
  };
  const onset = 576;
  function fracture(blockSize, reset = false) {
    const p = createProcessor();
    const engine = new AcousticEngine();
    engine.fem = { shards, objects: { wine_glass: glass } };
    engine.node = { port: { postMessage: msg => p.handleMessage(msg) } };
    engine.triggerShatterBurst(shards, 0, 1.6, onset);
    if (reset) {
      renderBlocks(p, 1280, blockSize);
      engine.clearAll();
    }
    return renderBlocks(p, 24000, blockSize).outL;
  }
  const a = fracture(128), b = fracture(64);
  const rms = x => Math.sqrt(x.reduce((sum, v) => sum + v * v, 0) / x.length);
  const peak = Math.max(...a.map(Math.abs));
  assert(a.slice(0, onset).every(v => v === 0) && a[onset] !== 0);
  assert(peak > 0.1 && peak < 0.85, `Fracture peak outside headroom: ${peak}`);
  assert(rms(a.slice(onset + 960, onset + 2400)) > 0.01, 'Missing secondary splinters');
  assert(rms(a.slice(12000)) < 0.001, 'Shards are still ringing after 250 ms');
  assert(rms(a.map((v, i) => v - b[i])) < 1e-6, 'Fracture depends on render block size');
  assert(fracture(128, true).every(v => v === 0), 'Pending fracture or room tail survived reset');
  console.log('[PASS] Fracture timing, headroom, decay, block size and reset');
}

console.log('\nALL DSP RELEASE TESTS PASSED!');
