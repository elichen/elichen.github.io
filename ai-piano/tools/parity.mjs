// Strict Python <-> JS export parity verifier + warmed single-step latency benchmark.
// Usage: node ai-piano/tools/parity.mjs [model_dir]

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { PianoGenieDecoder } from "../decoder.js";

const modelDir = process.argv[2] || path.resolve("ai-piano/model");
const meta = JSON.parse(fs.readFileSync(path.join(modelDir, "decoder.json"), "utf-8"));
const binBuf = fs.readFileSync(path.join(modelDir, "decoder.bin"));
const arrayBuffer = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const golden = JSON.parse(fs.readFileSync(path.join(modelDir, "golden_traces.json"), "utf-8"));

const dec = new PianoGenieDecoder(meta, arrayBuffer);

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

let maxLogitsErr = 0;
let maxStateErr = 0;
let maxVelErr = 0;
let totalSteps = 0;
let mismatches = 0;

for (const trace of golden.traces) {
  dec.reset();
  for (let idx = 0; idx < trace.steps.length; idx++) {
    const ref = trace.steps[idx];
    const out = dec.step(ref.button, ref.time, {
      temperature: trace.temperature,
      uniform: ref.uniform,
    });
    totalSteps++;

    if (out.timingId !== ref.timing_id) {
      console.error(`FAIL [${trace.name} step ${idx}] timingId=${out.timingId} != ref=${ref.timing_id}`);
      mismatches++;
    }
    if (out.pitchIdx !== ref.emitted_pitch) {
      console.error(`FAIL [${trace.name} step ${idx}] emitted=${out.pitchIdx} != ref=${ref.emitted_pitch}`);
      mismatches++;
    }
    if (ref.logits) {
      maxLogitsErr = Math.max(maxLogitsErr, maxAbsDiff(dec.logits, ref.logits));
      maxStateErr = Math.max(maxStateErr, maxAbsDiff(dec.h1, ref.h1));
      maxStateErr = Math.max(maxStateErr, maxAbsDiff(dec.c1, ref.c1));
      maxStateErr = Math.max(maxStateErr, maxAbsDiff(dec.h2, ref.h2));
      maxStateErr = Math.max(maxStateErr, maxAbsDiff(dec.c2, ref.c2));
    } else {
      let lMax = -Infinity;
      for (let i = 0; i < dec.logits.length; i++) if (dec.logits[i] > lMax) lMax = dec.logits[i];
      maxLogitsErr = Math.max(maxLogitsErr, Math.abs(lMax - ref.logits_max));
    }
    if (meta.has_velocity_head && ref.vel_midi !== undefined) {
      maxVelErr = Math.max(maxVelErr, Math.abs(out.velocity - ref.vel_midi));
    }
  }
}

// Warmed latency benchmark (single steps + 4-note chord burst)
dec.reset();
let t = 0;
for (let i = 0; i < 500; i++) {
  t += 0.15;
  dec.step(i % 8, t, { temperature: 0.25, uniform: 0.5 });
}
const stepTimes = [];
for (let i = 0; i < 3000; i++) {
  t += i % 4 === 0 ? 0.25 : 0.006;
  const t0 = performance.now();
  dec.step(i % 8, t, { temperature: 0.25, uniform: 0.5 });
  stepTimes.push(performance.now() - t0);
}
stepTimes.sort((a, b) => a - b);
const p50 = stepTimes[Math.floor(stepTimes.length * 0.5)];
const p99 = stepTimes[Math.floor(stepTimes.length * 0.99)];

const burstTimes = [];
for (let i = 0; i < 500; i++) {
  t += 0.3;
  const t0 = performance.now();
  dec.step(1, t, { temperature: 0.25, uniform: 0.5 });
  dec.step(3, t + 0.005, { temperature: 0.25, uniform: 0.5 });
  dec.step(5, t + 0.010, { temperature: 0.25, uniform: 0.5 });
  dec.step(7, t + 0.014, { temperature: 0.25, uniform: 0.5 });
  burstTimes.push(performance.now() - t0);
}
burstTimes.sort((a, b) => a - b);
const burstP99 = burstTimes[Math.floor(burstTimes.length * 0.99)];

console.log(`Model: ${meta.run_name} (${meta.quantizer}, H=${meta.hidden_dim}, ${(meta.bin_bytes / 1e6).toFixed(2)} MB fp32, vel=${meta.has_velocity_head})`);
console.log(`Checked ${totalSteps} golden steps across ${golden.traces.length} traces:`);
console.log(`  max_logits_err = ${maxLogitsErr.toExponential(3)}`);
console.log(`  max_state_err  = ${maxStateErr.toExponential(3)}`);
if (meta.has_velocity_head) {
  console.log(`  max_vel_err    = ${maxVelErr.toExponential(3)}`);
}
console.log(`  step latency   = p50 ${p50.toFixed(3)} ms | p99 ${p99.toFixed(3)} ms`);
console.log(`  4-note burst   = p99 ${burstP99.toFixed(3)} ms`);

if (mismatches > 0 || maxLogitsErr > 1e-4 || maxStateErr > 1e-4) {
  console.error(`PARITY FAILED (mismatches=${mismatches})`);
  process.exit(1);
}
console.log("PARITY PASS");
