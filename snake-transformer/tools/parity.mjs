// node tools/parity.mjs   JS engine vs PyTorch on boards from one recorded game (tools/ref.json, made by measure.py game).
// The WebGPU engine runs the same boards in tools/chrome.mjs.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const { SnakeTransformerAgent } = createRequire(import.meta.url)('../transformer-agent.js');
const at = (f) => new URL(f, import.meta.url);
const raw = readFileSync(at('../weights.bin'));
const agent = new SnakeTransformerAgent();
await agent.loadFromBuffer(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), { preferWebGPU: false });
const xy = (i) => ({ x: i % 20, y: Math.floor(i / 20) });
const refs = JSON.parse(readFileSync(at('ref.json')));
let worst = 0, same = 0;
const t0 = performance.now();
for (const r of refs) {
  const [out] = await agent.run([agent.encodeBoard(r.snake.map(xy), r.dir, xy(r.food), r.since)]);
  worst = Math.max(worst, ...r.logits.map((v, i) => Math.abs(v - out.logits[i])));
  same += r.logits.indexOf(Math.max(...r.logits)) === out.action;
}
console.log(`${refs.length} boards, same move ${same}, largest logit difference ${worst.toFixed(4)}, ${((performance.now() - t0) / refs.length).toFixed(0)} ms per board`);
// The page's weights are FP16; the references are FP32.
console.log(same === refs.length && worst < 0.05 ? 'PASS' : 'FAIL');
