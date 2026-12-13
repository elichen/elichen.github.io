// node web/eval_page.js evalset.json out.json [part nparts]
// Replay the historical six-sentence protocol. Score with eval_page.py.
const fs = require("node:fs");
const { runWorker } = require("./run_worker.js");
const [evalset, out, part = 0, nparts = 1] = process.argv.slice(2);
const E = JSON.parse(fs.readFileSync(evalset));
(async () => {
  const write = runWorker();
  const ws = Object.keys(E.writers), res = {};
  let id = 1;
  for (let i = 0; i < ws.length; i++) {
    if (i % Number(nparts) !== Number(part)) continue;
    for (const [kind, pw, seed0] of [["self", ws[i], 1], ["other", ws[(i + 5) % ws.length], 2]]) {
      const line = E.writers[pw].prime, gens = [];
      for (let j = 0; j < 3; j++) {
        const msgs = await write({ type: "write", id: id++, revision: pw, prime: line, primeText: "The quick brown fox", lines: E.sentences, bias: 1.0, seed: seed0 * 1000 + j });
        const g = E.sentences.map(() => []);
        for (const m of msgs) if (m.type === "points") for (let k = 0; k < m.pts.length; k += 4) g[m.line].push([m.pts[k], m.pts[k + 1], m.pts[k + 2]]);
        gens.push(g);
      }
      res[`${ws[i]}:${kind}`] = { prime_w: pw, gens };
    }
    console.error("writer", ws[i]);
  }
  fs.writeFileSync(out, JSON.stringify(res)); process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
