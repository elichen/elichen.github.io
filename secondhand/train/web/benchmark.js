// node web/benchmark.js prompts.json output.json [one|two|old] [part] [parts]
// Replay the pad and actual worker. Do not use a writer's target as the input.
const fs = require("node:fs");
const path = require("node:path");
const {runWorker} = require("./run_worker.js");
const [input, output, mode = "one", part = 0, parts = 1] = process.argv.slice(2);
if (!["one", "two", "old"].includes(mode)) throw new Error("Unknown reference mode");
const root = path.resolve(mode === "old" ? process.env.OLD_ROOT : path.join(__dirname, "../.."));
const Ink = require(path.join(root, "ink.js"));
const data = JSON.parse(fs.readFileSync(input));
const calib = require(path.join(root, "model", mode === "old" ? "calib.json" : "prompts.json"));
const write = runWorker(root);

(async () => {
  const results = [];
  let id = 0;
  for (const [i, ref] of data.references.entries()) {
    if (i % Number(parts) !== Number(part)) continue;
    const line = Ink.normalize(ref.first, mode === "old" ? calib : calib[data.first], .2);
    const extra = mode === "two" ? Ink.normalize(ref.second, calib[data.second], .2) : null;
    const prime = mode === "old" ? Ink.toMoves(line, .2) : line;
    for (const seed of data.seeds) {
      const messages = await write({
        type: "write", id: ++id, revision: i, prime, primeText: data.first,
        extra, extraText: data.second, lines: data.texts, seed, bias: 1
      });
      const lines = data.texts.map(text => ({text, pts: [], pen: []}));
      // The original worker reports positions relative to the last prompt point.
      const y0 = mode === "old" ? line.pts.at(-1)[1] : 0;
      for (const m of messages) if (m.type === "points") {
        const target = lines[m.line];
        for (let j = 0; j < m.pts.length; j += 4) {
          target.pts.push([m.pts[j], m.pts[j + 1] + y0]);
          target.pen.push(m.pts[j + 2]);
        }
      }
      if (lines.some(l => !l.pts.length)) throw new Error("Missing line");
      results.push({writer: ref.writer, seed, lines});
    }
    console.error(mode, "writer", ref.writer);
  }
  fs.writeFileSync(output, JSON.stringify(results));
  process.exit(0);
})().catch(error => { console.error(error); process.exit(1); });
