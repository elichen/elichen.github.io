// Read the prompt once, then condition every stroke on the writer and letter.
importScripts("style.js?h=2");

const MIX_K = 5;
const BATCH = 64;
const MODEL_FILES = "https://huggingface.co/elichen77/personal-site-models/resolve/6a9402d9f85eef9d384e7c91d48c0ad8b41712ad/secondhand/model/";

let job = 0, lastRevision = -1, writer = null;

async function getFile(name) {
  const r = await fetch(MODEL_FILES + name);
  if (!r.ok) throw new Error("Couldn't load " + name + " (" + r.status + ")");
  return r;
}

const ready = (async () => {
  const [meta, blob] = await Promise.all([
    getFile("style.json").then(r => r.json()),
    getFile("style.bin").then(r => r.arrayBuffer())
  ]);
  const model = new HandEngine.HandModel(meta, blob);
  postMessage({type: "ready", spacing: meta.spacing, vocab: meta.vocab});
  return model;
})().catch(err => {
  postMessage({type: "error", message: String(err)});
  return null;
});

// Give an edit or a newer request a chance to cancel a long generation.
const channel = new MessageChannel();
const waiting = [];
channel.port1.onmessage = () => waiting.shift()();
function pause() {
  return new Promise(resolve => {
    waiting.push(resolve);
    channel.port2.postMessage(0);
  });
}

async function writeLine(id, model, text, bias, seed, line) {
  const rand = HandEngine.mulberry32(seed);
  const points = [], guesses = [];
  let steps = 0;
  for (const {pts, guesses: mix} of model.generate(text, writer, bias, rand, MIX_K)) {
    points.push(...pts);
    guesses.push(...mix);
    steps += pts.length / 4;
    if (steps >= BATCH) {
      await pause();
      if (job !== id) return false;
      steps = 0;
    }
  }
  model.adjustLine(points, text, writer, guesses, MIX_K);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < points.length; i += 4) {
    minX = Math.min(minX, points[i]);
    maxX = Math.max(maxX, points[i]);
    minY = Math.min(minY, points[i + 1]);
    maxY = Math.max(maxY, points[i + 1]);
  }
  const bounds = {minX, minY, maxY, width: maxX - minX};
  const pts = new Float32Array(points), mix = new Float32Array(guesses);
  postMessage({type: "points", id, line, pts, mix, mixK: MIX_K, bounds}, [pts.buffer, mix.buffer]);
  return true;
}

onmessage = async ({data}) => {
  if (data.type === "cancel") { job = -1; return; }
  if (data.type !== "write") return;
  const {id, revision, prime, primeText, extra, extraText, lines, bias, seed} = data;
  job = id;
  const model = await ready;
  if (!model || job !== id) return;
  try {
    if (revision == null || revision !== lastRevision || !writer) {
      const first = model.encode(prime, primeText);
      writer = extra ? model.combine(first, model.encode(extra, extraText)) : first;
      lastRevision = revision;
    }
    postMessage({type: "read", id, confidence: writer.confidence});
    for (let i = 0; i < lines.length; i++) {
      if (!await writeLine(id, model, lines[i], bias, seed + 7919 * i, i)) return;
      postMessage({type: "lineDone", id, line: i});
    }
    postMessage({type: "done", id});
  } catch (err) {
    if (id === job) postMessage({type: "error", id, message: String(err.stack || err)});
  }
};
