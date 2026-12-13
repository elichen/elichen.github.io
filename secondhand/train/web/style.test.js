const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {HandModel, mulberry32} = require("../../style.js");
const Ink = require("../../ink.js");
const hands = require("../../model/hands.json");
const profiles = require("../../model/prompts.json");
const meta = require("../../model/style.json");
const weights = fs.readFileSync(path.resolve(__dirname, "../../model/style.bin"));
const buffer = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);
const model = new HandModel(meta, buffer);
const prompt = "The quick brown fox";
const ref = model.encode(hands[0], prompt);

test("the fp16 blob matches its layout, and a truncated download is rejected", () => {
  assert.equal(createHash("sha256").update(weights).digest("hex"), meta.sha256);
  assert.throws(() => new HandModel(meta, buffer.slice(0, -2)), /weights/);
});

test("flat or empty pads have no x-height", () => {
  for (const pad of [[], [[[0, 0]]], [[[0, 30], [5000, 30.0001]]]]) {
    assert.equal(Ink.normalize(pad, profiles[prompt], meta.spacing), null);
  }
});

test("alignment covers the whole prompt and the second sample retains the first style", () => {
  const letters = [...prompt.replaceAll(" ", "")];
  assert.equal(ref.labels.length, hands[0].pts.length);
  assert.deepEqual([...new Set(ref.labels)], letters.map((_, i) => i));
  assert.ok(ref.labels.every((k, i) => !i || k >= ref.labels[i - 1]));
  assert.ok(ref.confidence > .7);
  assert.equal(ref.letters.get(model.vocab.get("o")).length, 2);
  const other = model.encode(hands[2], prompt);
  const both = model.combine(ref, other);
  assert.equal(both.letters.get(model.vocab.get("o")).length, 4);
  assert.equal(ref.letters.get(model.vocab.get("o")).length, 2);
  assert.deepEqual(both.style, ref.style);
  assert.notDeepEqual(other.style, ref.style);
  assert.throws(() => model.conditions("é", ref), /Unknown/);
});

function generate(text, writer, seed, bias, k) {
  const points = [], guesses = [];
  for (const part of model.generate(text, writer, bias, mulberry32(seed), k)) {
    points.push(...part.pts);
    guesses.push(...part.guesses);
  }
  model.adjustLine(points, text, writer, guesses, k);
  return {points, guesses};
}

test("every character gets ink, word starts lift, and the loupe stays in sync", () => {
  const text = "hello my friend!";
  const {points, guesses} = generate(text, ref, 1000, 1, 5);
  assert.ok(points.every(Number.isFinite));
  assert.ok(guesses.every(Number.isFinite));
  assert.equal(guesses.length, points.length / 4 * 31);
  const labels = new Set();
  for (let i = 0; i < points.length; i += 4) {
    const ch = points[i + 3];
    if (!labels.has(ch) && (ch === 0 || text[ch - 1] === " ")) assert.equal(points[i + 2], 1);
    labels.add(ch);
    const lift = guesses[i / 4 * 31 + 30];
    assert.ok(lift >= 0 && lift <= 1);
  }
  assert.equal([...labels].map(i => text[i]).join(""), text.replaceAll(" ", ""));
  assert.deepEqual(generate(text, ref, 1000, 1, 0).points, points);
});

test("random seed and reference each affect the result", () => {
  const a = generate("fox", ref, 42, 1, 0).points;
  assert.notDeepEqual(a, generate("fox", ref, 43, 1, 0).points);
  const other = model.encode(hands[3], prompt);
  assert.notDeepEqual(a, generate("fox", other, 42, 1, 0).points);
});
