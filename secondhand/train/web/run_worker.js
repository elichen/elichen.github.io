// Exercise the browser's real message protocol and local assets under Node.
// Each call handles a complete job. Use separate instances for parallel runs.
const path = require("node:path");
const fs = require("node:fs");
const vm = require("node:vm");

function runWorker(root = path.resolve(__dirname, "../..")) {
  const messages = [];
  // Also support an older checkout with pinned hand.json and hand.bin.
  const read = url => {
    const local = url.replace(/^https:\/\/huggingface\.co\/.*\/secondhand\//, "");
    return fs.readFileSync(path.join(root, local.split("?")[0]));
  };
  const ctx = vm.createContext({
    console, MessageChannel, Math, Array, Map, Float32Array, Float64Array,
    Uint8Array, Uint16Array, Int32Array,
    importScripts: url => vm.runInContext(read(url).toString(), ctx, {filename: url}),
    fetch: async url => new Response(read(url)),
    postMessage: m => messages.push(m)
  });
  ctx.self = ctx;
  ctx.importScripts("worker.js");
  return async data => {
    messages.length = 0;
    await ctx.onmessage({data});
    const error = messages.find(m => m.type === "error");
    if (error) throw new Error(error.message);
    if (messages.at(-1)?.type !== "done") throw new Error("Incomplete worker response");
    return messages.slice();
  };
}

module.exports = {runWorker};
