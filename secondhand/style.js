// Second Hand inference. See train/style/model.py for the training equations.
// Runs in a Worker or Node. Weights: fp16 blob + JSON layout from export_style.py.
(function (root) {
  "use strict";

  function halfToFloat(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  // y = W x + b, W row-major [rows][cols]
  function matvec(W, b, x, y, rows, cols) {
    for (let r = 0; r < rows; r++) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, o = r * cols, c = 0;
      for (; c + 3 < cols; c += 4) {
        s0 += W[o + c] * x[c]; s1 += W[o + c + 1] * x[c + 1];
        s2 += W[o + c + 2] * x[c + 2]; s3 += W[o + c + 3] * x[c + 3];
      }
      for (; c < cols; c++) s0 += W[o + c] * x[c];
      y[r] = b[r] + s0 + s1 + s2 + s3;
    }
  }

  const sig = (v) => 1 / (1 + Math.exp(-v));

  function lstm(g, c, h, H) {
    for (let j = 0; j < H; j++) {
      const i = sig(g[j]), f = sig(g[H + j]), gg = Math.tanh(g[2 * H + j]), o = sig(g[3 * H + j]);
      c[j] = f * c[j] + i * gg;
      h[j] = o * Math.tanh(c[j]);
    }
  }

  const zeros = n => new Float32Array(n);
  const clip = (v, m = 5) => Math.max(-m, Math.min(m, v));
  function join(...arrays) {
    const y = zeros(arrays.reduce((n, a) => n + a.length, 0));
    let i = 0;
    for (const a of arrays) { y.set(a, i); i += a.length; }
    return y;
  }

  // Most likely monotone alignment of observed points to the known prompt.
  // The reader scores both the letter at each point and the end of a letter.
  function align(logits, codes) {
    const L = codes.length, N = logits.length;
    if (N < L || L === 0) throw new Error("Not enough points to read the prompt");
    const back = new Uint8Array(N * L);
    const score = new Float64Array(L).fill(-Infinity);
    score[0] = 0;
    for (let t = 0; t < N; t++) {
      const boundary = t ? logits[t - 1].at(-1) : 0;
      for (let j = Math.min(t, L - 1); j >= 0; j--) {
        if (j > 0 && score[j - 1] + boundary > score[j]) {
          score[j] = score[j - 1] + boundary;
          back[t * L + j] = 1;
        }
        score[j] += .35 * logits[t][codes[j]];
      }
    }
    let j = L - 1;
    const labels = new Int32Array(N);
    for (let t = N - 1; t >= 0; t--) {
      labels[t] = j;
      j -= back[t * L + j];
    }
    return labels;
  }

  // Compare letter outlines in x-height units, without using their horizontal
  // position. Stroke count is included because it distinguishes many hands.
  function shape(pts) {
    let x = 0, y = 0, lifts = 0;
    const n = pts.length / 4;
    for (let i = 0; i < pts.length; i += 4) {
      x += pts[i]; y += pts[i + 1];
      lifts += i ? pts[i + 2] : 0;
    }
    const p = [];
    for (let i = 0; i < pts.length; i += 4) p.push([pts[i] - x / n, pts[i + 1] - .65 * y / n]);
    return {p, lifts, n};
  }

  function distance(a, b) {
    function nearest(p, q) {
      let sum = 0;
      for (const [x, y] of p) {
        let best = Infinity;
        for (const [u, v] of q) {
          const dx = u - x, dy = v - y;
          best = Math.min(best, dx * dx + dy * dy);
        }
        sum += Math.sqrt(best);
      }
      return sum / p.length;
    }
    return .5 * (nearest(a.p, b.p) + nearest(b.p, a.p))
      + .06 * Math.abs(a.lifts - b.lifts) + .011 * Math.abs(a.n - b.n);
  }

  // Compare spacing in the same units on both sides. The reference has
  // inferred labels, the output has exact ones. Each word has its own bounds.
  function measureLine(pts, text) {
    const words = [], gaps = [];
    let prev = -1, dx = 0, dy = 0;
    for (let i = 0; i < pts.length; i += 4) {
      const x = pts[i], offset = pts[i + 3];
      if (!i || (prev !== offset && text[offset - 1] === " ")) {
        words.push({start: i, left: x, right: x});
      }
      prev = offset;
      const word = words.at(-1);
      word.left = Math.min(word.left, x);
      word.right = Math.max(word.right, x);
      if (i && !pts[i + 2]) {
        const u = x - pts[i - 4], v = pts[i + 1] - pts[i - 3];
        if (v > 1.5 * Math.abs(u)) { dx += u; dy += v; }
      }
    }
    let width = 0;
    words.forEach(({left, right}, i) => {
      width += right - left;
      if (i) gaps.push(left - words[i - 1].right);
    });
    const count = text.replaceAll(" ", "").length;
    return {words, gaps, count, width: width / count, slant: dy ? dx / dy : 0};
  }

  class HandModel {
    constructor(meta, blob) {
      if (meta.version !== 1) throw new Error("Unsupported handwriting model");
      this.meta = meta;
      this.spacing = meta.spacing;
      this.vocab = new Map([...meta.vocab].map((ch, i) => [ch, i + 1]));
      this.w = {};
      const half = new Uint16Array(blob);
      let size = 0;
      for (const [key, {offset, shape}] of Object.entries(meta.layout)) {
        const end = offset + shape.reduce((a, b) => a * b, 1);
        if (offset !== size || end > half.length) throw new Error("Invalid model weights");
        size = end;
        this.w[key] = halfToFloat(half.subarray(offset, end));
      }
      if (size !== half.length) throw new Error("Unexpected model size");
      this.gates = zeros(4 * Math.max(meta.hidden, meta.enc));
    }

    linear(name, x, squash = false) {
      const b = this.w[name + ".bias"], y = zeros(b.length);
      matvec(this.w[name + ".weight"], b, x, y, y.length, x.length);
      if (squash) for (let i = 0; i < y.length; i++) y[i] = Math.tanh(y[i]);
      return y;
    }

    embed(id) {
      return this.w["embedding.weight"].subarray(48 * id, 48 * (id + 1));
    }

    // Run the two bidirectional LSTM layers on the entire reference once.
    read(line) {
      const {pts, lift} = line;
      const N = pts.length, H = this.meta.enc;
      if (!N || lift.length !== N || N > 1000) throw new Error("Invalid reference length");
      const seq = Array.from({length: N + 32}, () => zeros(8));
      for (let i = 0; i < N; i++) {
        const v = seq[i], pen = i === 0 ? 1 : lift[i - 1];
        if (i) {
          const scale = pen ? 1 : 1 / this.spacing;
          v[0] = clip((pts[i][0] - pts[i - 1][0]) * scale);
          v[1] = clip((pts[i][1] - pts[i - 1][1]) * scale);
        }
        v[2] = pen;
        if (i) seq[i - 1].set(v.subarray(0, 3), 3);
        v[6] = pts[i][1]; v[7] = 1;
      }
      let input = seq;
      for (let layer = 0; layer < 2; layer++) {
        const output = seq.map(() => zeros(2 * H));
        for (let dir = 0; dir < 2; dir++) {
          const name = "reader" + layer + (dir ? "r" : "");
          const W = this.w[name + ".weight"], b = this.w[name + ".bias"];
          const c = zeros(H), h = zeros(H), x = zeros(input[0].length + H);
          for (let t = 0; t < seq.length; t++) {
            const i = dir ? seq.length - t - 1 : t;
            x.set(input[i]); x.set(h, input[i].length);
            matvec(W, b, x, this.gates, 4 * H, x.length);
            lstm(this.gates, c, h, H);
            output[i].set(h, dir * H);
          }
        }
        input = output;
      }
      const hidden = input.slice(0, N);
      return {hidden, logits: hidden.map(h => this.linear("recognize", h))};
    }

    encode(line, prompt) {
      const {hidden, logits} = this.read(line);
      const offsets = [];
      for (let i = 0; i < prompt.length; i++) if (prompt[i] !== " ") offsets.push(i);
      const codes = offsets.map(i => this.vocab.get(prompt[i]));
      if (codes.some(id => !id)) throw new Error("Unknown prompt character");
      const labels = align(logits, codes);
      const N = hidden.length, L = codes.length, D = hidden[0].length;
      const examples = codes.map(() => []), correct = zeros(L);
      const means = codes.map(() => zeros(D)), counts = zeros(L), global = zeros(D);
      let width = 0, lifts = 0, ySum = 0, y2 = 0, hits = 0;
      for (let i = 0; i < N; i++) {
        const k = labels[i], h = hidden[i], [x, y] = line.pts[i];
        counts[k]++;
        for (let j = 0; j < D; j++) {
          means[k][j] += h[j]; global[j] += h[j] / N;
        }
        lifts += i ? line.lift[i - 1] : 1;
        width = Math.max(width, x); ySum += y; y2 += y * y;
        examples[k].push(x, y, i ? line.lift[i - 1] : 1, offsets[k]);
        if (logits[i][codes[k]] >= Math.max(...logits[i].subarray(0, -1))) {
          correct[k]++;
          hits++;
        }
      }
      const shapes = new Map();
      const letters = new Map(), avg = zeros(80);
      for (let i = 0; i < L; i++) {
        const id = codes[i], m = means[i];
        for (let j = 0; j < D; j++) m[j] /= counts[i];
        const code = this.linear("letter", join(m, this.embed(id), [counts[i] / 20]), true);
        if (!letters.has(id)) letters.set(id, []);
        letters.get(id).push(code);
        if (correct[i] >= .70 * counts[i] && counts[i] >= 4) {
          if (!shapes.has(id)) shapes.set(id, []);
          shapes.get(id).push(shape(examples[i]));
        }
        for (let j = 0; j < code.length; j++) avg[j] += code[j] / L;
      }
      const stats = [N / 20, lifts, width, ySum / 20, y2 / 20].map(v => v / L);
      const style = this.linear("style", join(global, avg, stats), true);
      const top = Math.max(...line.pts.map(p => -p[1]));
      const bottom = Math.max(...line.pts.map(p => p[1]));
      const geometry = measureLine(examples.flat(), prompt);
      return {style, letters, labels, shapes, geometry, top, bottom, confidence: hits / N};
    }

    // Each line is read independently so an imperfect alignment in one cannot
    // shift the labels in the other. Repeated letters are averaged in conditions.
    combine(a, b) {
      const letters = new Map(a.letters);
      for (const [id, examples] of b.letters) {
        letters.set(id, (letters.get(id) || []).concat(examples));
      }
      const shapes = new Map(a.shapes);
      for (const [id, examples] of b.shapes) shapes.set(id, (shapes.get(id) || []).concat(examples));
      // Keep the first sample's overall style. The second supplies examples
      // of individual letters without shifting slant or spacing for the line.
      const style = a.style;
      return {style, letters, shapes, geometry: a.geometry,
              top: Math.max(a.top, b.top), bottom: Math.max(a.bottom, b.bottom),
              confidence: Math.min(a.confidence, b.confidence)};
    }

    // The generator compresses wide hands and large word gaps. Nudge spacing
    // and slant towards the first line while retaining differences between
    // words. Short strings carry too little evidence for a reliable estimate.
    adjustLine(pts, text, writer, guesses = [], mixK = 0) {
      const ref = writer.geometry;
      if (writer.confidence < .55 || !ref.gaps.length || !pts.length) return;
      const line = measureLine(pts, text);
      if (!line.width) return;
      const weight = Math.min(1, Math.max(0, (line.count - 5) / 8));
      const scale = 1 + clip((.955 * ref.width / line.width - 1) * .5 * weight, .18);
      const shear = clip((ref.slant - line.slant) * .6 * weight, .14);
      const gap = Math.min(4, Math.max(.3, ref.gaps.reduce((a, b) => a + b) / ref.gaps.length));
      let shift = 0;
      line.words.forEach(({start}, w) => {
        const step = w ? .6 * clip(.95 * gap - scale * line.gaps[w - 1], 1.5) : 0;
        shift += step;
        const end = line.words[w + 1]?.start ?? pts.length;
        for (let i = start; i < end; i += 4) {
          pts[i] = scale * pts[i] + shear * pts[i + 1] + shift;
          // The magnifier shows moves relative to the tip. Apply the same
          // transform to each Gaussian's mean and covariance, including jumps.
          for (let k = 0; k < mixK; k++) {
            const j = (i / 4) * (6 * mixK + 1) + 6 * k;
            guesses[j + 1] = scale * guesses[j + 1] + shear * guesses[j + 2]
              + (i === start ? step / this.spacing : 0);
            const u = scale * guesses[j + 3], v = shear * guesses[j + 4], r = guesses[j + 5];
            const sx = Math.sqrt(u * u + v * v + 2 * r * u * v);
            guesses[j + 3] = sx;
            guesses[j + 5] = (r * u + v) / sx;
          }
        }
      });
    }

    conditions(text, writer) {
      const cs = [];
      for (let i = 0; i < text.length; i++) {
        if (text[i] === " ") continue;
        const id = this.vocab.get(text[i]);
        if (!id) throw new Error("Unknown character " + text[i]);
        cs.push({id, offset: i, gap: +(i > 0 && text[i - 1] === " ")});
      }
      return cs.map(({id, gap, offset}, i) => {
        const left = cs[i - 1], right = cs[i + 1];
        const x = join(this.embed(left?.id || 0), this.embed(id), this.embed(right?.id || 0), [gap, right?.gap || 0]);
        const context = this.linear("context", x, true);
        const seen = writer.letters.get(id);
        const local = zeros(80);
        if (seen) for (const v of seen) for (let j = 0; j < local.length; j++) local[j] += v[j] / seen.length;
        const vec = join(context, writer.style, local, zeros(8).fill(seen ? 1 : 0));
        return {vec, offset, gap, shapes: writer.shapes.get(id)};
      });
    }

    newState() {
      const {hidden: H, nlayers, mix} = this.meta;
      const layers = Array.from({length: nlayers}, (_, i) => ({
        c: zeros(H), h: zeros(H), x: zeros((i ? H : 272) + H),
        W: this.w["pen" + i + ".weight"], b: this.w["pen" + i + ".bias"]
      }));
      return {layers, y: zeros(3 + 12 * mix), features: zeros(8), x: 0, py: 0,
              right: 0, base: 0, steps: 0, started: false};
    }

    step(s, condition) {
      const H = this.meta.hidden;
      let x = s.features;
      for (let i = 0; i < s.layers.length; i++) {
        const layer = s.layers[i], v = layer.x;
        v.set(x);
        if (!i) v.set(condition, 8);
        v.set(layer.h, v.length - H);
        matvec(layer.W, layer.b, v, this.gates, 4 * H, v.length);
        lstm(this.gates, layer.c, layer.h, H);
        x = layer.h;
      }
      matvec(this.w["out.weight"], this.w["out.bias"], x, s.y, s.y.length, H);
      return s.y;
    }

    // Keep the rest of the line if a rare sample runs away. Snapshot only
    // the recurrent state. The gates and matrix inputs are scratch buffers.
    checkpoint(s) {
      const layers = s.layers.map(l => ({ ...l, c: l.c.slice(), h: l.h.slice() }));
      return { ...s, layers, features: s.features.slice() };
    }

    *generate(text, writer, bias, rand, mixK = 0) {
      const above = Math.min(5.5, Math.max(3.1, 1.36 * writer.top));
      const below = Math.min(3.5, Math.max(2.2, 1.6 * writer.bottom));
      let s = this.newState();
      for (const letter of this.conditions(text, writer)) {
        let best = null;
        for (let attempt = 0; attempt < 4; attempt++) {
          const t = this.checkpoint(s);
          const pts = [], guesses = [];
          const mix = mixK ? zeros(6 * mixK + 1) : null;
          const neat = best?.excess ? Math.min(.5, bias) : bias;
          let excess = 0;
          while (this.move(t, letter, neat, rand, mix)) {
            pts.push(t.x, t.py, t.features[2], letter.offset);
            if (mix) guesses.push(...mix);
            excess = Math.max(excess, -t.py - above, t.py - below, s.right - t.x - 3,
                              t.x - s.right - (letter.gap ? 7 : 5), (t.steps - 68) / 10);
          }
          // Compare only confidently aligned letters. The candidate comes
          // entirely from the decoder, with its matching recurrent state.
          let score = 0;
          if (letter.shapes) {
            const ink = shape(pts);
            score = Math.min(...letter.shapes.map(ref => distance(ink, ref)));
          }
          if (!best || excess < best.excess || (excess === best.excess && score < best.score)) {
            best = {t, pts, guesses, excess, score};
          }
          if (!best.excess && (best.score < .22 || attempt >= 2)) break;
        }
        s = best.t;
        yield {pts: best.pts, guesses: best.guesses};
      }
    }

    // Pick an action first, then a component of that action's conditional
    // Gaussian mixture. The two distributions are in different coordinate frames.
    move(s, letter, bias, rand, mix = null) {
      const {mix: M} = this.meta;
      const f = s.features;
      f[5] = +(s.steps === 0);
      f[6] = s.steps / 20;
      f[7] = Math.min(6, s.right - s.base);
      const y = this.step(s, letter.vec);
      const temp = 1 + .65 * bias;
      let down = y[0] * temp, up = y[1] * temp, end = y[2] * temp;
      if (!s.steps) {
        end = -Infinity;
        if (!s.started || letter.gap) down = -Infinity;
      }
      const mx = Math.max(down, up, end);
      down = Math.exp(down - mx); up = Math.exp(up - mx); end = Math.exp(end - mx);
      const draw = rand() * (down + up + end);
      if (draw >= down + up || s.steps >= 96) {
        s.base = s.right; s.steps = 0;
        return false;
      }
      const lift = draw >= down ? 1 : 0;
      const start = 3 + lift * 6 * M, weights = zeros(M);
      let best = -Infinity;
      for (let j = 0; j < M; j++) best = Math.max(best, y[start + j]);
      let sum = 0;
      for (let j = 0; j < M; j++) {
        weights[j] = Math.exp((y[start + j] - best) * (1 + bias));
        sum += weights[j];
      }
      let r = rand() * sum, j = 0;
      for (; j < M - 1; j++) if ((r -= weights[j]) < 0) break;
      const sigma = i => Math.exp(Math.min(4, Math.max(-5.5, y[i])) - bias * .8);
      const sx = sigma(start + 3 * M + j), sy = sigma(start + 4 * M + j);
      const rho = .995 * Math.tanh(y[start + 5 * M + j]);
      const mag = Math.sqrt(-2 * Math.log(Math.max(1e-10, rand()))), theta = 2 * Math.PI * rand();
      const a = mag * Math.cos(theta), b = mag * Math.sin(theta);
      const x = y[start + M + j] + sx * a;
      const v = y[start + 2 * M + j] + sy * (rho * a + Math.sqrt(1 - rho * rho) * b);
      if (mix) {
        const K = (mix.length - 1) / 6;
        const scale = lift ? 1 / this.spacing : 1;
        const top = Array.from({length: M}, (_, m) => m).sort((i, k) => weights[k] - weights[i]);
        for (let k = 0; k < K; k++) {
          const m = top[k], i = start + m;
          mix[6*k] = weights[m] / sum;
          mix[6*k+1] = (y[i + M] + (lift ? s.right - s.x : 0)) * scale;
          mix[6*k+2] = (y[i + 2*M] - (lift ? s.py : 0)) * scale;
          mix[6*k+3] = sigma(i + 3*M) * scale;
          mix[6*k+4] = sigma(i + 4*M) * scale;
          mix[6*k+5] = .995 * Math.tanh(y[i + 5*M]);
        }
        mix[mix.length-1] = up / (up + down);
      }
      const nx = lift ? s.right + x : s.x + this.spacing * x;
      const ny = lift ? v : s.py + this.spacing * v;
      f[0] = s.started ? clip(lift ? nx - s.x : x) : 0;
      f[1] = s.started ? clip(lift ? ny - s.py : v) : 0;
      f[2] = lift;
      s.right = s.started ? Math.max(s.right, nx) : nx;
      if (!s.started) s.base = nx;
      f[3] = clip(nx - s.right);
      f[4] = clip(ny);
      s.started = true; s.x = nx; s.py = ny; s.steps++;
      return true;
    }
  }
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const api = { HandModel, mulberry32 };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.HandEngine = api;
})(typeof self !== "undefined" ? self : this);
