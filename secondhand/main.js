(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const css = getComputedStyle(document.documentElement);
  const C = (name) => css.getPropertyValue(name).trim();
  const COLOR = {
    surface: C("--surface"), rule: C("--rule"), ditto: C("--ditto"), haze: C("--haze"),
    pupil: C("--pupil"), tick: C("--tick"), muted: C("--muted")
  };
  const PROMPT = $("prompt-text").textContent;

  const EXTRA = $("extra-text").textContent;
  const sheet = $("sheet"), sheetCtx = sheet.getContext("2d");

  let spacing = 0.2, vocab = null, calib = null, hands = [];
  let ready = false;

  let drawing = false, idleTimer = 0;
  // Reference ink plus an optional second line, both in x-height units.
  let prime = null, handIndex = -1, revision = 0;

  // sheet state
  let job = 0, seed = 1, lines = [], renderXh = 22, playing = false;

  const worker = new Worker("worker.js?h=4");
  worker.onerror = (e) => {
    console.error("worker:", e.message);
    resetSheet();
    $("sheet-status").textContent = "The network stopped with an error.";
  };

  // ---------- canvas sizing ----------
  function fit(canvas, ctx, height) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.height = height + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return w;
  }

  // squared paper with darker baselines every `every` squares
  function grid(ctx, w, h, size, baseline0, every) {
    ctx.fillStyle = COLOR.surface;
    ctx.fillRect(0, 0, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = COLOR.rule;
    ctx.globalAlpha = 0.45;
    ctx.beginPath();
    const off = baseline0 % size;
    for (let y = off; y < h; y += size) { ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(w, Math.round(y) + 0.5); }
    for (let x = (w % size) / 2; x < w; x += size) { ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, h); }
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.beginPath();
    for (let y = baseline0; y < h; y += size * every) { ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(w, Math.round(y) + 0.5); }
    ctx.stroke();
  }

  // ---------- the writing pads ----------
  function resetSheet() {
    job++;
    worker.postMessage({ type: "cancel" });
    lines = [];
    stripText = "";
    stripIndex = -2;
    drawStrip(-1);
    $("save").disabled = true;
    if (ready) $("sheet-status").textContent = "";
    layoutSheet();
  }

  // Never allow an old sample (including a borrowed hand) to survive a pad
  // edit. Write it and the idle timer both read the latest completed strokes.
  function editPad() {
    clearTimeout(idleTimer);
    if (prime || lines.length) resetSheet();
    prime = null;
    handIndex = -1;
    markHands();
    setStatus("");
    $("pad2-status").textContent = "";
  }

  function makePad(suffix) {
    const canvas = $("pad" + suffix), ctx = canvas.getContext("2d");
    const undo = $("undo" + suffix), clear = $("clear" + suffix);
    const strokes = [];
    let stroke = null, pointer = null, scale = 1, refW = 0, refH = 0;

    function draw() {
      if (!canvas.clientWidth) return;
      const h = canvas.clientWidth < 600 ? 140 : 168;
      const w = fit(canvas, ctx, h), base = h * 4.6 / 7;
      grid(ctx, w, h, h / 7, base, 100);
      const borrowed = !suffix && prime?.kind === "hand";
      if (borrowed) {
        const {pts, lift} = prime.line;
        const xh = Math.min(h / 7 * .95, (w - 36) / Math.max(...pts.map(p => p[0])),
          (base - 8) / Math.max(.1, ...pts.map(p => -p[1])),
          (h - base - 8) / Math.max(.1, ...pts.map(p => p[1])));
        drawLine(ctx, pts, lift, 18, base, xh, COLOR.pupil, false);
      }
      // Keep coordinates from one pad in a single frame across rotation/resizing.
      if (!stroke && !strokes.length) { refW = w; refH = h; }
      scale = Math.min(1, w / refW, h / refH);
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.strokeStyle = COLOR.pupil; ctx.lineWidth = 2.2;
      for (const s of stroke ? [...strokes, stroke] : strokes) {
        ctx.beginPath();
        s.forEach(([x, y], i) => i ? ctx.lineTo(x * scale, y * scale) : ctx.moveTo(x * scale, y * scale));
        if (s.length === 1) ctx.lineTo(s[0][0] * scale + .1, s[0][1] * scale);
        ctx.stroke();
      }
      $(canvas.id + "-empty").hidden = !!(strokes.length || stroke || borrowed);
      undo.disabled = !strokes.length || !!stroke;
      clear.disabled = (!strokes.length && !borrowed) || !!stroke;
      if (!suffix) $("more").hidden = !strokes.length;
    }
    function reset() {
      stroke = null;
      pointer = null;
      strokes.length = 0;
    }
    function point(e) {
      const r = canvas.getBoundingClientRect();
      return [(e.clientX - r.left) / scale, (e.clientY - r.top) / scale];
    }
    canvas.addEventListener("pointerdown", e => {
      if (drawing || e.button !== 0) return;
      e.preventDefault();
      try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* pointer already gone */ }
      editPad();
      drawing = true;
      pointer = e.pointerId;
      stroke = [point(e)];
      draw();
    });
    canvas.addEventListener("pointermove", e => {
      if (pointer !== e.pointerId) return;
      const evs = e.getCoalescedEvents?.() || [];
      for (const ev of evs.length ? evs : [e]) stroke.push(point(ev));
      draw();
    });
    function endStroke(e) {
      if (pointer !== e.pointerId) return;
      if (e.type === "pointerup") {
        const [x, y] = point(e), last = stroke.at(-1);
        if (x !== last[0] || y !== last[1]) stroke.push([x, y]);
        strokes.push(stroke);
      }
      drawing = false;
      stroke = null;
      pointer = null;
      draw();
      if (first.strokes.length) idleTimer = setTimeout(() => write(true), 950);
    }
    canvas.addEventListener("pointerup", endStroke);
    canvas.addEventListener("pointercancel", endStroke);
    canvas.addEventListener("lostpointercapture", endStroke);
    function change(removeAll) {
      if (drawing) return;
      editPad();
      if (removeAll) reset();
      else strokes.pop();
      if (!first.strokes.length) showExtra(false);
      draw();
      if (first.strokes.length) write(true);
    }
    undo.addEventListener("click", () => change(false));
    clear.addEventListener("click", () => change(true));
    return {strokes, reset, draw};
  }

  const first = makePad(""), second = makePad("2");
  function drawPad() { first.draw(); second.draw(); }
  function setStatus(text) { $("pad-status").textContent = text; }

  function showExtra(show) {
    $("extra-pad").hidden = !show;
    $("more").textContent = show ? "Remove second line" : "Add the remaining letters";
    $("more").setAttribute("aria-expanded", String(show));
    if (show) second.draw();
    else {
      second.reset();
      $("pad2-status").textContent = "";
    }
  }

  $("more").addEventListener("click", () => {
    if (drawing) return;
    const show = $("extra-pad").hidden;
    const changed = !show && second.strokes.length;
    showExtra(show);
    if (changed) { editPad(); write(true); }
    if (show) $("pad2").focus({preventScroll: true});
  });

  function readPad() {
    clearTimeout(idleTimer);
    if (drawing || !calib) return false;
    if (!first.strokes.length) {
      setStatus("Write the line above or choose a borrowed hand.");
      return false;
    }
    function read(pad, prompt, label) {
      const line = Ink.normalize(pad.strokes, calib[prompt], spacing);
      if (!line || line.xh < 4 || line.pts.length < 130) {
        $(label).textContent = "Write all the words on this line large enough to read.";
        return null;
      }
      if (line.pts.length > 1000) {
        $(label).textContent = "Try again with a little more room between letters.";
        return null;
      }
      return line;
    }
    const line = read(first, PROMPT, "pad-status");
    if (!line) return false;
    const extra = second.strokes.length ? read(second, EXTRA, "pad2-status") : null;
    if (second.strokes.length && !extra) return false;
    prime = { kind: "pad", line, extra, xh: line.xh };
    revision++;
    setStatus("Reading your handwriting…");
    return true;
  }

  // ---------- borrowed hands ----------
  function drawLine(ctx, pts, lift, x0, base, xh, color, ditto) {
    const path = new Path2D();
    let start = true;
    for (let i = 0; i < pts.length; i++) {
      const x = x0 + pts[i][0] * xh, y = base + pts[i][1] * xh;
      if (start) { path.moveTo(x, y); path.lineTo(x + 0.01, y); } else path.lineTo(x, y);
      start = lift[i] === 1;
    }
    strokeInk(ctx, path, xh, color, ditto);
  }

  function strokeInk(ctx, path, xh, color, ditto) {
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    if (ditto) {
      // spirit-duplicator bleed: a soft violet halo under a fine core
      ctx.strokeStyle = COLOR.haze; ctx.globalAlpha = 0.6; ctx.lineWidth = Math.max(2.5, xh * 0.24);
      ctx.stroke(path);
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.3, xh * (ditto ? 0.1 : 0.09));
    ctx.stroke(path);
  }

  function buildHands() {
    const box = $("hands");
    box.textContent = "";
    hands.forEach((h, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "hand";
      b.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-label", `Borrowed hand ${i + 1}`);
      const c = document.createElement("canvas");
      b.appendChild(c);
      box.appendChild(b);
      const ctx = c.getContext("2d");
      const w = c.clientWidth || 132, hgt = c.clientHeight || 34, dpr = Math.min(window.devicePixelRatio || 1, 2);
      c.width = w * dpr; c.height = hgt * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      let wx = 0;
      for (const p of h.pts) wx = Math.max(wx, p[0]);
      const xh = Math.min((w - 12) / wx, hgt / 3.1);
      drawLine(ctx, h.pts, h.lift, 6, hgt * 0.68, xh, COLOR.pupil, false);
      b.addEventListener("click", () => useHand(i));
    });
  }

  function markHands() {
    [...$("hands").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === handIndex)));
  }

  function useHand(i) {
    clearTimeout(idleTimer);
    first.reset();
    drawing = false;
    showExtra(false);
    handIndex = i;
    revision++;
    prime = { kind: "hand", line: hands[i], xh: 22, label: `hand ${i + 1}` };
    markHands();
    setStatus(`Borrowed hand ${i + 1}. Write on the pad to use your own instead.`);
    drawPad();
    write(true);
  }

  // ---------- text ----------
  function cleanText(raw) {
    const t = raw
      .replace(/[‘’‛′]/g, "'").replace(/[“”„″]/g, '"').replace(/[–—]/g, "-").replace(/…/g, "...")
      .replace(/\s+/g, " ").trim();
    const dropped = new Set();
    const kept = [...t].filter((ch) => {
      if (ch === " " || vocab.has(ch)) return true;
      dropped.add(ch); return false;
    }).join("").replace(/\s+/g, " ").trim();
    $("text-note").textContent = dropped.size
      ? `The network skipped unsupported characters (${[...dropped].join(" ")}).`
      : "";
    return kept;
  }

  // Greedy wrap, then re-wrap narrower so the last line isn't left with a word or two.
  function wrap(text, perLine) {
    const first = wrapGreedy(text, perLine);
    if (first.length < 2) return first;
    const even = Math.ceil(text.length / first.length) + 2;
    const balanced = wrapGreedy(text, Math.min(perLine, even));
    return balanced.length === first.length ? balanced : first;
  }

  function wrapGreedy(text, perLine) {
    const words = text.split(" ");
    const out = [];
    let cur = "";
    for (const w of words) {
      if (!cur) cur = w;
      else if ((cur + " " + w).length <= perLine) cur += " " + w;
      else { out.push(cur); cur = w; }
    }
    if (cur) out.push(cur);
    // very long words: hard split
    return out.flatMap((l) => (l.length <= perLine + 6 ? [l] : l.match(new RegExp(`.{1,${perLine}}`, "g"))));
  }

  // ---------- writing ----------
  const MARGIN = 22;

  function charsPerLine() {
    let wx = 0;
    for (const p of prime.line.pts) wx = Math.max(wx, p[0]);
    const perChar = wx / PROMPT.length;                 // x-heights per character, in this hand
    const room = (sheet.clientWidth - 2 * MARGIN) / renderXh;
    return Math.max(8, Math.min(42, Math.floor(room / perChar)));
  }

  function write(newSeed) {
    if (!ready || drawing) return;
    clearTimeout(idleTimer);
    if (!prime && !readPad()) return;
    const text = cleanText($("text").value);
    if (!text) {
      if (prime.kind === "pad") setStatus("Enter some text to write.");
      resetSheet();
      return;
    }
    if (newSeed) seed = (Math.random() * 1e9) | 0;
    renderXh = prime.kind === "hand" ? 18 : Math.max(9, Math.min(36, prime.xh));
    const ys = prime.line.pts.concat(prime.extra?.pts || []).map(p => p[1]);
    above = Math.max(2.65, Math.min(4.5, -Math.min(...ys))) + .45;
    below = Math.max(1.35, Math.min(2.6, Math.max(...ys))) + .45;
    const parts = wrap(text, charsPerLine());
    job++;
    let offset = 0;
    lines = parts.map((t) => {
      const l = { text: t, offset, pts: [], mix: [], drawn: 0, done: false, bounds: null };
      offset += t.length + 1;
      return l;
    });
    stripText = lines.map((l) => l.text).join(" ");
    stripIndex = -2;
    worker.postMessage({
      type: "write", id: job, revision, prime: prime.line, primeText: PROMPT, extra: prime.extra, extraText: EXTRA,
      lines: parts, bias: Number($("neat").value) / 10, seed
    });
    $("save").disabled = true;
    $("sheet-status").textContent = "Writing…";
    drawStrip(-1);
    layoutSheet();
    if (!playing) { playing = true; requestAnimationFrame(tick); }
  }

  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "ready") {
      spacing = m.spacing;
      vocab = new Set(m.vocab);
      ready = true;
      if (prime || (calib && first.strokes.length)) write(true);
      else if (!drawing && hands.length) useHand(0);
      return;
    }
    if (m.id != null && m.id !== job) return;
    if (m.type === "error") {
      console.error(m.message);
      resetSheet();
      $("sheet-status").textContent = ready ? "Couldn’t write this line. Try again."
        : "Couldn’t load the handwriting model. Reload to try again.";
      return;
    }
    if (m.type === "read" && prime.kind === "pad") {
      setStatus(m.confidence < .55
        ? "Some letters were hard to recognize. Check the words on the pad."
        : prime.extra ? "Using both lines of your handwriting." : "Using your handwriting.");
    }
    if (m.type === "points") {
      $("sheet-status").textContent = "";
      const l = lines[m.line];
      l.bounds = m.bounds;
      const stride = 6 * m.mixK + 1;
      for (let i = 0, j = 0; i < m.pts.length; i += 4, j += stride) {
        l.pts.push([m.pts[i], m.pts[i + 1], m.pts[i + 2], m.pts[i + 3]]);
        l.mix.push(m.mix.subarray(j, j + stride));
      }
    } else if (m.type === "lineDone") {
      lines[m.line].done = true;
    }
  };

  // ---------- the sheet ----------
  let sheetW = 0;
  let above = 3.1, below = 1.8;
  const rowH = () => renderXh * (above + below);

  function layoutSheet() {
    const h = Math.max(220, Math.ceil(lines.length * rowH() + renderXh * .75));
    sheetW = fit(sheet, sheetCtx, h);
    drawSheet();
  }

  function baselineOf(i) { return renderXh * above + i * rowH(); }

  function drawSheet() {
    const h = sheet.clientHeight;
    grid(sheetCtx, sheetW, h, rowH() / 5, baselineOf(0), 5);
    let pen = null;
    lines.forEach((l, i) => {
      if (!l.drawn) return;
      // Fit the complete bounds before the first stroke. The scale stays fixed
      // during animation, including letters that reach left of the first point.
      const b = l.bounds;
      const xh = Math.min(renderXh, (sheetW - 2 * MARGIN) / Math.max(.1, b.width),
        (above - .25) * renderXh / Math.max(.1, -b.minY),
        (below - .25) * renderXh / Math.max(.1, b.maxY));
      const path = new Path2D();
      const base = baselineOf(i);
      for (let k = 0; k < l.drawn; k++) {
        const p = l.pts[k];
        const x = MARGIN + (p[0] - b.minX) * xh, y = base + p[1] * xh;
        if (k === 0 || p[2] === 1) { path.moveTo(x, y); path.lineTo(x + 0.01, y); } else path.lineTo(x, y);
        if (k === l.drawn - 1 && !(l.done && l.drawn === l.pts.length)) pen = { line: l, k, xh, mix: l.mix[l.drawn] };
      }
      strokeInk(sheetCtx, path, xh, COLOR.ditto, true);
    });
    if ($("guesses").checked) drawLoupe(pen);
    if (pen) {
      const p = pen.line.pts[pen.k], i = lines.indexOf(pen.line);
      const x = MARGIN + (p[0] - pen.line.bounds.minX) * pen.xh, y = baselineOf(i) + p[1] * pen.xh;
      sheetCtx.fillStyle = COLOR.tick;
      sheetCtx.beginPath(); sheetCtx.arc(x, y, 3, 0, Math.PI * 2); sheetCtx.fill();
    }
  }

  // Close-up of the pen tip: the last few moves, and the network's guesses for
  // the next one, one ellipse (two standard deviations) per likely component.
  const loupe = $("loupe"), loupeCtx = loupe.getContext("2d");
  const LOUPE = 150, ZOOM = 20;          // pixels per resampling step in the close-up
  (function fitLoupe() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    loupe.width = LOUPE * dpr; loupe.height = LOUPE * dpr;
    loupeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  })();

  function drawLoupe(pen) {
    const ctx = loupeCtx, c = LOUPE / 2;
    ctx.fillStyle = COLOR.surface;
    ctx.fillRect(0, 0, LOUPE, LOUPE);
    if (!pen || !pen.mix) { $("loupe-cap").textContent = "Next move"; return; }
    const l = pen.line, tip = l.pts[pen.k], unit = ZOOM / spacing;   // px per x-height
    const X = (p) => c + (p[0] - tip[0]) * unit, Y = (p) => c + (p[1] - tip[1]) * unit;
    // grid at the sheet's square size
    ctx.strokeStyle = COLOR.rule; ctx.globalAlpha = 0.45; ctx.lineWidth = 1;
    const sq = 0.9 * unit;
    ctx.beginPath();
    for (let g = ((c - tip[0] * unit) % sq + sq) % sq; g < LOUPE; g += sq) { ctx.moveTo(g, 0); ctx.lineTo(g, LOUPE); }
    for (let g = ((c - tip[1] * unit) % sq + sq) % sq; g < LOUPE; g += sq) { ctx.moveTo(0, g); ctx.lineTo(LOUPE, g); }
    ctx.stroke(); ctx.globalAlpha = 1;
    // recent ink
    const path = new Path2D();
    const from = Math.max(0, pen.k - 14);
    for (let k = from; k <= pen.k; k++) {
      const p = l.pts[k];
      if (k === from || p[2] === 1) path.moveTo(X(p), Y(p)); else path.lineTo(X(p), Y(p));
    }
    strokeInk(ctx, path, 40, COLOR.ditto, true);
    // guesses
    const mix = pen.mix, K = (mix.length - 1) / 6;
    ctx.strokeStyle = COLOR.tick; ctx.fillStyle = COLOR.tick;
    for (let j = K - 1; j >= 0; j--) {
      const w = mix[6 * j];
      if (w < 0.02) continue;
      const cx = c + mix[6 * j + 1] * ZOOM, cy = c + mix[6 * j + 2] * ZOOM;
      const sx = mix[6 * j + 3], sy = mix[6 * j + 4], r = mix[6 * j + 5];
      const a = sx * sx, b = r * sx * sy, d = sy * sy;
      const mean = (a + d) / 2, dev = Math.sqrt(((a - d) / 2) ** 2 + b * b);
      const r1 = Math.sqrt(mean + dev) * 2 * ZOOM, r2 = Math.sqrt(Math.max(mean - dev, 1e-9)) * 2 * ZOOM;
      ctx.globalAlpha = 0.25 + 0.6 * w; ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.ellipse(cx, cy, Math.max(r1, 2), Math.max(r2, 2), 0.5 * Math.atan2(2 * b, a - d), 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = 0.12 * w; ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = COLOR.tick;
    ctx.beginPath(); ctx.arc(c, c, 3, 0, Math.PI * 2); ctx.fill();
    $("loupe-cap").textContent = `Next move · lift ${Math.round(mix[mix.length - 1] * 100)}%`;
  }

  // Text strip showing the current letter
  let stripText = "", stripIndex = -2;
  function drawStrip(idx) {
    if (idx === stripIndex) return;
    stripIndex = idx;
    const el = $("strip");
    el.textContent = "";
    const a = document.createElement("span"); a.className = "done"; a.textContent = stripText.slice(0, Math.max(0, idx));
    el.appendChild(a);
    if (idx >= 0 && idx < stripText.length) {
      const b = document.createElement("span"); b.className = "now"; b.textContent = stripText[idx];
      el.appendChild(b);
    }
    el.appendChild(document.createTextNode(stripText.slice(Math.max(0, idx + 1))));
  }

  function tick() {
    let active = lines.find((l) => !(l.done && l.drawn >= l.pts.length));
    if (active) {
      // Draw the buffered line at about the pace it is written.
      const queued = active.pts.length - active.drawn;
      if (!queued) { requestAnimationFrame(tick); return; }
      active.drawn = Math.min(active.pts.length, active.drawn + Math.max(3, Math.ceil(queued / 48)));
      if (active.drawn) drawStrip(active.offset + Math.min(active.pts[active.drawn - 1][3], active.text.length - 1));
      drawSheet();
      requestAnimationFrame(tick);
    } else {
      drawStrip(stripText.length);
      drawSheet();
      playing = false;
      $("save").disabled = !lines.length;
    }
  }

  // ---------- controls ----------
  $("compose").addEventListener("submit", (e) => { e.preventDefault(); write(true); });
  $("again").addEventListener("click", () => write(true));
  $("neat").addEventListener("change", () => write(false));
  $("guesses").addEventListener("change", () => { $("loupe-box").hidden = !$("guesses").checked; drawSheet(); });
  $("save").addEventListener("click", () => {
    sheet.toBlob((blob) => {
      if (!blob) { $("sheet-status").textContent = "Couldn’t save the image."; return; }
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "second-hand.png";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  });

  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { drawPad(); layoutSheet(); }, 120);
  });

  // ---------- start ----------
  drawPad();
  layoutSheet();
  Promise.all([
    fetch("model/prompts.json").then((r) => r.json()),
    fetch("model/hands.json").then((r) => r.json())
  ]).then(([c, h]) => {
    calib = c;
    hands = h;
    buildHands();
    if (ready && !prime && !drawing) {
      if (first.strokes.length) write(true);
      else if (hands.length) useHand(0);
    }
  }).catch((err) => {
    console.error(err);
    $("sheet-status").textContent = "Couldn’t load the handwriting samples. Reload to try again.";
  });
})();
