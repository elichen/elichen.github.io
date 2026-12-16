const $ = (id) => document.getElementById(id);
const canvas = $('board'),
  tip = $('tip');
let grid, gridSource, hover;
const agent = new SnakeTransformerAgent(),
  sim = new SnakeSim();
const index = (p) => p.y * 20 + p.x;
let pin = null,
  pred,
  playing = true,
  timer,
  ready = false,
  busy = false,
  pending = false,
  draggingFood = false,
  movedFood = false,
  suppressClick = false;
let snapshots = [sim.snapshot()],
  cursor = 0,
  wins = 0,
  games = 0,
  latency = 0;

function reset() {
  clearTimeout(timer);
  sim.reset();
  pin = null;
  snapshots = [sim.snapshot()];
  cursor = 0;
  refresh();
}
function draw() {
  const c = canvas.getContext('2d'),
    n = 20,
    s = canvas.width / n;
  const xy = (i) => [((i % n) + 0.5) * s, (Math.floor(i / n) + 0.5) * s];
  const origin = index(pin || sim.snake[0]);
  const peak = Math.max(...grid) || 1;
  c.fillStyle = '#101724';
  c.fillRect(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < n * n; i++) {
    const [x, y] = xy(i);
    const v = Math.sqrt(grid[i] / peak);
    c.fillStyle =
      v < 0.5
        ? 'rgb(' + (23 + 38 * v) + ',' + (32 + 132 * v) + ',' + (48 + 324 * v) + ')'
        : 'rgb(' + (42 + 56 * (v - 0.5)) + ',' + (98 + 250 * (v - 0.5)) + ',' + (210 + 90 * (v - 0.5)) + ')';
    c.fillRect(x - s / 2 + 1, y - s / 2 + 1, s - 2, s - 2);
  }
  function dot(i, r, color) {
    c.fillStyle = color;
    c.beginPath();
    c.arc(...xy(i), s * r, 0, 7);
    c.fill();
  }
  const body = sim.snake.map(index);
  c.lineCap = c.lineJoin = 'round';
  c.beginPath();
  body.forEach((i, j) => (j ? c.lineTo(...xy(i)) : c.moveTo(...xy(i))));
  c.strokeStyle = '#101724';
  c.lineWidth = s * 0.56;
  c.stroke();
  const gradient = c.createLinearGradient(...xy(body.at(-1)), ...xy(body[0]));
  gradient.addColorStop(0, '#50bc85');
  gradient.addColorStop(1, '#c4fa80');
  c.strokeStyle = gradient;
  c.lineWidth = s * 0.43;
  c.stroke();
  if (body.length > 1) dot(body.at(-1), 0.11, '#12201b');
  dot(body[0], 0.37, '#c4fa80');
  c.save();
  c.translate(...xy(body[0]));
  c.rotate(((sim.dir - 1) * Math.PI) / 2);
  for (const side of [-1, 1]) {
    c.fillStyle = '#12201b';
    c.beginPath();
    c.arc(0.14 * s, side * 0.145 * s, 0.068 * s, 0, 7);
    c.fill();
  }
  c.restore();
  if (sim.food) {
    const food = index(sim.food);
    dot(food, 0.54, '#ff746236');
    dot(food, 0.34, '#ff7462');
    if (draggingFood || (hover && isFood(hover))) {
      c.lineWidth = 3;
      c.strokeStyle = '#fffb';
      c.beginPath();
      c.arc(...xy(food), s * 0.44, 0, 7);
      c.stroke();
    }
  }
  if (!sim.done && pred) {
    const head = sim.snake[0];
    const deltas = [-1, 0, 1];
    for (let a = 0; a < 3; a++) {
      const p = pred.probs[a];
      if (p < 0.02) continue;
      const d = (sim.dir + deltas[a] + 4) % 4;
      const nx = head.x + DIRS[d].x,
        ny = head.y + DIRS[d].y;
      if (nx < 0 || nx >= n || ny < 0 || ny >= n) continue;
      const best = a === pred.relAction;
      c.save();
      c.translate((nx + 0.5) * s, (ny + 0.5) * s);
      c.rotate(((d - 1) * Math.PI) / 2);
      c.lineCap = c.lineJoin = 'round';
      c.beginPath();
      c.moveTo(-0.12 * s, -0.17 * s);
      c.lineTo(0.13 * s, 0);
      c.lineTo(-0.12 * s, 0.17 * s);
      c.globalAlpha = best ? 0.5 + 0.5 * p : 0.25 + 0.65 * p;
      c.lineWidth = 7;
      c.strokeStyle = '#0c1525';
      c.stroke();
      c.lineWidth = 3.5;
      c.strokeStyle = best ? '#bcf886' : '#f4f6fb';
      c.stroke();
      c.restore();
    }
  }
  const [x, y] = xy(origin);
  c.lineWidth = 7;
  c.strokeStyle = '#0c1525';
  c.strokeRect(x - 22, y - 22, 44, 44);
  c.lineWidth = 4;
  c.strokeStyle = 'white';
  c.strokeRect(x - 22, y - 22, 44, 44);
  $('peak').textContent = 'Peak ' + percent(peak);
  showTip();
}
function percent(value) {
  return Number((100 * value).toPrecision(4)) + '%';
}
function showTip() {
  tip.hidden = draggingFood || !hover || !grid;
  if (tip.hidden) return;
  const { x, y } = hover;
  const idx = index(hover);
  tip.textContent = percent(grid[idx]) + (gridSource ? ' · ' + gridSource[idx] : '');
  const tx = x < 3 ? 0 : x > 16 ? -100 : -50;
  const ty = y < 3 ? 0 : -100;
  tip.style.left = Math.max(2, Math.min(98, (x + 0.5) * 5)) + '%';
  tip.style.top = (y < 3 ? y + 1.3 : y - 0.3) * 5 + '%';
  tip.style.transform = 'translate(' + tx + '%,' + ty + '%)';
}
function computeGrid() {
  const layerVal = $('layer').value,
    headVal = $('head').value;
  $('head').disabled = layerVal === 'all';
  if (layerVal === 'all') {
    const out = new Float32Array(400),
      src = new Array(400);
    for (let l = 0; l < pred.attention.length; l++) {
      for (let h = 0; h < pred.attention[l].length; h++) {
        const row = pred.attention[l][h];
        for (let i = 0; i < 400; i++) {
          if (row[i] > out[i]) {
            out[i] = row[i];
            src[i] = 'L' + (l + 1) + ' H' + (h + 1);
          }
        }
      }
    }
    $('subtitle').textContent = 'Peak attention across all 16 heads from the outlined cell.';
    return { grid: out, source: src };
  }
  const l = Number(layerVal),
    heads = pred.attention[l];
  if (headVal === 'peak') {
    const out = new Float32Array(400),
      src = new Array(400);
    for (let h = 0; h < heads.length; h++) {
      const row = heads[h];
      for (let i = 0; i < 400; i++) {
        if (row[i] > out[i]) {
          out[i] = row[i];
          src[i] = 'H' + (h + 1);
        }
      }
    }
    $('subtitle').textContent = 'Layer ' + (l + 1) + ' peak attention across 4 heads from the outlined cell.';
    return { grid: out, source: src };
  }
  if (headVal === 'avg') {
    const out = new Float32Array(400);
    for (let h = 0; h < heads.length; h++) {
      const row = heads[h];
      for (let i = 0; i < 400; i++) out[i] += row[i] / heads.length;
    }
    $('subtitle').textContent = 'Layer ' + (l + 1) + ' average attention across 4 heads from the outlined cell.';
    return { grid: out, source: null };
  }
  const h = Number(headVal);
  $('subtitle').textContent = 'Layer ' + (l + 1) + ' · Head ' + (h + 1) + ' attention from the outlined cell.';
  return { grid: heads[h], source: null };
}
function render() {
  $('play').textContent = playing ? 'Ⅱ  Pause' : '▶  Play';
  $('play').disabled = !ready;
  $('step').disabled = !pred || sim.done;
  $('back').disabled = cursor === 0;
  $('history').max = snapshots.length - 1;
  $('history').value = cursor;
  $('stats').textContent = ready
    ? (agent.backend === 'webgpu' ? 'WebGPU' : 'JavaScript') +
      ' · ' +
      latency.toFixed(1) +
      ' ms · ' +
      wins +
      ' wins in ' +
      games +
      ' games'
    : '';
  $('state').textContent = sim.done
    ? sim.won
      ? 'Board filled'
      : 'Game over'
    : !ready
      ? 'Loading model'
      : playing
        ? 'Playing'
        : 'Paused';
  $('score').textContent = sim.score;
  $('move').textContent = sim.steps;
  $('follow').hidden = !pin;
  $('source').textContent = pin ? 'column ' + (pin.x + 1) + ', row ' + (pin.y + 1) : 'snake head';
  if (!pred) return;
  ({ grid, source: gridSource } = computeGrid());
  draw();
  const probsEl = $('probs');
  if (sim.done) {
    probsEl.innerHTML = '<strong>' + (sim.won ? 'Board filled' : 'Game over') + '</strong>';
  } else {
    const icons = ['↰', '↑', '↱'];
    const names = ['Turn left', 'Straight', 'Turn right'];
    probsEl.innerHTML = pred.probs
      .map(
        (p, a) =>
          '<span class="' +
          (a === pred.relAction ? 'best' : '') +
          '" title="' +
          names[a] +
          '">' +
          icons[a] +
          ' ' +
          Math.round(100 * p) +
          '%</span>',
      )
      .join('');
  }
}

// GPU inference reuses buffers. Coalesce input while a prediction is in flight.
async function refresh() {
  clearTimeout(timer);
  pred = null;
  if (!ready) {
    render();
    return;
  }
  if (busy) {
    pending = true;
    return;
  }
  busy = true;
  try {
    do {
      pending = false;
      const start = performance.now();
      const result = await agent.predict(sim.snake, sim.dir, sim.food, pin, sim.stepsSinceFood);
      latency = performance.now() - start;
      if (!pending) pred = result;
    } while (pending);
    render();
    schedule();
  } catch (error) {
    fail(error);
  } finally {
    busy = false;
  }
}
function schedule() {
  clearTimeout(timer);
  if (!playing || !pred) return;
  if (sim.done) timer = setTimeout(reset, sim.won ? 1600 : 600);
  else timer = setTimeout(step, Math.max(0, 1000 / Number($('speed').value) - latency));
}
function pause() {
  clearTimeout(timer);
  playing = false;
}
function jump(i) {
  if (i < 0 || i >= snapshots.length) return;
  cursor = i;
  sim.restore(snapshots[i]);
  refresh();
}
function step() {
  if (!pred || sim.done) return;
  if (cursor < snapshots.length - 1) return jump(cursor + 1);
  sim.stepAbsDir(pred.absDir);
  if (sim.done) {
    games++;
    if (sim.won) wins++;
  }
  snapshots.push(sim.snapshot());
  if (snapshots.length > MAX_HISTORY) snapshots.shift();
  cursor = snapshots.length - 1;
  refresh();
}
function toggle() {
  if (playing) pause();
  else {
    playing = true;
    schedule();
  }
  render();
}
$('play').onclick = toggle;
$('step').onclick = () => {
  pause();
  step();
};
$('back').onclick = () => {
  pause();
  jump(cursor - 1);
};
$('history').oninput = (e) => {
  pause();
  jump(Number(e.target.value));
};
$('speed').onchange = schedule;
document.addEventListener('keydown', (e) => {
  if (e.target.closest('input, select, summary, canvas') || e.metaKey || e.altKey || e.ctrlKey) return;
  const key = { ArrowLeft: 'back', ArrowRight: 'step', ' ': 'play', r: 'reset' }[e.key];
  if (!key || (e.key === ' ' && e.target.closest('button'))) return;
  e.preventDefault();
  $(key).click();
});
$('reset').onclick = reset;
$('layer').onchange = $('head').onchange = render;
$('follow').onclick = () => {
  pause();
  pin = null;
  refresh();
};
function cellAt(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(19, Math.floor((20 * (event.clientX - rect.left)) / rect.width))),
    y: Math.max(0, Math.min(19, Math.floor((20 * (event.clientY - rect.top)) / rect.height))),
  };
}
function isFood(cell) {
  return !!(sim.food && cell && cell.x === sim.food.x && cell.y === sim.food.y);
}
function isSnake(cell) {
  return sim.snake.some((s) => s.x === cell.x && s.y === cell.y);
}
function select(cell) {
  pause();
  pin = cell;
  refresh();
}
canvas.onpointerdown = (e) => {
  if (e.button !== 0 || sim.done) return;
  const cell = cellAt(e);
  if (!isFood(cell)) return;
  draggingFood = true;
  movedFood = false;
  pause();
  canvas.classList.add('grabbing');
  try {
    canvas.setPointerCapture?.(e.pointerId);
  } catch {}
  e.preventDefault();
  if (pred) draw();
};
canvas.onpointermove = (e) => {
  const cell = cellAt(e);
  if (draggingFood) {
    e.preventDefault();
    if (!isSnake(cell) && (!sim.food || cell.x !== sim.food.x || cell.y !== sim.food.y)) {
      movedFood = true;
      sim.food = cell;
      snapshots[cursor] = sim.snapshot();
      snapshots.length = cursor + 1;
      refresh();
    }
    return;
  }
  const prevFoodHover = hover && isFood(hover);
  hover = cell;
  const nowFoodHover = !sim.done && isFood(cell);
  canvas.classList.toggle('grab', nowFoodHover);
  if (pred && prevFoodHover !== nowFoodHover) draw();
  showTip();
};
function endFoodDrag() {
  if (!draggingFood) return;
  draggingFood = false;
  canvas.classList.remove('grabbing');
  suppressClick = movedFood;
  if (pred) draw();
  showTip();
}
canvas.onpointerup = canvas.onpointercancel = endFoodDrag;
canvas.onpointerleave = canvas.onblur = () => {
  const prevFoodHover = hover && isFood(hover);
  hover = null;
  canvas.classList.remove('grab');
  if (pred && prevFoodHover) draw();
  showTip();
};
canvas.onclick = (e) => {
  if (suppressClick) {
    suppressClick = false;
    return;
  }
  select(cellAt(e));
};
canvas.onkeydown = (e) => {
  const dir = ['ArrowUp', 'ArrowRight', 'ArrowDown', 'ArrowLeft'].indexOf(e.key);
  if (e.key === 'Escape') return select(null);
  if (e.key === 'Enter') return select(hover || pin || sim.snake[0]);
  if (dir < 0) return;
  e.preventDefault();
  const cell = hover || pin || sim.snake[0];
  const clamp = (v) => Math.max(0, Math.min(19, v));
  hover = { x: clamp(cell.x + DIRS[dir].x), y: clamp(cell.y + DIRS[dir].y) };
  showTip();
};
function fail(error) {
  pause();
  $('state').textContent = 'Model unavailable';
  $('play').disabled = true;
  console.error(error);
}
window.__snakeTransformerApp = {
  agent,
  sim,
  get running() {
    return playing;
  },
  set running(value) {
    if (playing !== value) toggle();
  },
  get stepping() {
    return busy;
  },
};
render();
const params = new URLSearchParams(location.search);
agent
  .load(params.get('weights') || './weights.bin', { preferWebGPU: params.get('backend') !== 'js' })
  .then(() => {
    ready = true;
    return refresh();
  })
  .catch(fail);
