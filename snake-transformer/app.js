const $ = (id) => document.getElementById(id);
const canvas = $('board'),
  ctx = canvas.getContext('2d'),
  tip = $('tip'),
  chartTip = $('chart-tip');
const index = (p) => p.y * 20 + p.x;
const cell = (i) => ({ x: i % 20, y: Math.floor(i / 20) });
const agent = new SnakeTransformerAgent(),
  sim = new SnakeSim();

let explain, // measured curves, the lap and one recorded game, from tools/measure.py
  pred, // the move for the board of pred.version, and the results of the board tests
  playing = true,
  ready = false,
  running = false,
  version = 0, // goes up with every new board; tests of older boards stop
  dragging = false,
  hover = null,
  frame = 0,
  due = 0, // when the next move is allowed
  wake = () => {}, // ends the loop's current wait
  wins = 0,
  games = 0,
  rate = { from: 0, moves: 0, shown: 0 }, // moves per second
  snapshots = [],
  cursor = 0;

// ---- what this move depends on -----------------------------------------------------------------

// Boards that differ from the real one in one place. Food first, then the cells nearest to the head.
//   food: the food in up to 8 other cells   empty cell: blocked   body cell: erased with 3 body cells on each side
function boardTests(real) {
  const { snake, dir, food } = sim,
    at = (p) => rotCoord(20, dir, p.y, p.x).reduce((r, c) => r * 20 + c),
    taken = new Set(snake.map(index)).add(index(food)),
    free = [];
  for (let i = 0; i < AREA; i++) if (!taken.has(i)) free.push(i);
  const edit = (f) => {
    const board = real.board.slice();
    f(board);
    return { ...real, board };
  };
  const cells = free.map((i) => ({ i, ...edit((b) => (b[at(cell(i))] = Math.max(2, snake.length >> 1))) }));
  for (let k = 2; k < snake.length; k++)
    cells.push({ i: index(snake[k]), ...edit((b) => snake.slice(Math.max(2, k - 3), k + 4).forEach((p) => (b[at(p)] = 0))) });
  const away = ({ i }) => Math.abs((i % 20) - snake[0].x) + Math.abs(Math.floor(i / 20) - snake[0].y);
  cells.sort((a, b) => away(a) - away(b));

  // The same cells each time for the same board.
  let seed = (sim.steps * 7919 + index(snake[0]) * 31 + 1) >>> 0;
  const foods = [];
  while (foods.length < 8 && free.length) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const [i] = free.splice(Math.floor((seed / 2 ** 32) * free.length), 1);
    foods.push({ i: index(food), food: true, ...edit((b) => ((b[at(food)] = 0), (b[at(cell(i))] = -1))) });
  }
  return [...foods, ...cells];
}
const leadOf = ({ logits }, a) => logits[a] - Math.max(...logits.filter((_, k) => k !== a));

const wait = (ms) => new Promise((done) => {
  wake = done;
  setTimeout(done, ms);
});
// The board changed.
function refresh() {
  version++;
  run();
}
// One loop does all the work. For each board it finds the move. Then, if the game plays, it makes the move;
// if the game is paused, it tests the board, a few cells at a time.
async function run() {
  wake();
  paint();
  if (!ready || running) return;
  running = true;
  const js = agent.backend !== 'webgpu',
    size = js ? 1 : MAX_BOARDS;
  try {
    for (;;) {
      if (sim.done) {
        if (!playing) break;
        const v = version;
        await wait(sim.won ? 2500 : 900);
        if (playing && v === version) reset();
      } else if (pred?.version !== version) {
        const v = version,
          real = agent.encodeBoard(sim.snake, sim.dir, sim.food, sim.stepsSinceFood),
          [move] = await agent.run([real]);
        if (js) await wait(0);
        if (v !== version) continue;
        const a = move.action;
        pred = { version, real, action: a, dir: (sim.dir + a + 3) % 4, lead: leadOf(move, a), tests: null, foods: 0, changed: 0, use: new Float32Array(AREA).fill(-1), done: 0, total: 1 };
      } else if (playing) {
        const now = performance.now();
        if (document.hidden || due - now > 1) {
          await wait(document.hidden ? 250 : due - now);
          continue;
        }
        due = Math.max(due + 1000 / Number($('speed').value), now - 50); // catch up after a short delay only
        rate.moves++;
        if (now - rate.from > 500) rate = { from: now, moves: 0, shown: (1000 * rate.moves) / (now - rate.from) };
        step();
      } else {
        const p = pred;
        if (!p.tests) {
          p.tests = boardTests(p.real);
          p.total = p.tests.length;
          p.foods = p.tests.filter((t) => t.food).length;
        }
        if (p.done >= p.total) break;
        const batch = p.tests.slice(p.done, p.done + size),
          out = await agent.run(batch);
        if (js) await wait(0);
        batch.forEach((t, k) => {
          // Share of the move's lead over the next best move that the change takes away. 1: another move wins.
          const lost = Math.max(0, Math.min(1, 1 - leadOf(out[k], p.action) / Math.max(p.lead, 1e-6)));
          if (t.food) {
            p.changed += out[k].action !== p.action;
            p.use[t.i] = Math.max(0, p.use[t.i]) + lost / p.foods;
          } else p.use[t.i] = lost;
        });
        p.done += batch.length;
        paint();
      }
    }
  } catch (error) {
    fail(error);
  } finally {
    running = false;
  }
  paint();
}

// ---- board -------------------------------------------------------------------------------------

const S = canvas.width / 20,
  INK = '#101724',
  HEAD = '#c4fa80';
const mid = (p) => [(p.x + 0.5) * S, (p.y + 0.5) * S];
function curveAt(values, length) {
  const x = explain.at.slice(1).map((v, i) => (v + explain.at[i]) / 2);
  let i = x.findIndex((v) => v >= length);
  if (i === 0) return values[0];
  if (i < 0) return values.at(-1);
  return values[i - 1] + ((values[i] - values[i - 1]) * (length - x[i - 1])) / (x[i] - x[i - 1]);
}
function chevron(p, d, size, width, color, c = ctx, unit = S) {
  c.save();
  c.translate((p.x + 0.5) * unit, (p.y + 0.5) * unit);
  c.rotate(((d - 1) * Math.PI) / 2);
  c.beginPath();
  c.moveTo(-0.5 * size, -0.75 * size);
  c.lineTo(0.5 * size, 0);
  c.lineTo(-0.5 * size, 0.75 * size);
  c.lineWidth = width;
  c.strokeStyle = color;
  c.stroke();
  c.restore();
}
function dot(p, r, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(...mid(p), S * r, 0, 7);
  ctx.fill();
}
function heat(v) {
  const stops = [[23, 32, 48], [42, 98, 210], [70, 223, 255]],
    x = 2 * v ** 0.7,
    k = Math.min(1, Math.floor(x));
  return `rgb(${stops[k].map((c, i) => Math.round(c + (stops[k + 1][i] - c) * (x - k)))})`;
}
// The map belongs to one board, so it shows only while the game is paused.
const shown = () => !playing && !sim.done && pred?.version === version;
function draw() {
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.fillStyle = INK;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < AREA; i++) {
    ctx.fillStyle = heat(shown() ? Math.max(0, pred.use[i]) : 0);
    ctx.fillRect((i % 20) * S + 1, Math.floor(i / 20) * S + 1, S - 2, S - 2);
  }
  const { snake, food } = sim,
    trace = () => {
      ctx.beginPath();
      snake.forEach((p, i) => (i ? ctx.lineTo(...mid(p)) : ctx.moveTo(...mid(p))));
      ctx.stroke();
    };
  ctx.strokeStyle = INK;
  ctx.lineWidth = S * 0.52;
  trace();
  ctx.strokeStyle = '#6fae7c';
  ctx.lineWidth = S * 0.36;
  trace();
  dot(snake[0], 0.38, HEAD);
  ctx.save();
  ctx.translate(...mid(snake[0]));
  ctx.rotate(((sim.dir - 1) * Math.PI) / 2);
  for (const side of [-1, 1]) {
    ctx.fillStyle = '#12201b';
    ctx.beginPath();
    ctx.arc(0.14 * S, side * 0.145 * S, 0.068 * S, 0, 7);
    ctx.fill();
  }
  ctx.restore();
  if (food) dot(food, 0.33, INK), dot(food, 0.28, '#ff7462');
  if (shown()) {
    const next = { x: snake[0].x + DIRS[pred.dir].x, y: snake[0].y + DIRS[pred.dir].y };
    chevron(next, pred.dir, S * 0.32, 15, INK);
    chevron(next, pred.dir, S * 0.32, 7, HEAD);
  }
  showTip();
}
function showTip() {
  const use = hover && shown() && !dragging ? pred.use[index(hover)] : -1;
  tip.hidden = use < 0;
  if (tip.hidden) return;
  const isBody = sim.snake.some((p) => near(p, hover, 0)),
    what = near(hover, sim.food, 0) ? 'Food elsewhere' : isBody ? 'Body erased here' : 'Cell blocked';
  tip.textContent = `${what}: ${use >= 1 ? 'another move' : use < 0.005 ? 'no effect' : `choice ${percent(use)} weaker`}`;
  tip.style.left = Math.max(23, Math.min(77, (hover.x + 0.5) * 5)) + '%';
  tip.style.top = (hover.y < 2 ? hover.y + 1.3 : hover.y - 1.2) * 5 + '%';
}

// ---- chart -------------------------------------------------------------------------------------

const C = { left: 50, right: 612, top: 14, bottom: 196 };
const cx = (length) => C.left + ((length - 3) / 394) * (C.right - C.left);
const cy = (share) => C.bottom - share * (C.bottom - C.top);
const percent = (v) => Math.round(100 * v) + '%';
function buildChart() {
  const x = explain.at.slice(1).map((v, i) => (v + explain.at[i]) / 2);
  const line = (v) => v.map((y, i) => (i ? 'L' : 'M') + cx(x[i]).toFixed(1) + ' ' + cy(y).toFixed(1)).join('');
  let svg = '';
  for (const v of [0, 0.5, 1])
    svg += `<line class="grid" x1="${C.left}" x2="${C.right}" y1="${cy(v)}" y2="${cy(v)}"/><text x="${C.left - 8}" y="${cy(v) + 4}" text-anchor="end">${percent(v)}</text>`;
  for (const v of [3, 100, 200, 300, 397]) svg += `<text x="${cx(v)}" y="${C.bottom + 17}" text-anchor="middle">${v}</text>`;
  svg += `<text x="${(C.left + C.right) / 2}" y="${C.bottom + 32}" text-anchor="middle">Snake length in cells</text>`;
  for (const [key, name, values, dy] of [
    ['lap', 'Move follows the lap', explain.follow, 26],
    ['food', 'Moving the food changes the move', explain.food, -36],
  ])
    svg += `<path class="${key}" d="${line(values)}"/><text class="name" x="${C.right - 14}" y="${cy(values.at(-1)) + dy}" text-anchor="end"><tspan class="${key}">● </tspan>${name}</text>`;
  svg += `<line id="hover" class="cursor" y1="${C.top}" y2="${C.bottom}" visibility="hidden"/><g id="now"><line y1="${C.top}" y2="${C.bottom}"/><circle r="6" cy="${C.bottom}"/></g>`;
  $('chart').innerHTML = svg;

  const lap = $('lap').getContext('2d');
  lap.lineCap = lap.lineJoin = 'round';
  explain.lap.forEach(([d, share], i) => {
    lap.globalAlpha = 0.12 + 0.88 * Math.max(0, (share - 0.35) / 0.65);
    chevron(cell(i), d, 7, 2.5, '#4b8df0', lap, 30);
  });
}
function chartLength(e) {
  const r = $('chart').getBoundingClientRect(),
    x = ((e.clientX - r.left) / r.width) * 630;
  return Math.round(3 + 394 * Math.max(0, Math.min(1, (x - C.left) / (C.right - C.left))));
}

// A board from one recorded game, the first time the snake has this length.
function jump(length) {
  const { path, grow, dir } = explain.recorded,
    grown = Math.min(length, 397) - 3,
    t = grown ? grow[grown - 1] + 1 : 2;
  sim.restore({
    dir: dir[t - 1],
    snake: Array.from({ length: grown + 3 }, (_, i) => cell(path[t - i])),
    food: cell(path[grow[grown] + 1]),
    score: grown,
    steps: t,
    stepsSinceFood: grown ? 0 : t,
    done: false,
    won: false,
    reason: null,
  });
  begin();
}

// ---- page --------------------------------------------------------------------------------------

function begin() {
  snapshots = [sim.snapshot()];
  cursor = 0;
  refresh();
}
function reset() {
  sim.reset();
  begin();
}
// Draw at most once per screen frame: the game can make many moves in one.
function paint() {
  frame ||= requestAnimationFrame(render);
}
function render() {
  cancelAnimationFrame(frame);
  frame = 0;
  $('play').textContent = playing ? 'Ⅱ  Pause' : '▶  Play';
  $('play').disabled = !ready;
  $('step').disabled = !pred || sim.done;
  $('back').disabled = cursor === 0;
  $('score').textContent = sim.score;
  $('state').textContent = !ready ? 'Loading model' : sim.done ? (sim.won ? 'Board filled' : 'Game over') : playing ? 'Playing' : 'Paused';
  draw();
  if (!explain || !pred) return;
  const { foods, changed, done, total, tests } = pred,
    tested = tests && done >= foods,
    paused = !playing && !sim.done;
  $('scale').style.visibility = paused ? '' : 'hidden';
  $('verdict').textContent = sim.done
    ? sim.won
      ? 'It filled the board.'
      : 'Game over.'
    : playing
      ? 'Pause to see what it uses.'
      : !tested
        ? 'Testing the food…'
        : !foods
          ? 'There is no other cell for the food.'
          : changed >= foods / 2
            ? 'The food decides this move.'
            : changed
              ? 'The food has some effect on this move.'
              : 'The food does not matter for this move.';
  $('test').textContent =
    playing && !sim.done
      ? rate.shown ? `${rate.shown.toFixed(0)} moves per second` : ''
      : paused && tested && foods ? `Moving the food changes it in ${changed} of ${foods} tests.` : '';
  $('tested').textContent = done === total ? 'Whole board tested' : `Tested ${percent(done / total)}`;
  $('now').setAttribute('transform', `translate(${cx(sim.snake.length)} 0)`);
  $('chart').setAttribute('aria-valuenow', sim.snake.length);
  $('stats').textContent = `This session: ${wins} full boards in ${games} games. The network runs with ${agent.backend === 'webgpu' ? 'WebGPU' : 'JavaScript'}.`;
}
function setPlaying(on) {
  playing = on;
  due = 0;
  rate = { from: performance.now(), moves: 0, shown: 0 };
  run();
}
const pause = () => setPlaying(false);
function show(i) {
  if (i < 0 || i >= snapshots.length) return;
  cursor = i;
  sim.restore(snapshots[i]);
  refresh();
}
function step() {
  if (pred?.version !== version || sim.done) return;
  if (cursor < snapshots.length - 1) return show(cursor + 1);
  sim.stepAbsDir(pred.dir);
  if (sim.done) {
    games++;
    if (sim.won) wins++;
  }
  snapshots.push(sim.snapshot());
  if (snapshots.length > MAX_HISTORY) snapshots.shift();
  cursor = snapshots.length - 1;
  refresh();
}
$('play').onclick = () => setPlaying(!playing);
$('step').onclick = () => {
  pause();
  step();
};
$('back').onclick = () => {
  pause();
  show(cursor - 1);
};
$('reset').onclick = reset;
$('speed').onchange = () => setPlaying(playing);
document.addEventListener('keydown', (e) => {
  if (e.target.closest('select, summary, #chart') || e.metaKey || e.altKey || e.ctrlKey) return;
  const id = { ArrowLeft: 'back', ArrowRight: 'step', ' ': 'play', r: 'reset' }[e.key];
  if (!id || (e.key === ' ' && e.target.closest('button'))) return;
  e.preventDefault();
  $(id).click();
});

// Drag the food.
function cellAt(e) {
  const r = canvas.getBoundingClientRect(),
    at = (v, size) => Math.max(0, Math.min(19, Math.floor((20 * v) / size)));
  return { x: at(e.clientX - r.left, r.width), y: at(e.clientY - r.top, r.height) };
}
const near = (a, b, d) => !!a && !!b && Math.abs(a.x - b.x) <= d && Math.abs(a.y - b.y) <= d;
canvas.onpointerdown = (e) => {
  if (e.button !== 0 || sim.done || !ready || !near(cellAt(e), sim.food, e.pointerType === 'touch' ? 1 : 0)) return;
  dragging = true;
  pause();
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  const p = cellAt(e);
  canvas.style.cursor = dragging ? 'grabbing' : near(p, sim.food, 0) ? 'grab' : '';
  hover = p;
  if (!dragging) return showTip();
  if (near(p, sim.food, 0) || sim.snake.some((s) => near(s, p, 0))) return;
  sim.food = p;
  snapshots[cursor] = sim.snapshot();
  snapshots.length = cursor + 1;
  refresh();
};
canvas.onpointerup = canvas.onpointercancel = () => {
  dragging = false;
  canvas.style.cursor = '';
};
canvas.onpointerleave = () => {
  hover = null;
  showTip();
};
// On touch screens, keep the page still only while the finger is on the food.
canvas.addEventListener('touchstart', (e) => dragging && e.preventDefault(), { passive: false });
canvas.addEventListener('touchmove', (e) => dragging && e.preventDefault(), { passive: false });

$('chart').onpointermove = (e) => {
  if (!explain) return;
  const length = chartLength(e),
    x = cx(length);
  $('hover').setAttribute('x1', x);
  $('hover').setAttribute('x2', x);
  $('hover').setAttribute('visibility', 'visible');
  chartTip.hidden = false;
  chartTip.innerHTML = `<b>${length} cells</b><br>Follows the lap ${percent(curveAt(explain.follow, length))}<br>Food changes it ${percent(curveAt(explain.food, length))}`;
  chartTip.style.left = Math.max(14, Math.min(78, (x / 630) * 100)) + '%';
};
$('chart').onpointerleave = () => {
  chartTip.hidden = true;
  $('hover')?.setAttribute('visibility', 'hidden');
};
$('chart').onclick = (e) => ready && jump(chartLength(e));
$('chart').onkeydown = (e) => {
  const by = { ArrowRight: 10, ArrowUp: 10, ArrowLeft: -10, ArrowDown: -10, PageUp: 50, PageDown: -50 }[e.key];
  if (!by || !ready) return;
  e.preventDefault();
  jump(Math.max(3, Math.min(397, sim.snake.length + by)));
};

function fail(error) {
  pause();
  ready = false;
  render();
  $('state').textContent = 'Model unavailable';
  console.error(error);
}
function unpack(data) {
  const step = [-20, 1, 20, -1],
    { start, moves, grow } = data.game,
    path = [start],
    dir = Array.from(moves, Number);
  for (const d of dir) path.push(path.at(-1) + step[d]);
  return { ...data, recorded: { path, grow, dir } };
}
window.snakeTransformer = { agent, sim, jump, get pred() { return pred; } };
render();
const params = new URLSearchParams(location.search);
Promise.all([
  agent.load('./weights.bin', { preferWebGPU: params.get('backend') !== 'js' }),
  fetch('data/explain.json').then((r) => r.json()),
])
  .then(([, data]) => {
    explain = unpack(data);
    buildChart();
    ready = true;
    begin();
  })
  .catch(fail);
