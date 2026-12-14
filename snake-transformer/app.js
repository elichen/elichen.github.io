/**
 * Snake Transformer interactive workbench:
 * - Exact SnakeEnv rules matching perfect_snake/snake_env.py
 * - Step-by-step forward/backward history scrubber (up to 240 moves)
 * - Live 400-cell thermal attention heatmap + luminous attention rays to top focal cells
 * - Real-time semantic breakdown of what the AI is looking at (Food, Near Body, Far Body, Open)
 * - Dynamically adapts to any n_layers x n_heads config (e.g. 3x96x3 or 4x128x4)
 */

const GRID_N = 20;
const AREA = GRID_N * GRID_N;
const MAX_HISTORY = 240;
const DIRS = [
    { x: 0, y: -1 }, // 0: up
    { x: 1, y: 0 },  // 1: right
    { x: 0, y: 1 },  // 2: down
    { x: -1, y: 0 }, // 3: left
];

class SnakeSim {
    constructor(n = GRID_N) {
        this.n = n;
        this.area = n * n;
        this.reset();
    }

    reset() {
        this.dir = Math.floor(Math.random() * 4);
        const d = DIRS[this.dir];
        const center = Math.floor(this.n / 2);
        this.snake = [];
        for (let i = 0; i < 3; i++) {
            const x = Math.max(0, Math.min(this.n - 1, center - i * d.x));
            const y = Math.max(0, Math.min(this.n - 1, center - i * d.y));
            this.snake.push({ x, y });
        }
        this.food = this._placeFood();
        this.score = 0;
        this.steps = 0;
        this.stepsSinceFood = 0;
        this.done = false;
        this.won = false;
        this.reason = null;
    }

    snapshot() {
        return {
            dir: this.dir,
            snake: this.snake.map((s) => ({ x: s.x, y: s.y })),
            food: this.food ? { x: this.food.x, y: this.food.y } : null,
            score: this.score,
            steps: this.steps,
            stepsSinceFood: this.stepsSinceFood,
            done: this.done,
            won: this.won,
            reason: this.reason,
        };
    }

    restore(snap) {
        this.dir = snap.dir;
        this.snake = snap.snake.map((s) => ({ x: s.x, y: s.y }));
        this.food = snap.food ? { x: snap.food.x, y: snap.food.y } : null;
        this.score = snap.score;
        this.steps = snap.steps;
        this.stepsSinceFood = snap.stepsSinceFood;
        this.done = snap.done;
        this.won = snap.won;
        this.reason = snap.reason;
    }

    _placeFood() {
        const occ = new Uint8Array(this.area);
        for (const s of this.snake) occ[s.y * this.n + s.x] = 1;
        const empty = [];
        for (let i = 0; i < this.area; i++) if (!occ[i]) empty.push(i);
        if (empty.length === 0) return null;
        const pick = empty[Math.floor(Math.random() * empty.length)];
        return { x: pick % this.n, y: (pick / this.n) | 0 };
    }

    maxNoFood() {
        return Math.max(80 + 4 * this.snake.length, 2 * this.area);
    }

    stepAbsDir(newDir) {
        if (this.done) return;
        this.dir = newDir;
        this.steps++;
        const d = DIRS[newDir];
        const nx = this.snake[0].x + d.x;
        const ny = this.snake[0].y + d.y;

        if (nx < 0 || nx >= this.n || ny < 0 || ny >= this.n) {
            this.done = true;
            this.reason = 'wall';
            return;
        }

        const eating = !!(this.food && nx === this.food.x && ny === this.food.y);
        for (let i = 0; i < this.snake.length; i++) {
            const seg = this.snake[i];
            if (seg.x === nx && seg.y === ny) {
                if (i === this.snake.length - 1 && !eating) continue;
                this.done = true;
                this.reason = 'self';
                return;
            }
        }

        this.snake.unshift({ x: nx, y: ny });
        if (eating) {
            this.score++;
            this.stepsSinceFood = 0;
            if (this.snake.length >= this.area) {
                this.done = true;
                this.won = true;
                this.reason = 'win';
                this.food = null;
                return;
            }
            this.food = this._placeFood();
        } else {
            this.snake.pop();
            this.stepsSinceFood++;
            if (this.stepsSinceFood > this.maxNoFood()) {
                this.done = true;
                this.reason = 'stall';
            }
        }
    }
}

const ATTN_STOPS = [
    [0.00, 19, 72, 86],
    [0.38, 45, 133, 133],
    [0.75, 232, 170, 67],
    [1.00, 255, 240, 172],
];

function attnColorRGBA(v) {
    const t = Math.max(0, Math.min(1, v));
    let i = 0;
    while (i < ATTN_STOPS.length - 2 && t > ATTN_STOPS[i + 1][0]) i++;
    const a = ATTN_STOPS[i];
    const b = ATTN_STOPS[i + 1];
    const u = (t - a[0]) / (b[0] - a[0]);
    const ch = (k) => Math.round(a[k] + (b[k] - a[k]) * u);
    return [ch(1), ch(2), ch(3), 0.94 * Math.pow(t, 0.78)];
}

const RANK_COLORS = Array.from({ length: AREA }, (_, i) => {
    const t = i / (AREA - 1);
    const tail = [52, 191, 195];
    const mid = [113, 228, 165];
    const head = [225, 250, 121];
    const a = t < 0.5 ? tail : mid;
    const b = t < 0.5 ? mid : head;
    const u = t < 0.5 ? 2 * t : 2 * t - 1;
    const rgb = a.map((v, k) => Math.round(v + (b[k] - v) * u));
    return `rgb(${rgb.join(',')})`;
});

class App {
    constructor() {
        this.canvas = document.getElementById('boardCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.miniCanvases = [];
        this.sim = new SnakeSim(GRID_N);
        this.agent = new SnakeTransformerAgent();

        this.running = true;
        this.stepping = false;
        this.targetHz = 24;
        this.showAttention = true;
        this.showRays = true;
        this.showRank = true;
        this.selectedLayer = 3;
        this.selectedHead = -1; // -1 = avg
        this.pinnedCell = null; // null = follow head
        this.hoverCell = null;

        // History for step-back & scrubbing
        this.history = [];
        this.historyCursor = -1;

        this.episodesFinished = 0;
        this.wins = 0;
        this.lastPred = null;
        this.emaLatencyMs = 0;
        this.lastTickAt = 0;
        this.restartTimer = null;

        this._bindUI();
    }

    _buildLayerHeadControls() {
        const L = this.agent.cfg.n_layers;
        const H = this.agent.cfg.n_heads;
        this.selectedLayer = L - 1;
        this.selectedHead = -1;

        const layerTabs = document.getElementById('layerTabs');
        layerTabs.innerHTML = '';
        for (let l = 0; l < L; l++) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.dataset.layer = String(l);
            btn.textContent = `L${l + 1}`;
            if (l === this.selectedLayer) btn.classList.add('active');
            layerTabs.appendChild(btn);
        }

        const headTabs = document.getElementById('headTabs');
        headTabs.innerHTML = '';
        const avgBtn = document.createElement('button');
        avgBtn.type = 'button';
        avgBtn.dataset.head = '-1';
        avgBtn.textContent = 'Avg';
        avgBtn.classList.add('active');
        headTabs.appendChild(avgBtn);
        for (let h = 0; h < H; h++) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.dataset.head = String(h);
            btn.textContent = `H${h + 1}`;
            headTabs.appendChild(btn);
        }

        const grid = document.getElementById('miniHeadsGrid');
        grid.innerHTML = '';
        grid.classList.toggle('cols-4', H >= 4);
        this.miniCanvases = [];
        for (let h = 0; h < H; h++) {
            const card = document.createElement('button');
            card.type = 'button';
            card.className = 'mini-head-card';
            card.dataset.head = String(h);
            const cv = document.createElement('canvas');
            cv.width = 100;
            cv.height = 100;
            const sp = document.createElement('span');
            sp.textContent = `H${h + 1}`;
            card.appendChild(cv);
            card.appendChild(sp);
            card.addEventListener('click', () => {
                this.selectedHead = (this.selectedHead === h) ? -1 : h;
                this._syncHeadSelection();
                this._updateFocusSummary();
                this._render();
            });
            grid.appendChild(card);
            this.miniCanvases.push(cv);
        }
    }

    _bindUI() {
        const btnPlay = document.getElementById('btnPlayPause');
        btnPlay.addEventListener('click', () => {
            this.running = !this.running;
            btnPlay.textContent = this.running ? 'Pause' : 'Resume';
            // If resuming from a scrubbed past frame, truncate future history from cursor
            if (this.running && this.historyCursor < this.history.length - 1) {
                this.history = this.history.slice(0, this.historyCursor + 1);
                this._syncScrubber();
            }
        });

        document.getElementById('btnBack').addEventListener('click', () => {
            this._pause();
            this._stepBack();
        });

        document.getElementById('btnStep').addEventListener('click', () => {
            this._pause();
            this._stepForwardOrLive();
        });

        document.getElementById('btnReset').addEventListener('click', () => {
            this._resetEpisode();
        });

        document.getElementById('historyScrubber').addEventListener('input', (e) => {
            this._pause();
            const idx = Number(e.target.value);
            this._jumpToHistory(idx);
        });

        document.getElementById('speedSelect').addEventListener('change', (e) => {
            this.targetHz = Number(e.target.value);
        });

        document.getElementById('chkAttention').addEventListener('change', (e) => {
            this.showAttention = e.target.checked;
            this._render();
        });

        document.getElementById('chkRays').addEventListener('change', (e) => {
            this.showRays = e.target.checked;
            this._render();
        });

        const chkRank = document.getElementById('chkRank');
        if (chkRank) {
            chkRank.addEventListener('change', (e) => {
                this.showRank = e.target.checked;
                this._render();
            });
        }

        document.getElementById('layerTabs').addEventListener('click', (e) => {
            const btn = e.target.closest('button[data-layer]');
            if (!btn) return;
            this.selectedLayer = Number(btn.dataset.layer);
            document.querySelectorAll('#layerTabs button').forEach((b) => b.classList.toggle('active', b === btn));
            this._updateFocusSummary();
            this._render();
        });

        document.getElementById('headTabs').addEventListener('click', (e) => {
            const btn = e.target.closest('button[data-head]');
            if (!btn) return;
            this.selectedHead = Number(btn.dataset.head);
            this._syncHeadSelection();
            this._updateFocusSummary();
            this._render();
        });

        document.getElementById('btnFollowHead').addEventListener('click', () => {
            this.pinnedCell = null;
            this._updateQueryLabel();
            this._refreshPredictionOnly();
        });

        const cellFromEvent = (ev) => {
            const rect = this.canvas.getBoundingClientRect();
            const x = Math.floor(((ev.clientX - rect.left) / rect.width) * GRID_N);
            const y = Math.floor(((ev.clientY - rect.top) / rect.height) * GRID_N);
            if (x < 0 || x >= GRID_N || y < 0 || y >= GRID_N) return null;
            return { x, y };
        };

        this.canvas.addEventListener('click', (ev) => {
            const cell = cellFromEvent(ev);
            if (!cell) return;
            this.pinnedCell = cell;
            this._updateQueryLabel();
            this._refreshPredictionOnly();
        });

        this.canvas.addEventListener('mousemove', (ev) => {
            const cell = cellFromEvent(ev);
            const changed = (!cell !== !this.hoverCell) || (cell && this.hoverCell && (cell.x !== this.hoverCell.x || cell.y !== this.hoverCell.y));
            if (changed) {
                this.hoverCell = cell;
                if (!this.running && !this.pinnedCell) {
                    this._updateQueryLabel();
                    this._refreshPredictionOnly();
                }
            }
        });

        this.canvas.addEventListener('mouseleave', () => {
            if (this.hoverCell) {
                this.hoverCell = null;
                if (!this.running && !this.pinnedCell) {
                    this._updateQueryLabel();
                    this._refreshPredictionOnly();
                }
            }
        });

        window.addEventListener('keydown', (ev) => {
            if (ev.code === 'Space') {
                ev.preventDefault();
                btnPlay.click();
            } else if (ev.code === 'ArrowRight') {
                ev.preventDefault();
                this._pause();
                this._stepForwardOrLive();
            } else if (ev.code === 'ArrowLeft') {
                ev.preventDefault();
                this._pause();
                this._stepBack();
            } else if (ev.key === 'r' || ev.key === 'R') {
                this._resetEpisode();
            }
        });
    }

    _pause() {
        this.running = false;
        document.getElementById('btnPlayPause').textContent = 'Resume';
    }

    _syncHeadSelection() {
        document.querySelectorAll('#headTabs button').forEach((b) => {
            b.classList.toggle('active', Number(b.dataset.head) === this.selectedHead);
        });
        document.querySelectorAll('.mini-head-card').forEach((c) => {
            c.classList.toggle('selected', Number(c.dataset.head) === this.selectedHead);
        });
    }

    _activeQueryCell() {
        return this.pinnedCell || (!this.running ? this.hoverCell : null);
    }

    _updateQueryLabel() {
        const lbl = document.getElementById('queryLabel');
        const btn = document.getElementById('btnFollowHead');
        const q = this._activeQueryCell();
        if (this.pinnedCell) {
            lbl.innerHTML = `Query &middot; <strong>Pinned (${q.x}, ${q.y})</strong>`;
            btn.classList.remove('hidden');
        } else if (q) {
            lbl.innerHTML = `Query &middot; <strong>Hover (${q.x}, ${q.y})</strong>`;
            btn.classList.add('hidden');
        } else {
            lbl.innerHTML = 'Query &middot; <strong>Snake head</strong>';
            btn.classList.add('hidden');
        }
    }

    _pushHistory() {
        if (this.historyCursor < this.history.length - 1) {
            this.history = this.history.slice(0, this.historyCursor + 1);
        }
        this.history.push(this.sim.snapshot());
        if (this.history.length > MAX_HISTORY) {
            this.history.shift();
        }
        this.historyCursor = this.history.length - 1;
        this._syncScrubber();
    }

    _syncScrubber() {
        const sc = document.getElementById('historyScrubber');
        const maxIdx = Math.max(0, this.history.length - 1);
        sc.max = String(maxIdx);
        sc.value = String(Math.max(0, this.historyCursor));
        document.getElementById('scrubberLabel').textContent = `Move ${this.sim.steps}`;
        document.getElementById('btnBack').disabled = this.historyCursor <= 0;
    }

    _stepBack() {
        if (this.historyCursor > 0) {
            this._jumpToHistory(this.historyCursor - 1);
        }
    }

    _stepForwardOrLive() {
        if (this.historyCursor < this.history.length - 1) {
            this._jumpToHistory(this.historyCursor + 1);
        } else {
            this._stepOnce();
        }
    }

    _jumpToHistory(idx) {
        if (idx < 0 || idx >= this.history.length) return;
        this.historyCursor = idx;
        this.sim.restore(this.history[idx]);
        this._syncScrubber();
        this._refreshPredictionOnly();
    }

    async init() {
        const params = new URLSearchParams(window.location.search);
        const weightsUrl = params.get('weights') || './weights.bin';
        const preferWebGPU = params.get('backend') !== 'js';

        try {
            await this.agent.load(weightsUrl, { preferWebGPU });
            this._buildLayerHeadControls();

            const cfg = this.agent.cfg;
            const archStr = `${cfg.n_layers}×${cfg.d_model}×${cfg.n_heads}`;
            const badge = document.getElementById('backendBadge');
            badge.textContent = `${this.agent.backend === 'webgpu' ? 'WebGPU' : 'JS Float32'} · ${archStr} RoPE`;
            if (this.agent.backend === 'webgpu') badge.classList.add('gpu');
            document.getElementById('loadingOverlay').classList.add('hidden');

            this.history = [this.sim.snapshot()];
            this.historyCursor = 0;
            this._syncScrubber();
            await this._refreshPredictionOnly();
            this._loop(performance.now());
        } catch (err) {
            console.error(err);
            document.getElementById('loadingTitle').textContent = 'Weights not loaded yet';
            document.getElementById('loadingSub').textContent = err.message;
        }
    }

    _resetEpisode() {
        if (this.restartTimer) {
            clearTimeout(this.restartTimer);
            this.restartTimer = null;
        }
        this.sim.reset();
        this.history = [this.sim.snapshot()];
        this.historyCursor = 0;
        this._syncScrubber();
        this._refreshPredictionOnly();
    }

    async _refreshPredictionOnly() {
        if (!this.agent.weights || this.stepping) return;
        this.stepping = true;
        try {
            const t0 = performance.now();
            this.lastPred = await this.agent.predict(
                this.sim.snake,
                this.sim.dir,
                this.sim.food,
                this._activeQueryCell(),
                this.sim.stepsSinceFood,
            );
            const dt = performance.now() - t0;
            this.emaLatencyMs = this.emaLatencyMs ? (0.85 * this.emaLatencyMs + 0.15 * dt) : dt;
            this._updateHUD();
            this._updateFocusSummary();
            this._render();
        } finally {
            this.stepping = false;
        }
    }

    async _stepOnce() {
        if (!this.agent.weights || this.stepping) return;
        if (this.sim.done) {
            this._resetEpisode();
            return;
        }
        this.stepping = true;
        try {
            let movePred = this.lastPred;
            if (!movePred) {
                movePred = await this.agent.predict(
                    this.sim.snake,
                    this.sim.dir,
                    this.sim.food,
                    this._activeQueryCell(),
                    this.sim.stepsSinceFood,
                );
            }

            this.sim.stepAbsDir(movePred.absDir);
            this._pushHistory();

            if (this.sim.done) {
                this.episodesFinished++;
                if (this.sim.won) this.wins++;
                if (this.running) {
                    const pauseMs = this.sim.won ? 1600 : 400;
                    this.restartTimer = setTimeout(() => {
                        this.restartTimer = null;
                        this._resetEpisode();
                    }, pauseMs);
                }
            } else {
                const t0 = performance.now();
                this.lastPred = await this.agent.predict(
                    this.sim.snake,
                    this.sim.dir,
                    this.sim.food,
                    this._activeQueryCell(),
                    this.sim.stepsSinceFood,
                );
                const dt = performance.now() - t0;
                this.emaLatencyMs = this.emaLatencyMs ? (0.85 * this.emaLatencyMs + 0.15 * dt) : dt;
            }
            this._updateHUD();
            this._updateFocusSummary();
            this._render();
        } finally {
            this.stepping = false;
        }
    }

    _loop(now) {
        requestAnimationFrame((t) => this._loop(t));
        if (!this.running || this.stepping || this.restartTimer) return;
        const interval = 1000 / Math.max(1, this.targetHz);
        if (now - this.lastTickAt >= interval) {
            this.lastTickAt = now;
            this._stepOnce();
        }
    }

    _updateHUD() {
        document.getElementById('statScore').textContent = String(this.sim.score);
        document.getElementById('statFill').textContent = `${((this.sim.snake.length / AREA) * 100).toFixed(1)}%`;
        document.getElementById('statSpf').textContent = this.sim.score > 0
            ? (this.sim.steps / this.sim.score).toFixed(1)
            : '—';
        document.getElementById('statWins').textContent = `${this.wins} / ${this.episodesFinished}`;
        document.getElementById('latencyReadout').textContent = `${this.emaLatencyMs.toFixed(1)} ms`;

        if (this.lastPred) {
            for (let a = 0; a < 3; a++) {
                const pct = Math.round(this.lastPred.probs[a] * 100);
                document.getElementById(`actBar${a}`).style.width = `${pct}%`;
                document.getElementById(`actPct${a}`).textContent = `${pct}%`;
                document.getElementById(`actRow${a}`).classList.toggle('chosen', a === this.lastPred.relAction);
            }
        }
    }

    _activeAttentionGrid() {
        if (!this.lastPred) return null;
        const layerHeads = this.lastPred.attention[this.selectedLayer];
        if (!layerHeads) return null;
        if (this.selectedHead >= 0) return layerHeads[this.selectedHead];
        const avg = new Float32Array(AREA);
        const H = layerHeads.length;
        for (let h = 0; h < H; h++) {
            const arr = layerHeads[h];
            for (let i = 0; i < AREA; i++) avg[i] += arr[i];
        }
        for (let i = 0; i < AREA; i++) avg[i] /= H;
        return avg;
    }

    _classifyCell(x, y, bodySet, head, tail, food) {
        if (food && x === food.x && y === food.y) return 'Food';
        if (x === head.x && y === head.y) return 'Head';
        if (x === tail.x && y === tail.y) return 'Tail tip';
        const idx = y * GRID_N + x;
        if (bodySet[idx]) {
            const dist = Math.abs(x - head.x) + Math.abs(y - head.y);
            return dist <= 3 ? 'Near body' : 'Body';
        }
        if (x === 0 || x === GRID_N - 1 || y === 0 || y === GRID_N - 1) return 'Wall edge';
        return 'Open cell';
    }

    _updateFocusSummary() {
        const grid = this._activeAttentionGrid();
        if (!grid) return;
        const head = this.sim.snake[0];
        const tail = this.sim.snake[this.sim.snake.length - 1];
        const food = this.sim.food;
        const bodySet = new Uint8Array(AREA);
        for (let i = 1; i < this.sim.snake.length; i++) {
            bodySet[this.sim.snake[i].y * GRID_N + this.sim.snake[i].x] = 1;
        }

        let mFood = 0, mNear = 0, mBody = 0, mTail = 0, mOpen = 0, mSelf = 0;
        const top = [];
        for (let i = 0; i < AREA; i++) {
            const w = grid[i];
            const x = i % GRID_N, y = (i / GRID_N) | 0;
            if (food && x === food.x && y === food.y) {
                mFood += w;
            } else if (x === head.x && y === head.y) {
                mSelf += w;
            } else if (x === tail.x && y === tail.y) {
                mTail += w;
            } else if (bodySet[i]) {
                const dist = Math.abs(x - head.x) + Math.abs(y - head.y);
                if (dist <= 3) mNear += w;
                else mBody += w;
            } else {
                mOpen += w;
            }
            if (top.length < 4 || w > top[top.length - 1].w) {
                top.push({ x, y, w });
                top.sort((a, b) => b.w - a.w);
                if (top.length > 4) top.pop();
            }
        }

        const pct = (v) => `${(v * 100).toFixed(1)}%`;
        document.getElementById('fbFood').style.width = `${mFood * 100}%`;
        document.getElementById('fbNear').style.width = `${mNear * 100}%`;
        document.getElementById('fbBody').style.width = `${mBody * 100}%`;
        document.getElementById('fbTail').style.width = `${mTail * 100}%`;
        document.getElementById('fbOpen').style.width = `${mOpen * 100}%`;
        document.getElementById('fbSelf').style.width = `${mSelf * 100}%`;

        document.getElementById('pctFood').textContent = pct(mFood);
        document.getElementById('pctNear').textContent = pct(mNear);
        document.getElementById('pctBody').textContent = pct(mBody);
        document.getElementById('pctTail').textContent = pct(mTail);
        document.getElementById('pctSelf').textContent = pct(mSelf);
        document.getElementById('pctOpen').textContent = pct(mOpen);

        const el = document.getElementById('topTargets');
        el.innerHTML = top.slice(0, 3).map((t, k) => {
            const kind = this._classifyCell(t.x, t.y, bodySet, head, tail, food);
            const num = String(k + 1).padStart(2, '0');
            return `<div class="target-row"><span class="target-tag"><strong>${num}</strong>${kind} (${t.x}, ${t.y})</span><span class="target-weight">${(t.w * 100).toFixed(1)}%</span></div>`;
        }).join('');
    }

    _render() {
        const ctx = this.ctx;
        const W = this.canvas.width;
        const ts = W / GRID_N;

        ctx.fillStyle = '#081E25';
        ctx.fillRect(0, 0, W, W);

        const grid = this.lastPred ? this._activeAttentionGrid() : null;

        // 1. Attention thermal heatmap (continuous 4-stop petroleum -> amber -> cream)
        if (this.showAttention && grid) {
            let maxV = 1e-6;
            for (let i = 0; i < AREA; i++) if (grid[i] > maxV) maxV = grid[i];
            for (let r = 0; r < GRID_N; r++) {
                for (let c = 0; c < GRID_N; c++) {
                    const v = grid[r * GRID_N + c];
                    if (v <= 0) continue;
                    const norm = Math.sqrt(v / maxV);
                    const [cr, cg, cb, alpha] = attnColorRGBA(norm);
                    ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(3)})`;
                    ctx.fillRect(c * ts + 0.5, r * ts + 0.5, ts - 1, ts - 1);
                }
            }
        }

        // 2. Coordinate grid
        for (let i = 0; i <= GRID_N; i++) {
            const major = i % 5 === 0;
            ctx.strokeStyle = major ? '#24474D' : '#16343B';
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(i * ts, 0); ctx.lineTo(i * ts, W); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(0, i * ts); ctx.lineTo(W, i * ts); ctx.stroke();
        }

        // 3. Coral food beacon
        if (this.sim.food) {
            const fx = this.sim.food.x * ts + ts / 2;
            const fy = this.sim.food.y * ts + ts / 2;
            const glow = ctx.createRadialGradient(fx, fy, 0, fx, fy, ts * 0.85);
            glow.addColorStop(0, 'rgba(255, 121, 93, 0.48)');
            glow.addColorStop(1, 'rgba(255, 121, 93, 0)');
            ctx.fillStyle = glow;
            ctx.fillRect(fx - ts, fy - ts, ts * 2, ts * 2);

            ctx.strokeStyle = 'rgba(255, 150, 119, 0.75)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(fx, fy, ts * 0.43, 0, Math.PI * 2);
            ctx.stroke();

            ctx.fillStyle = '#FF795D';
            ctx.beginPath();
            ctx.arc(fx, fy, ts * 0.29, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = '#FFF1CF';
            ctx.beginPath();
            ctx.arc(fx, fy, ts * 0.10, 0, Math.PI * 2);
            ctx.fill();
        }

        // 4. Snake body (vacate-rank gradient: turquoise tail -> emerald -> citron head)
        const snake = this.sim.snake;
        const center = (v) => (v + 0.5) * ts;
        if (snake.length > 0) {
            const path = new Path2D();
            for (let i = 0; i < snake.length; i++) {
                const px = center(snake[i].x);
                const py = center(snake[i].y);
                if (i === 0) path.moveTo(px, py);
                else path.lineTo(px, py);
            }
            ctx.save();
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.strokeStyle = '#08252B';
            ctx.lineWidth = ts * 0.79;
            ctx.stroke(path);

            ctx.lineWidth = ts * 0.64;
            for (let i = snake.length - 1; i > 0; i--) {
                const a = snake[i];
                const b = snake[i - 1];
                const t = (snake.length - 1 - i) / Math.max(1, snake.length - 1);
                ctx.strokeStyle = this.showRank
                    ? RANK_COLORS[Math.round(t * (AREA - 1))]
                    : '#71E4A5';
                ctx.beginPath();
                ctx.moveTo(center(a.x), center(a.y));
                ctx.lineTo(center(b.x), center(b.y));
                ctx.stroke();
            }

            // Small hollow tail marker
            const tail = snake[snake.length - 1];
            ctx.fillStyle = '#081E25';
            ctx.beginPath();
            ctx.arc(center(tail.x), center(tail.y), ts * 0.105, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            const h = snake[0];
            const hx = center(h.x);
            const hy = center(h.y);
            ctx.fillStyle = '#E1FA79';
            ctx.beginPath();
            ctx.arc(hx, hy, ts * 0.405, 0, Math.PI * 2);
            ctx.fill();

            const d = DIRS[this.sim.dir];
            const perp = { x: -d.y, y: d.x };
            for (const side of [-1, 1]) {
                const ex = hx + d.x * ts * 0.1 + perp.x * ts * 0.16 * side;
                const ey = hy + d.y * ts * 0.1 + perp.y * ts * 0.16 * side;
                ctx.fillStyle = '#102E30';
                ctx.beginPath(); ctx.arc(ex + d.x * 0.8, ey + d.y * 0.8, ts * 0.068, 0, Math.PI * 2); ctx.fill();
            }
        }

        // 5. Fine curved golden attention rays from query cell to top 6 attended cells
        if (this.showRays && grid) {
            const qCell = this._activeQueryCell() || this.sim.snake[0];
            const qx = center(qCell.x);
            const qy = center(qCell.y);

            const top = [];
            for (let i = 0; i < AREA; i++) {
                const w = grid[i];
                const x = i % GRID_N, y = (i / GRID_N) | 0;
                if (x === qCell.x && y === qCell.y) continue;
                if (top.length < 6 || w > top[top.length - 1].w) {
                    top.push({ x, y, w });
                    top.sort((a, b) => b.w - a.w);
                    if (top.length > 6) top.pop();
                }
            }
            const maxW = top.length ? Math.max(top[0].w, 1e-5) : 1;

            ctx.save();
            for (let k = top.length - 1; k >= 0; k--) {
                const t = top[k];
                const rel = t.w / maxW;
                if (t.w < 0.015) continue;
                const tx = center(t.x);
                const ty = center(t.y);

                const mx = (qx + tx) * 0.5;
                const my = (qy + ty) * 0.5;
                const dx = tx - qx, dy = ty - qy;
                const dist = Math.hypot(dx, dy) || 1;
                const bend = Math.min(28, dist * 0.16) * (k % 2 === 0 ? 1 : -1);
                const cx = mx - (dy / dist) * bend;
                const cy = my + (dx / dist) * bend;

                ctx.strokeStyle = `rgba(255, 227, 155, ${(0.18 + 0.64 * rel).toFixed(2)})`;
                ctx.lineWidth = 0.8 + 1.4 * rel;
                ctx.beginPath();
                ctx.moveTo(qx, qy);
                ctx.quadraticCurveTo(cx, cy, tx, ty);
                ctx.stroke();

                ctx.strokeStyle = `rgba(255, 240, 172, ${(0.35 + 0.55 * rel).toFixed(2)})`;
                ctx.lineWidth = 1.4;
                ctx.beginPath();
                ctx.arc(tx, ty, ts * (0.28 + 0.13 * rel), 0, Math.PI * 2);
                ctx.stroke();
            }
            ctx.restore();
        }

        // 6. Four-corner-bracket reticle on pinned/hovered query cell
        const qCell = this._activeQueryCell();
        if (qCell) {
            const x = qCell.x * ts + 2;
            const y = qCell.y * ts + 2;
            const w = ts - 4;
            const arm = ts * 0.23;
            ctx.save();
            ctx.strokeStyle = '#F7FFF3';
            ctx.lineWidth = 2.4;
            for (const sx of [0, 1]) {
                for (const sy of [0, 1]) {
                    const cx = x + sx * w;
                    const cy = y + sy * w;
                    ctx.beginPath();
                    ctx.moveTo(cx + (sx ? -arm : arm), cy);
                    ctx.lineTo(cx, cy);
                    ctx.lineTo(cx, cy + (sy ? -arm : arm));
                    ctx.stroke();
                }
            }
            ctx.restore();
        }

        // 7. Render per-head mini-maps for active layer
        if (this.lastPred) {
            const layerHeads = this.lastPred.attention[this.selectedLayer];
            for (let h = 0; h < Math.min(this.miniCanvases.length, layerHeads.length); h++) {
                this._renderMiniHead(this.miniCanvases[h], layerHeads[h]);
            }
        }
    }

    _renderMiniHead(canvas, grid) {
        const ctx = canvas.getContext('2d');
        const W = canvas.width;
        const ts = W / GRID_N;
        ctx.fillStyle = '#081E25';
        ctx.fillRect(0, 0, W, W);

        let maxV = 1e-6;
        for (let i = 0; i < AREA; i++) if (grid[i] > maxV) maxV = grid[i];
        for (let r = 0; r < GRID_N; r++) {
            for (let c = 0; c < GRID_N; c++) {
                const v = grid[r * GRID_N + c];
                if (v <= 0) continue;
                const norm = Math.sqrt(v / maxV);
                const [cr, cg, cb, alpha] = attnColorRGBA(norm);
                ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(2)})`;
                ctx.fillRect(c * ts, r * ts, ts, ts);
            }
        }
        const h = this.sim.snake[0];
        ctx.fillStyle = '#E1FA79';
        ctx.fillRect(h.x * ts, h.y * ts, ts, ts);
        if (this.sim.food) {
            ctx.fillStyle = '#FF795D';
            ctx.fillRect(this.sim.food.x * ts, this.sim.food.y * ts, ts, ts);
        }
    }
}

window.addEventListener('load', () => {
    const app = new App();
    window.__snakeTransformerApp = app;
    app.init();
});
