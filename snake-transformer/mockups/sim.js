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
