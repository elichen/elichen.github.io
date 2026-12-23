// The local search: what a real fly does when sugar was here and is gone. It walks loops out from the place and back, in the dark too, by counting its own steps.
// From recordings: Corfas, Sharma & Dickinson 2019 (Curr Biol 29, 1660): 30-300 cm of walking before the fly leaves, centred on the place, with many returns.
// Behbahani, Palmer, Corfas & Dickinson 2021 (Curr Biol 31, 4534), in a ring: the first loops go about 5 body lengths out, later ones longer, to a plateau of
// about 15 from the fifth on; then one long run, and the fly is gone. Ours: how the loops lie in the plane, the spread of the lengths, and the error of the count.
const BODY = 0.25;                                          // cm, one body length
export const SEARCH = { first: 5 * BODY, last: 15 * BODY, by: 5, spread: 0.3, walk: [30, 300], error: 0.05, back: 0.4 };
export const SEEN_AT = 5 * Math.PI / 180;                   // rad: a drop is seen when it is wider than about one facet's view (5 degrees)

export class Search {
    constructor(rnd, clear, p) {
        const S = SEARCH, [a, b] = S.walk;
        Object.assign(this, { rnd, clear, home: [p[0], p[1]], place: [p[0], p[1]], at: [p[0], p[1]], walked: 0, loops: 0, returns: 0, out: false, target: null, least: Infinity });
        this.enough = a * (b / a) ** rnd();                 // evenly spread on a log scale between the two
        this.turn = rnd() * 6.28;
    }
    // each step moves the remembered place a little: the count is not exact
    step(p) {
        const d = Math.hypot(p[0] - this.at[0], p[1] - this.at[1]);
        if (d < 0.05) return;
        this.walked += d; this.at = [p[0], p[1]];
        const e = SEARCH.error * Math.sqrt(d), g = () => (this.rnd() + this.rnd() + this.rnd() - 1.5) * 2;
        this.home[0] += e * g(); this.home[1] += e * g();
    }
    // the next point of the walk: out to the end of a loop, back to the place, out again. null: enough, the fly leaves
    goal(p) {
        const S = SEARCH, d = this.target ? Math.hypot(this.target[0] - p[0], this.target[1] - p[1]) : 0;
        this.least = Math.min(this.least, d);
        // there, or just past it: the fly cannot turn in less than about 0.5 cm, and would go round a nearer point for ever
        if (d < S.back || (this.least < 1 && d > this.least + 0.15)) {
            this.least = Infinity;
            if (this.out) { this.out = false; this.target = null; }
            else {
                if (this.target) this.returns++;
                if (this.walked > this.enough) return null;
                const u = Math.min(1, this.loops / (S.by - 1)), l = (S.first + (S.last - S.first) * u) * (1 + S.spread * (2 * this.rnd() - 1));
                for (let k = 0; k < 24; k++) {
                    this.turn += 2.4 + 1.4 * (this.rnd() - 0.5);      // the next loop goes another way
                    const x = this.home[0] + l * Math.cos(this.turn), y = this.home[1] + l * Math.sin(this.turn);
                    if (this.clear(x, y)) { this.target = [x, y]; break; }
                    this.target = null;
                }
                if (!this.target) return null;
                this.out = true; this.loops++;
            }
        }
        if (!this.out) this.target = [...this.home];
        return { x: this.target[0], y: this.target[1], why: 'search', leg: true };
    }
}
