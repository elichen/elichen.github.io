/**
 * Snake Transformer browser inference engine (WebGPU compute + pure JS Float32 fallback).
 *
 * Matches `perfect_snake/transformer_snake/model.py` (`SnakeTransformerPolicy`):
 *   - 400 tokens (rotated 20x20 board facing "up", 8 pure per-cell features)
 *   - Axial 2D RoPE (or learned 2D relative bias / abs2d)
 *   - Pre-LN Transformer blocks with exact GELU MLP
 *   - Readout: concat([head_token, mean_pool]) -> 2-layer Actor MLP -> 3 relative action logits
 *   - Exposes exact per-layer, per-head attention over all 400 cells for ANY queried cell
 *     (defaulting to the snake's head), mapped cleanly back to unrotated board coordinates.
 */

function float16ToFloat32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
        return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 0x1f) {
        return f ? NaN : (s ? -Infinity : Infinity);
    }
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7)
function erfApprox(x) {
    const sign = x < 0 ? -1 : 1;
    const ax = Math.abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
    return sign * y;
}

const INV_SQRT2 = 1.0 / Math.SQRT2;
function geluExact(x) {
    return 0.5 * x * (1.0 + erfApprox(x * INV_SQRT2));
}

function rotCoord(n, dir, r, c) {
    if (dir === 0) return [r, c];
    if (dir === 1) return [n - 1 - c, r];
    if (dir === 2) return [n - 1 - r, n - 1 - c];
    return [c, n - 1 - r];
}

class SnakeTransformerAgent {
    constructor() {
        this.meta = null;
        this.cfg = null;
        this.weights = null;
        this.backend = 'js'; // 'webgpu' | 'js'
        this.gpu = null;

        // Precomputed positional caches
        this.ropeCos = null;
        this.ropeSin = null;
        this.relIndex = null;
        this.boardRNorm = null;
        this.boardCNorm = null;

        // Preallocated JS scratch buffers (zero GC per step)
        this.scratch = null;
    }

    async load(weightsUrl, { preferWebGPU = true } = {}) {
        const resp = await fetch(weightsUrl);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${weightsUrl}`);
        const buf = await resp.arrayBuffer();
        await this.loadFromBuffer(buf, { preferWebGPU });
    }

    async loadFromBuffer(buffer, { preferWebGPU = true } = {}) {
        const view = new DataView(buffer);
        const metaLen = view.getUint32(0, true);
        const metaJson = new TextDecoder().decode(new Uint8Array(buffer, 4, metaLen));
        this.meta = JSON.parse(metaJson);
        this.cfg = this.meta.model_config;

        const metaPad = (4 - ((4 + metaLen) % 4)) % 4;
        const payloadBase = 4 + metaLen + metaPad;

        this.weights = {};
        for (const t of this.meta.tensors) {
            const total = t.shape.reduce((a, b) => a * b, 1);
            const byteStart = payloadBase + t.offset;
            const out = new Float32Array(total);
            if (t.dtype === 'float32') {
                new Uint8Array(out.buffer).set(new Uint8Array(buffer, byteStart, t.nbytes));
            } else if (t.dtype === 'float16') {
                const u16 = new Uint16Array(buffer, byteStart, total);
                for (let i = 0; i < total; i++) out[i] = float16ToFloat32(u16[i]);
            } else {
                throw new Error(`Unsupported dtype ${t.dtype}`);
            }
            this.weights[t.name] = out;
        }

        this._initCaches();

        if (preferWebGPU && typeof navigator !== 'undefined' && navigator.gpu) {
            try {
                await this._initWebGPU();
                this.backend = 'webgpu';
            } catch (err) {
                console.warn('[SnakeTransformerAgent] WebGPU init failed, using JS fallback:', err);
                this.backend = 'js';
            }
        } else {
            this.backend = 'js';
        }
    }

    _initCaches() {
        const n = this.cfg.board_size;
        const N = n * n;
        const D = this.cfg.d_model;
        const H = this.cfg.n_heads;
        const Dh = D / H;
        const M = D * this.cfg.mlp_ratio;
        this.obsVersion = this.cfg.obs_version || 1;
        this.inFeatures = this.obsVersion >= 2 ? 11 : 8;

        this.boardRNorm = new Float32Array(N);
        this.boardCNorm = new Float32Array(N);
        const denom = Math.max(1, n - 1);
        for (let r = 0; r < n; r++) {
            for (let c = 0; c < n; c++) {
                const idx = r * n + c;
                this.boardRNorm[idx] = (2 * r) / denom - 1;
                this.boardCNorm[idx] = (2 * c) / denom - 1;
            }
        }

        if (this.cfg.pos_enc === 'rope') {
            const half = Dh / 2;
            const quarter = half / 2;
            const base = this.cfg.rope_base || 100.0;
            const invFreq = new Float32Array(quarter);
            for (let k = 0; k < quarter; k++) {
                invFreq[k] = 1.0 / Math.pow(base, k / quarter);
            }
            this.ropeCos = new Float32Array(N * half);
            this.ropeSin = new Float32Array(N * half);
            for (let r = 0; r < n; r++) {
                for (let c = 0; c < n; c++) {
                    const tok = r * n + c;
                    const off = tok * half;
                    for (let k = 0; k < quarter; k++) {
                        const ra = r * invFreq[k];
                        const ca = c * invFreq[k];
                        this.ropeCos[off + k] = Math.cos(ra);
                        this.ropeSin[off + k] = Math.sin(ra);
                        this.ropeCos[off + quarter + k] = Math.cos(ca);
                        this.ropeSin[off + quarter + k] = Math.sin(ca);
                    }
                }
            }
        } else if (this.cfg.pos_enc === 'relbias') {
            const span = 2 * n - 1;
            this.relIndex = new Int32Array(N * N);
            for (let i = 0; i < N; i++) {
                const ri = (i / n) | 0, ci = i % n;
                for (let j = 0; j < N; j++) {
                    const rj = (j / n) | 0, cj = j % n;
                    this.relIndex[i * N + j] = (ri - rj + n - 1) * span + (ci - cj + n - 1);
                }
            }
        }

        this.scratch = {
            feats: new Float32Array(N * this.inFeatures),
            x: new Float32Array(N * D),
            xNorm: new Float32Array(N * D),
            q: new Float32Array(H * N * Dh),
            k: new Float32Array(H * N * Dh),
            v: new Float32Array(H * N * Dh),
            attnOut: new Float32Array(N * D),
            scores: new Float32Array(N),
            mlpHid: new Float32Array(M),
            pooled: new Float32Array(2 * D),
            actorHid: new Float32Array(D),
            logits: new Float32Array(3),
            queryAttn: Array.from({ length: this.cfg.n_layers }, () =>
                Array.from({ length: H }, () => new Float32Array(N))
            ),
        };
    }

    /**
     * Build rotated board encoding (obs_version 1: Uint8Array; obs_version 2: Int16Array + stallFrac).
     * snake: array of {x, y} (col, row), head at index 0, tail at length - 1.
     * dir: 0=up, 1=right, 2=down, 3=left.
     * food: {x, y} or null.
     */
    encodeBoard(snake, dir, food, stepsSinceFood = 0) {
        const n = this.cfg.board_size;
        const N = n * n;
        if (this.obsVersion >= 2) {
            const board = new Int16Array(N);
            if (food && snake.length < N) {
                const [fr, fc] = rotCoord(n, dir, food.y, food.x);
                board[fr * n + fc] = -1;
            }
            const L = snake.length;
            for (let i = 0; i < L; i++) {
                const [rr, cc] = rotCoord(n, dir, snake[i].y, snake[i].x);
                board[rr * n + cc] = L - i; // tail (i=L-1) => 1, head (i=0) => L
            }
            const [hr, hc] = rotCoord(n, dir, snake[0].y, snake[0].x);
            const headIdx = hr * n + hc;
            const lim = Math.max(80 + 4 * L, 2 * N);
            const stallFrac = stepsSinceFood / (lim + 1);
            return { board, headIdx, length: L, stallFrac };
        }

        const board = new Uint8Array(N);
        for (let i = 1; i < snake.length; i++) {
            const [rr, cc] = rotCoord(n, dir, snake[i].y, snake[i].x);
            board[rr * n + cc] = 1;
        }
        if (food && snake.length < N) {
            const [fr, fc] = rotCoord(n, dir, food.y, food.x);
            board[fr * n + fc] = 3;
        }
        const [hr, hc] = rotCoord(n, dir, snake[0].y, snake[0].x);
        const headIdx = hr * n + hc;
        board[headIdx] = 2;
        return { board, headIdx, length: snake.length, stallFrac: 0.0 };
    }

    _buildFeaturesInto(board, headIdx, length, outFeats, stallFrac = 0.0) {
        const n = this.cfg.board_size;
        const N = n * n;
        const hr = (headIdx / n) | 0;
        const hc = headIdx % n;
        const denom = Math.max(1, n - 1);
        const fill = length / N;
        const bR = this.boardRNorm;
        const bC = this.boardCNorm;

        if (this.obsVersion >= 2) {
            for (let i = 0; i < N; i++) {
                const code = board[i];
                const r = (i / n) | 0;
                const c = i % n;
                const o = i * 11;
                outFeats[o + 0] = code === length ? 1.0 : 0.0;
                outFeats[o + 1] = code > 0 ? 1.0 : 0.0;
                outFeats[o + 2] = code === -1 ? 1.0 : 0.0;
                outFeats[o + 3] = fill;
                outFeats[o + 4] = bR[i];
                outFeats[o + 5] = bC[i];
                outFeats[o + 6] = (r - hr) / denom;
                outFeats[o + 7] = (c - hc) / denom;
                outFeats[o + 8] = code === 1 ? 1.0 : 0.0;
                outFeats[o + 9] = code > 0 ? (code / N) : 0.0;
                outFeats[o + 10] = stallFrac;
            }
            return;
        }

        for (let i = 0; i < N; i++) {
            const code = board[i];
            const r = (i / n) | 0;
            const c = i % n;
            const o = i * 8;
            outFeats[o + 0] = code === 2 ? 1.0 : 0.0;
            outFeats[o + 1] = (code === 1 || code === 2) ? 1.0 : 0.0;
            outFeats[o + 2] = code === 3 ? 1.0 : 0.0;
            outFeats[o + 3] = fill;
            outFeats[o + 4] = bR[i];
            outFeats[o + 5] = bC[i];
            outFeats[o + 6] = (r - hr) / denom;
            outFeats[o + 7] = (c - hc) / denom;
        }
    }

    /**
     * Synchronous pure-JS Float32 forward pass.
     * queryTokenIdx: rotated token index whose attention row to record (defaults to headIdx).
     */
    forwardJS(board, headIdx, length, queryTokenIdx = headIdx, stallFrac = 0.0) {
        const n = this.cfg.board_size;
        const N = n * n;
        const D = this.cfg.d_model;
        const H = this.cfg.n_heads;
        const Dh = D / H;
        const M = D * this.cfg.mlp_ratio;
        const L = this.cfg.n_layers;
        const F = this.inFeatures;
        const w = this.weights;
        const s = this.scratch;

        this._buildFeaturesInto(board, headIdx, length, s.feats, stallFrac);

        // Input projection: (N, F) @ (D, F)^T + b
        const ipW = w['input_proj.weight'];
        const ipB = w['input_proj.bias'];
        for (let i = 0; i < N; i++) {
            const fo = i * F;
            const xo = i * D;
            for (let d = 0; d < D; d++) {
                const wo = d * F;
                let sum = ipB[d];
                for (let k = 0; k < F; k++) sum += ipW[wo + k] * s.feats[fo + k];
                s.x[xo + d] = sum;
            }
        }

        if (this.cfg.pos_enc === 'abs2d') {
            const rEmb = w['row_embed.weight'];
            const cEmb = w['col_embed.weight'];
            for (let i = 0; i < N; i++) {
                const r = (i / n) | 0, c = i % n;
                const xo = i * D, ro = r * D, co = c * D;
                for (let d = 0; d < D; d++) s.x[xo + d] += rEmb[ro + d] + cEmb[co + d];
            }
        }

        const invScale = 1.0 / Math.sqrt(Dh);
        const half = Dh / 2;

        for (let layer = 0; layer < L; layer++) {
            const pfx = `blocks.${layer}.`;
            // 1. Pre-LN 1
            this._layerNormRows(s.x, s.xNorm, N, D, w[pfx + 'ln1.weight'], w[pfx + 'ln1.bias']);

            // 2. QKV projection + split into (H, N, Dh)
            const qkvW = w[pfx + 'qkv.weight'];
            const qkvB = w[pfx + 'qkv.bias'];
            const D3 = 3 * D;
            for (let i = 0; i < N; i++) {
                const xo = i * D;
                for (let h = 0; h < H; h++) {
                    const dstOff = (h * N + i) * Dh;
                    for (let k = 0; k < Dh; k++) {
                        const qRow = h * Dh + k;
                        const kRow = D + qRow;
                        const vRow = 2 * D + qRow;
                        let sq = qkvB[qRow], sk = qkvB[kRow], sv = qkvB[vRow];
                        const wq = qRow * D, wk = kRow * D, wv = vRow * D;
                        for (let d = 0; d < D; d++) {
                            const xv = s.xNorm[xo + d];
                            sq += qkvW[wq + d] * xv;
                            sk += qkvW[wk + d] * xv;
                            sv += qkvW[wv + d] * xv;
                        }
                        s.q[dstOff + k] = sq;
                        s.k[dstOff + k] = sk;
                        s.v[dstOff + k] = sv;
                    }
                }
            }

            // 3. Axial 2D RoPE on Q and K
            if (this.cfg.pos_enc === 'rope') {
                const cos = this.ropeCos;
                const sin = this.ropeSin;
                for (let h = 0; h < H; h++) {
                    const hOff = h * N * Dh;
                    for (let i = 0; i < N; i++) {
                        const off = hOff + i * Dh;
                        const ro = i * half;
                        for (let p = 0; p < half; p++) {
                            const c = cos[ro + p], sn = sin[ro + p];
                            const qe = s.q[off + 2 * p], qo = s.q[off + 2 * p + 1];
                            s.q[off + 2 * p] = qe * c - qo * sn;
                            s.q[off + 2 * p + 1] = qe * sn + qo * c;
                            const ke = s.k[off + 2 * p], ko = s.k[off + 2 * p + 1];
                            s.k[off + 2 * p] = ke * c - ko * sn;
                            s.k[off + 2 * p + 1] = ke * sn + ko * c;
                        }
                    }
                }
            }

            // 4. Full bidirectional attention over N=400 tokens
            const relBias = this.cfg.pos_enc === 'relbias' ? w[pfx + 'rel_bias_table'] : null;
            const span2 = (2 * n - 1) * (2 * n - 1);
            for (let h = 0; h < H; h++) {
                const hOff = h * N * Dh;
                const rbOff = h * span2;
                const qAttnRow = s.queryAttn[layer][h];
                for (let i = 0; i < N; i++) {
                    const qiOff = hOff + i * Dh;
                    let maxS = -Infinity;
                    for (let j = 0; j < N; j++) {
                        const kjOff = hOff + j * Dh;
                        let dot = 0.0;
                        for (let d = 0; d < Dh; d += 4) {
                            dot += s.q[qiOff + d] * s.k[kjOff + d]
                                + s.q[qiOff + d + 1] * s.k[kjOff + d + 1]
                                + s.q[qiOff + d + 2] * s.k[kjOff + d + 2]
                                + s.q[qiOff + d + 3] * s.k[kjOff + d + 3];
                        }
                        let sc = dot * invScale;
                        if (relBias) sc += relBias[rbOff + this.relIndex[i * N + j]];
                        s.scores[j] = sc;
                        if (sc > maxS) maxS = sc;
                    }
                    let sumExp = 0.0;
                    for (let j = 0; j < N; j++) {
                        const e = Math.exp(s.scores[j] - maxS);
                        s.scores[j] = e;
                        sumExp += e;
                    }
                    const invSum = 1.0 / sumExp;
                    for (let j = 0; j < N; j++) s.scores[j] *= invSum;
                    if (i === queryTokenIdx) qAttnRow.set(s.scores);

                    const outOff = i * D + h * Dh;
                    for (let d = 0; d < Dh; d++) s.attnOut[outOff + d] = 0.0;
                    for (let j = 0; j < N; j++) {
                        const a = s.scores[j];
                        const vjOff = hOff + j * Dh;
                        for (let d = 0; d < Dh; d += 4) {
                            s.attnOut[outOff + d] += a * s.v[vjOff + d];
                            s.attnOut[outOff + d + 1] += a * s.v[vjOff + d + 1];
                            s.attnOut[outOff + d + 2] += a * s.v[vjOff + d + 2];
                            s.attnOut[outOff + d + 3] += a * s.v[vjOff + d + 3];
                        }
                    }
                }
            }

            // 5. Output projection + residual
            const projW = w[pfx + 'proj.weight'];
            const projB = w[pfx + 'proj.bias'];
            for (let i = 0; i < N; i++) {
                const ao = i * D;
                for (let o = 0; o < D; o++) {
                    let sum = projB[o];
                    const wo = o * D;
                    for (let d = 0; d < D; d += 4) {
                        sum += projW[wo + d] * s.attnOut[ao + d]
                            + projW[wo + d + 1] * s.attnOut[ao + d + 1]
                            + projW[wo + d + 2] * s.attnOut[ao + d + 2]
                            + projW[wo + d + 3] * s.attnOut[ao + d + 3];
                    }
                    s.x[ao + o] += sum;
                }
            }

            // 6. Pre-LN 2 + MLP + residual
            this._layerNormRows(s.x, s.xNorm, N, D, w[pfx + 'ln2.weight'], w[pfx + 'ln2.bias']);
            const fc1W = w[pfx + 'fc1.weight'], fc1B = w[pfx + 'fc1.bias'];
            const fc2W = w[pfx + 'fc2.weight'], fc2B = w[pfx + 'fc2.bias'];
            for (let i = 0; i < N; i++) {
                const xo = i * D;
                for (let m = 0; m < M; m++) {
                    let sum = fc1B[m];
                    const wo = m * D;
                    for (let d = 0; d < D; d += 4) {
                        sum += fc1W[wo + d] * s.xNorm[xo + d]
                            + fc1W[wo + d + 1] * s.xNorm[xo + d + 1]
                            + fc1W[wo + d + 2] * s.xNorm[xo + d + 2]
                            + fc1W[wo + d + 3] * s.xNorm[xo + d + 3];
                    }
                    s.mlpHid[m] = geluExact(sum);
                }
                for (let o = 0; o < D; o++) {
                    let sum = fc2B[o];
                    const wo = o * M;
                    for (let m = 0; m < M; m += 4) {
                        sum += fc2W[wo + m] * s.mlpHid[m]
                            + fc2W[wo + m + 1] * s.mlpHid[m + 1]
                            + fc2W[wo + m + 2] * s.mlpHid[m + 2]
                            + fc2W[wo + m + 3] * s.mlpHid[m + 3];
                    }
                    s.x[xo + o] += sum;
                }
            }
        }

        // Final LayerNorm
        this._layerNormRows(s.x, s.xNorm, N, D, w['final_ln.weight'], w['final_ln.bias']);

        // Readout: concat([head_emb, mean_emb]) -> (2D,)
        const hOff = headIdx * D;
        for (let d = 0; d < D; d++) {
            s.pooled[d] = s.xNorm[hOff + d];
            let mean = 0.0;
            for (let i = 0; i < N; i++) mean += s.xNorm[i * D + d];
            s.pooled[D + d] = mean / N;
        }

        // Actor MLP: 2D -> D (GELU) -> 3
        const a1W = w['actor_fc1.weight'], a1B = w['actor_fc1.bias'];
        const a2W = w['actor_fc2.weight'], a2B = w['actor_fc2.bias'];
        const D2 = 2 * D;
        for (let o = 0; o < D; o++) {
            let sum = a1B[o];
            const wo = o * D2;
            for (let d = 0; d < D2; d++) sum += a1W[wo + d] * s.pooled[d];
            s.actorHid[o] = geluExact(sum);
        }
        for (let a = 0; a < 3; a++) {
            let sum = a2B[a];
            const wo = a * D;
            for (let d = 0; d < D; d++) sum += a2W[wo + d] * s.actorHid[d];
            s.logits[a] = sum;
        }

        let best = 0;
        if (s.logits[1] > s.logits[best]) best = 1;
        if (s.logits[2] > s.logits[best]) best = 2;

        return {
            logits: new Float32Array(s.logits),
            action: best,
            queryAttn: s.queryAttn, // [L][H] Float32Array(N) in rotated frame
        };
    }

    _layerNormRows(inp, out, N, D, gamma, beta) {
        const invD = 1.0 / D;
        for (let i = 0; i < N; i++) {
            const o = i * D;
            let mean = 0.0;
            for (let d = 0; d < D; d++) mean += inp[o + d];
            mean *= invD;
            let vr = 0.0;
            for (let d = 0; d < D; d++) {
                const diff = inp[o + d] - mean;
                vr += diff * diff;
            }
            const invStd = 1.0 / Math.sqrt(vr * invD + 1e-5);
            for (let d = 0; d < D; d++) {
                out[o + d] = (inp[o + d] - mean) * invStd * gamma[d] + beta[d];
            }
        }
    }

    // ==================== WebGPU Compute Backend ====================

    async _initWebGPU() {
        if (this.cfg.pos_enc !== 'rope') {
            throw new Error(`WebGPU backend currently supports pos_enc='rope' (got ${this.cfg.pos_enc})`);
        }
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) throw new Error('No WebGPU adapter');
        const device = await adapter.requestDevice();
        device.pushErrorScope('validation');

        const n = this.cfg.board_size;
        const N = n * n;
        const D = this.cfg.d_model;
        const H = this.cfg.n_heads;
        const Dh = D / H;
        const M = D * this.cfg.mlp_ratio;
        const L = this.cfg.n_layers;
        const half = Dh / 2;

        const makeBuf = (arr, usage) => {
            const b = device.createBuffer({
                size: Math.max(16, ((arr.byteLength + 3) & ~3)),
                usage: usage | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(b, 0, arr);
            return b;
        };
        const makeEmpty = (nFloats, usage) => device.createBuffer({
            size: Math.max(16, nFloats * 4),
            usage,
        });

        const S = GPUBufferUsage.STORAGE;
        const R = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
        const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

        // Pack static weights
        const w = this.weights;
        const F = this.inFeatures;
        const bufFeats = makeEmpty(N * F, S | GPUBufferUsage.COPY_DST);
        const bufParams = device.createBuffer({ size: 16, usage: U }); // [headIdx, queryIdx, 0, 0]
        const bufX = makeEmpty(N * D, S);
        const bufXNorm = makeEmpty(N * D, S);
        const bufQ = makeEmpty(H * N * Dh, S);
        const bufK = makeEmpty(H * N * Dh, S);
        const bufV = makeEmpty(H * N * Dh, S);
        const bufAttnOut = makeEmpty(N * D, S);
        const bufLogits = makeEmpty(3, R);
        const bufQueryAttn = makeEmpty(L * H * N, R);
        const bufReadLogits = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const bufReadAttn = device.createBuffer({ size: L * H * N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

        const concatF32 = (...arrs) => {
            const total = arrs.reduce((s, a) => s + a.length, 0);
            const out = new Float32Array(total);
            let off = 0;
            for (const a of arrs) { out.set(a, off); off += a.length; }
            return out;
        };

        const bufRopePack = makeBuf(concatF32(this.ropeCos, this.ropeSin), S);
        const bufIpW = makeBuf(w['input_proj.weight'], S);
        const bufIpB = makeBuf(w['input_proj.bias'], S);
        const bufFinLnW = makeBuf(w['final_ln.weight'], S);
        const bufFinLnB = makeBuf(w['final_ln.bias'], S);
        const bufA1W = makeBuf(w['actor_fc1.weight'], S);
        const bufA1B = makeBuf(w['actor_fc1.bias'], S);
        const bufA2W = makeBuf(w['actor_fc2.weight'], S);
        const bufA2B = makeBuf(w['actor_fc2.bias'], S);

        const layerBufs = [];
        for (let l = 0; l < L; l++) {
            const p = `blocks.${l}.`;
            layerBufs.push({
                qkvPack: makeBuf(concatF32(
                    w[p + 'ln1.weight'], w[p + 'ln1.bias'],
                    w[p + 'qkv.weight'], w[p + 'qkv.bias'],
                ), S),
                mlpPack: makeBuf(concatF32(
                    w[p + 'proj.weight'], w[p + 'proj.bias'],
                    w[p + 'ln2.weight'], w[p + 'ln2.bias'],
                    w[p + 'fc1.weight'], w[p + 'fc1.bias'],
                    w[p + 'fc2.weight'], w[p + 'fc2.bias'],
                ), S),
                layerUniform: makeBuf(new Uint32Array([l, 0, 0, 0]), GPUBufferUsage.UNIFORM),
            });
        }

        const commonWGSL = `
const N: u32 = ${N}u;
const F_IN: u32 = ${F}u;
const D: u32 = ${D}u;
const H: u32 = ${H}u;
const DH: u32 = ${Dh}u;
const HALF_DH: u32 = ${half}u;
const M: u32 = ${M}u;
const INV_SCALE: f32 = ${(1.0 / Math.sqrt(Dh)).toFixed(8)};

fn erf_approx(x: f32) -> f32 {
    let s = select(1.0, -1.0, x < 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}
fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865475));
}
`;

        const mkPipe = (code) => device.createComputePipeline({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: commonWGSL + code }), entryPoint: 'main' },
        });

        // 1. Input projection (400 threads)
        const pipeInput = mkPipe(`
@group(0) @binding(0) var<storage, read> feats: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> X: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N) { return; }
    let fo = i * F_IN;
    let xo = i * D;
    for (var d: u32 = 0u; d < D; d++) {
        let wo = d * F_IN;
        var sum = B[d];
        for (var k: u32 = 0u; k < F_IN; k++) { sum += W[wo + k] * feats[fo + k]; }
        X[xo + d] = sum;
    }
}
`);

        // 2. LN1 + QKV + Axial 2D RoPE (400 threads, 6 storage bindings)
        const offLn1B = D;
        const offQkvW = 2 * D;
        const offQkvB = 2 * D + 3 * D * D;
        const offRopeSin = N * half;
        const pipeQkv = mkPipe(`
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> rope: array<f32>;
@group(0) @binding(3) var<storage, read_write> Q: array<f32>;
@group(0) @binding(4) var<storage, read_write> K: array<f32>;
@group(0) @binding(5) var<storage, read_write> V: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N) { return; }
    let xo = i * D;
    var mean: f32 = 0.0;
    for (var d: u32 = 0u; d < D; d++) { mean += X[xo + d]; }
    mean /= f32(D);
    var vr: f32 = 0.0;
    for (var d: u32 = 0u; d < D; d++) { let diff = X[xo + d] - mean; vr += diff * diff; }
    let invStd = inverseSqrt(vr / f32(D) + 1e-5);
    var xn: array<f32, ${D}>;
    for (var d: u32 = 0u; d < D; d++) { xn[d] = (X[xo + d] - mean) * invStd * W[d] + W[${offLn1B}u + d]; }

    let ro = i * HALF_DH;
    for (var h: u32 = 0u; h < H; h++) {
        let dstOff = (h * N + i) * DH;
        for (var p: u32 = 0u; p < HALF_DH; p++) {
            let k0 = 2u * p;
            let k1 = k0 + 1u;
            let qRow0 = h * DH + k0;
            let qRow1 = h * DH + k1;
            let kRow0 = D + qRow0;
            let kRow1 = D + qRow1;
            let vRow0 = 2u * D + qRow0;
            let vRow1 = 2u * D + qRow1;

            var sq0 = W[${offQkvB}u + qRow0]; var sq1 = W[${offQkvB}u + qRow1];
            var sk0 = W[${offQkvB}u + kRow0]; var sk1 = W[${offQkvB}u + kRow1];
            var sv0 = W[${offQkvB}u + vRow0]; var sv1 = W[${offQkvB}u + vRow1];
            let wq0 = ${offQkvW}u + qRow0 * D; let wq1 = ${offQkvW}u + qRow1 * D;
            let wk0 = ${offQkvW}u + kRow0 * D; let wk1 = ${offQkvW}u + kRow1 * D;
            let wv0 = ${offQkvW}u + vRow0 * D; let wv1 = ${offQkvW}u + vRow1 * D;
            for (var d: u32 = 0u; d < D; d++) {
                let xv = xn[d];
                sq0 += W[wq0 + d] * xv; sq1 += W[wq1 + d] * xv;
                sk0 += W[wk0 + d] * xv; sk1 += W[wk1 + d] * xv;
                sv0 += W[wv0 + d] * xv; sv1 += W[wv1 + d] * xv;
            }
            let c = rope[ro + p];
            let s = rope[${offRopeSin}u + ro + p];
            Q[dstOff + k0] = sq0 * c - sq1 * s;
            Q[dstOff + k1] = sq0 * s + sq1 * c;
            K[dstOff + k0] = sk0 * c - sk1 * s;
            K[dstOff + k1] = sk0 * s + sk1 * c;
            V[dstOff + k0] = sv0;
            V[dstOff + k1] = sv1;
        }
    }
}
`);

        // 3. Full bidirectional attention (H * N = 1200 threads)
        const pipeAttn = mkPipe(`
struct Params { headIdx: u32, queryIdx: u32, p2: u32, p3: u32 };
struct LayerU { layer: u32, p1: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> layerU: LayerU;
@group(0) @binding(5) var<storage, read_write> attnOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> queryAttn: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= H * N) { return; }
    let h = idx / N;
    let i = idx % N;
    let hOff = h * N * DH;
    let qiOff = hOff + i * DH;

    var qv: array<f32, ${Dh}>;
    for (var d: u32 = 0u; d < DH; d++) { qv[d] = Q[qiOff + d]; }

    var maxS: f32 = -1e30;
    for (var j: u32 = 0u; j < N; j++) {
        let kjOff = hOff + j * DH;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < DH; d++) { dot += qv[d] * K[kjOff + d]; }
        let sc = dot * INV_SCALE;
        if (sc > maxS) { maxS = sc; }
    }

    var sumExp: f32 = 0.0;
    var acc: array<f32, ${Dh}>;
    for (var d: u32 = 0u; d < DH; d++) { acc[d] = 0.0; }

    let saveAttn = (i == params.queryIdx);
    let qaBase = (layerU.layer * H + h) * N;

    for (var j: u32 = 0u; j < N; j++) {
        let kjOff = hOff + j * DH;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < DH; d++) { dot += qv[d] * K[kjOff + d]; }
        let e = exp(dot * INV_SCALE - maxS);
        sumExp += e;
        if (saveAttn) { queryAttn[qaBase + j] = e; }
        for (var d: u32 = 0u; d < DH; d++) { acc[d] += e * V[kjOff + d]; }
    }
    let invSum = 1.0 / sumExp;
    let outOff = i * D + h * DH;
    for (var d: u32 = 0u; d < DH; d++) { attnOut[outOff + d] = acc[d] * invSum; }
    if (saveAttn) {
        for (var j: u32 = 0u; j < N; j++) { queryAttn[qaBase + j] *= invSum; }
    }
}
`);

        // 4. Proj + Residual + LN2 + MLP + Residual (400 threads, 3 storage bindings)
        const offProjB = D * D;
        const offLn2W = offProjB + D;
        const offLn2B = offLn2W + D;
        const offFc1W = offLn2B + D;
        const offFc1B = offFc1W + M * D;
        const offFc2W = offFc1B + M;
        const offFc2B = offFc2W + D * M;
        const pipeProjMlp = mkPipe(`
@group(0) @binding(0) var<storage, read> attnOut: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> X: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N) { return; }
    let xo = i * D;
    var xv: array<f32, ${D}>;
    for (var o: u32 = 0u; o < D; o++) {
        var sum = W[${offProjB}u + o];
        let wo = o * D;
        for (var d: u32 = 0u; d < D; d++) { sum += W[wo + d] * attnOut[xo + d]; }
        xv[o] = X[xo + o] + sum;
    }

    var mean: f32 = 0.0;
    for (var d: u32 = 0u; d < D; d++) { mean += xv[d]; }
    mean /= f32(D);
    var vr: f32 = 0.0;
    for (var d: u32 = 0u; d < D; d++) { let diff = xv[d] - mean; vr += diff * diff; }
    let invStd = inverseSqrt(vr / f32(D) + 1e-5);
    var xn: array<f32, ${D}>;
    for (var d: u32 = 0u; d < D; d++) { xn[d] = (xv[d] - mean) * invStd * W[${offLn2W}u + d] + W[${offLn2B}u + d]; }

    var hid: array<f32, ${M}>;
    for (var m: u32 = 0u; m < M; m++) {
        var sum = W[${offFc1B}u + m];
        let wo = ${offFc1W}u + m * D;
        for (var d: u32 = 0u; d < D; d++) { sum += W[wo + d] * xn[d]; }
        hid[m] = gelu(sum);
    }
    for (var o: u32 = 0u; o < D; o++) {
        var sum = W[${offFc2B}u + o];
        let wo = ${offFc2W}u + o * M;
        for (var m: u32 = 0u; m < M; m++) { sum += W[wo + m] * hid[m]; }
        X[xo + o] = xv[o] + sum;
    }
}
`);

        // 5. Final LN (400 threads)
        const pipeFinLn = mkPipe(`
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> lnW: array<f32>;
@group(0) @binding(2) var<storage, read> lnB: array<f32>;
@group(0) @binding(3) var<storage, read_write> XN: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N) { return; }
    let xo = i * D;
    var mean: f32 = 0.0;
    for (var d: u32 = 0u; d < D; d++) { mean += X[xo + d]; }
    mean /= f32(D);
    var vr: f32 = 0.0;
    for (var d: u32 = 0u; d < D; d++) { let diff = X[xo + d] - mean; vr += diff * diff; }
    let invStd = inverseSqrt(vr / f32(D) + 1e-5);
    for (var d: u32 = 0u; d < D; d++) { XN[xo + d] = (X[xo + d] - mean) * invStd * lnW[d] + lnB[d]; }
}
`);

        // 6. Head + Mean Pool + Actor MLP (1 workgroup)
        const pipeActor = mkPipe(`
struct Params { headIdx: u32, queryIdx: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<storage, read> XN: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> a1W: array<f32>;
@group(0) @binding(3) var<storage, read> a1B: array<f32>;
@group(0) @binding(4) var<storage, read> a2W: array<f32>;
@group(0) @binding(5) var<storage, read> a2B: array<f32>;
@group(0) @binding(6) var<storage, read_write> logits: array<f32>;
@compute @workgroup_size(1)
fn main() {
    var pooled: array<f32, ${2 * D}>;
    let hOff = params.headIdx * D;
    for (var d: u32 = 0u; d < D; d++) {
        pooled[d] = XN[hOff + d];
        var sum: f32 = 0.0;
        for (var i: u32 = 0u; i < N; i++) { sum += XN[i * D + d]; }
        pooled[D + d] = sum / f32(N);
    }
    var hid: array<f32, ${D}>;
    for (var o: u32 = 0u; o < D; o++) {
        var sum = a1B[o];
        let wo = o * (2u * D);
        for (var d: u32 = 0u; d < 2u * D; d++) { sum += a1W[wo + d] * pooled[d]; }
        hid[o] = gelu(sum);
    }
    for (var a: u32 = 0u; a < 3u; a++) {
        var sum = a2B[a];
        let wo = a * D;
        for (var d: u32 = 0u; d < D; d++) { sum += a2W[wo + d] * hid[d]; }
        logits[a] = sum;
    }
}
`);

        const bg = (pipe, bufs) => device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });

        const bgInput = bg(pipeInput, [bufFeats, bufIpW, bufIpB, bufX]);
        const bgLayers = layerBufs.map((lb) => ({
            qkv: bg(pipeQkv, [bufX, lb.qkvPack, bufRopePack, bufQ, bufK, bufV]),
            attn: bg(pipeAttn, [bufQ, bufK, bufV, bufParams, lb.layerUniform, bufAttnOut, bufQueryAttn]),
            mlp: bg(pipeProjMlp, [bufAttnOut, lb.mlpPack, bufX]),
        }));
        const bgFinLn = bg(pipeFinLn, [bufX, bufFinLnW, bufFinLnB, bufXNorm]);
        const bgActor = bg(pipeActor, [bufXNorm, bufParams, bufA1W, bufA1B, bufA2W, bufA2B, bufLogits]);

        const initErr = await device.popErrorScope();
        if (initErr) {
            throw new Error(`WebGPU validation error during init: ${initErr.message}`);
        }

        this.gpu = {
            device, N, H, L,
            bufFeats, bufParams, bufLogits, bufQueryAttn, bufReadLogits, bufReadAttn,
            pipeInput, pipeQkv, pipeAttn, pipeProjMlp, pipeFinLn, pipeActor,
            bgInput, bgLayers, bgFinLn, bgActor,
            paramsU32: new Uint32Array(4),
        };
    }

    async forwardWebGPU(board, headIdx, length, queryTokenIdx = headIdx, stallFrac = 0.0) {
        const g = this.gpu;
        this._buildFeaturesInto(board, headIdx, length, this.scratch.feats, stallFrac);
        g.paramsU32[0] = headIdx;
        g.paramsU32[1] = queryTokenIdx;

        g.device.queue.writeBuffer(g.bufFeats, 0, this.scratch.feats);
        g.device.queue.writeBuffer(g.bufParams, 0, g.paramsU32);

        const enc = g.device.createCommandEncoder();
        const pass = enc.beginComputePass();

        const wgN = Math.ceil(g.N / 64);
        const wgHN = Math.ceil((g.H * g.N) / 64);

        pass.setPipeline(g.pipeInput);
        pass.setBindGroup(0, g.bgInput);
        pass.dispatchWorkgroups(wgN);

        for (let l = 0; l < g.L; l++) {
            const bl = g.bgLayers[l];
            pass.setPipeline(g.pipeQkv);
            pass.setBindGroup(0, bl.qkv);
            pass.dispatchWorkgroups(wgN);

            pass.setPipeline(g.pipeAttn);
            pass.setBindGroup(0, bl.attn);
            pass.dispatchWorkgroups(wgHN);

            pass.setPipeline(g.pipeProjMlp);
            pass.setBindGroup(0, bl.mlp);
            pass.dispatchWorkgroups(wgN);
        }

        pass.setPipeline(g.pipeFinLn);
        pass.setBindGroup(0, g.bgFinLn);
        pass.dispatchWorkgroups(wgN);

        pass.setPipeline(g.pipeActor);
        pass.setBindGroup(0, g.bgActor);
        pass.dispatchWorkgroups(1);
        pass.end();

        enc.copyBufferToBuffer(g.bufLogits, 0, g.bufReadLogits, 0, 12);
        enc.copyBufferToBuffer(g.bufQueryAttn, 0, g.bufReadAttn, 0, g.L * g.H * g.N * 4);
        g.device.queue.submit([enc.finish()]);

        await Promise.all([
            g.bufReadLogits.mapAsync(GPUMapMode.READ),
            g.bufReadAttn.mapAsync(GPUMapMode.READ),
        ]);

        const logits = new Float32Array(g.bufReadLogits.getMappedRange(0, 12).slice(0));
        const flatAttn = new Float32Array(g.bufReadAttn.getMappedRange().slice(0));
        g.bufReadLogits.unmap();
        g.bufReadAttn.unmap();

        const queryAttn = this.scratch.queryAttn;
        for (let l = 0; l < g.L; l++) {
            for (let h = 0; h < g.H; h++) {
                const off = (l * g.H + h) * g.N;
                queryAttn[l][h].set(flatAttn.subarray(off, off + g.N));
            }
        }

        let best = 0;
        if (logits[1] > logits[best]) best = 1;
        if (logits[2] > logits[best]) best = 2;
        return { logits, action: best, queryAttn };
    }

    /**
     * Predict next move & attention maps mapped back into unrotated board (row * n + col).
     * queryCell: optional {x, y} in board coordinates (defaults to snake head).
     */
    async predict(snake, dir, food, queryCell = null, stepsSinceFood = 0) {
        const n = this.cfg.board_size;
        const N = n * n;
        const { board, headIdx, length, stallFrac } = this.encodeBoard(snake, dir, food, stepsSinceFood);

        let queryTokenIdx = headIdx;
        if (queryCell) {
            const [qr, qc] = rotCoord(n, dir, queryCell.y, queryCell.x);
            queryTokenIdx = qr * n + qc;
        }

        const out = this.backend === 'webgpu'
            ? await this.forwardWebGPU(board, headIdx, length, queryTokenIdx, stallFrac)
            : this.forwardJS(board, headIdx, length, queryTokenIdx, stallFrac);

        // Map rotated queryAttn [L][H][N] back into unrotated display coordinates (r * n + c)
        const displayAttn = out.queryAttn.map((layerHeads) =>
            layerHeads.map((rotArr) => {
                const unrot = new Float32Array(N);
                for (let r = 0; r < n; r++) {
                    for (let c = 0; c < n; c++) {
                        const [rr, cc] = rotCoord(n, dir, r, c);
                        unrot[r * n + c] = rotArr[rr * n + cc];
                    }
                }
                return unrot;
            })
        );

        // Softmax probabilities over [left, straight, right]
        const m = Math.max(out.logits[0], out.logits[1], out.logits[2]);
        const e0 = Math.exp(out.logits[0] - m);
        const e1 = Math.exp(out.logits[1] - m);
        const e2 = Math.exp(out.logits[2] - m);
        const s = e0 + e1 + e2;
        const probs = [e0 / s, e1 / s, e2 / s];

        const delta = [-1, 0, 1];
        const absDir = (dir + delta[out.action] + 4) % 4;
        return {
            relAction: out.action,
            absDir,
            logits: out.logits,
            probs,
            attention: displayAttn, // [L][H][400] in unrotated board coords
        };
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { SnakeTransformerAgent, rotCoord };
} else if (typeof window !== 'undefined') {
    window.SnakeTransformerAgent = SnakeTransformerAgent;
    window.rotCoord = rotCoord;
}
