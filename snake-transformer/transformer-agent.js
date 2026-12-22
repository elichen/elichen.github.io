/**
 * Snake Transformer in the browser: WebGPU (batched) with a pure-JS fallback.
 *
 * Matches `perfect_snake/transformer_snake/model.py` for the shipped checkpoint: 400 cell tokens with 11
 * features each on a board turned so the head faces up, axial 2D RoPE, four pre-LN blocks, then
 * concat([head token, mean token]) -> MLP -> left / straight / right.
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

const MAX_BOARDS = 8; // boards per GPU batch; more is not faster per board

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
        if (this.cfg.pos_enc !== 'rope' || this.cfg.obs_version !== 2) throw new Error('Unsupported model config');
        this.inFeatures = 11;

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

        {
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
        };
    }

    /**
     * Board in the network's frame. snake: [{x, y}], head first. dir: 0 up, 1 right, 2 down, 3 left.
     * Codes: -1 food, 0 empty, 1 (tail) .. length (head).
     */
    encodeBoard(snake, dir, food, stepsSinceFood = 0) {
        const n = this.cfg.board_size;
        const N = n * n;
        const L = snake.length;
        const board = new Int16Array(N);
        if (food && L < N) {
            const [fr, fc] = rotCoord(n, dir, food.y, food.x);
            board[fr * n + fc] = -1;
        }
        for (let i = 0; i < L; i++) {
            const [rr, cc] = rotCoord(n, dir, snake[i].y, snake[i].x);
            board[rr * n + cc] = L - i;
        }
        const [hr, hc] = rotCoord(n, dir, snake[0].y, snake[0].x);
        const stallFrac = stepsSinceFood / (Math.max(80 + 4 * L, 2 * N) + 1);
        return { board, headIdx: hr * n + hc, length: L, stallFrac };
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
            outFeats[o + 9] = code > 0 ? code / N : 0.0;
            outFeats[o + 10] = stallFrac;
        }
    }

    /** One board on the CPU. Returns the three logits. */
    forwardJS(board, headIdx, length, stallFrac = 0.0) {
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
            {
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
            for (let h = 0; h < H; h++) {
                const hOff = h * N * Dh;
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
                        const sc = dot * invScale;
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

        return new Float32Array(s.logits);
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

    // WebGPU: all boards of one call go through the network together. Every loop below has a fixed bound.
    // One workgroup handles one cell (or one cell and head) and splits its rows over the threads: with
    // one long thread per cell, a single board took as long as eight.
    async _initWebGPU() {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) throw new Error('No WebGPU adapter');
        const device = await adapter.requestDevice();
        device.pushErrorScope('validation');

        const N = this.cfg.board_size ** 2, D = this.cfg.d_model, H = this.cfg.n_heads, Dh = D / H;
        const M = D * this.cfg.mlp_ratio, F = this.inFeatures, w = this.weights, B = MAX_BOARDS;
        const S = GPUBufferUsage.STORAGE, DST = GPUBufferUsage.COPY_DST;
        const empty = (floats, usage = S) => device.createBuffer({ size: floats * 4, usage });
        const pack = (...arrays) => {
            const out = new Float32Array(arrays.reduce((n, a) => n + a.length, 0));
            let off = 0;
            for (const a of arrays) { out.set(a, off); off += a.length; }
            const b = empty(out.length, S | DST);
            device.queue.writeBuffer(b, 0, out);
            return b;
        };

        const rope = new Float32Array(N * Dh); // cos, sin, cos, sin: one vec4 per two rotated pairs
        for (let i = 0; i < N * Dh / 2; i++) { rope[2 * i] = this.ropeCos[i]; rope[2 * i + 1] = this.ropeSin[i]; }

        const common = `
const N = ${N}u; const F = ${F}u; const D = ${D}u; const D4 = ${D / 4}u; const H = ${H}u; const DH4 = ${Dh / 4}u; const M4 = ${M / 4}u;
struct Params { boards: u32, a: u32, b: u32, c: u32, head: array<vec4<u32>, ${Math.ceil(B / 4)}> };
fn erf4(x: vec4<f32>) -> vec4<f32> {
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return sign(x) * y;
}
fn gelu(x: vec4<f32>) -> vec4<f32> { return 0.5 * x * (1.0 + erf4(x * 0.7071067811865475)); }
`;
        const norm = (x, W, off, out) => `
    { var mean = 0.0; for (var d = 0u; d < D4; d++) { mean += dot(${x}[d], vec4(1.0)); } mean /= f32(D);
    var vr = 0.0; for (var d = 0u; d < D4; d++) { let e = ${x}[d] - mean; vr += dot(e, e); }
    ${out}[t] = (${x}[t] - mean) * inverseSqrt(vr / f32(D) + 1e-5) * ${W}[${off}u + t] + ${W}[${off}u + D4 + t]; }`;
        const pipe = (code) => device.createComputePipeline({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: common + code }), entryPoint: 'main' },
        });
        const P = '@group(0) @binding(0) var<uniform> P: Params;';
        const buf = (i, name, type = 'vec4<f32>', mode = 'read') => `@group(0) @binding(${i}) var<storage, ${mode}> ${name}: array<${type}>;`;

        const pipeInput = pipe(`${P} ${buf(1, 'feats', 'f32')} ${buf(2, 'W', 'f32')} ${buf(3, 'X', 'f32', 'read_write')}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x; if (i >= P.boards * N) { return; }
    for (var d = 0u; d < D; d++) {
        var sum = W[D * F + d];
        for (var k = 0u; k < F; k++) { sum += W[d * F + k] * feats[i * F + k]; }
        X[i * D + d] = sum;
    }
}`);
        // W: ln1 weight, ln1 bias, qkv weight, qkv bias (in vec4s)
        const pipeQkv = pipe(`${buf(1, 'X')} ${buf(2, 'W')} ${buf(3, 'rope')} ${buf(4, 'Q', 'vec4<f32>', 'read_write')} ${buf(5, 'K', 'vec4<f32>', 'read_write')} ${buf(6, 'V', 'vec4<f32>', 'read_write')}
var<workgroup> x: array<vec4<f32>, D4>;
var<workgroup> xn: array<vec4<f32>, D4>;
fn row(r: u32) -> f32 { var s = 0.0; for (var d = 0u; d < D4; d++) { s += dot(W[2u * D4 + r * D4 + d], xn[d]); } return s; }
fn rows(r: u32) -> vec4<f32> { return vec4(row(r), row(r + 1u), row(r + 2u), row(r + 3u)) + W[2u * D4 + 3u * D * D4 + r / 4u]; }
fn turn(v: vec4<f32>, r: vec4<f32>) -> vec4<f32> {
    return vec4(v.x * r.x - v.y * r.y, v.x * r.y + v.y * r.x, v.z * r.z - v.w * r.w, v.z * r.w + v.w * r.z);
}
@compute @workgroup_size(D4) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = w.x;
    x[t] = X[i * D4 + t];
    workgroupBarrier();
    ${norm('x', 'W', 0, 'xn')}
    workgroupBarrier();
    let cell = i % N; let h = t / DH4; let k = t % DH4; let r = t * 4u; let c = rope[cell * DH4 + k];
    let o = (((i / N) * H + h) * N + cell) * DH4 + k;
    Q[o] = turn(rows(r), c); K[o] = turn(rows(D + r), c); V[o] = rows(2u * D + r);
}`);
        const pipeAttn = pipe(`${buf(1, 'Q')} ${buf(2, 'K')} ${buf(3, 'V')} ${buf(4, 'O', 'vec4<f32>', 'read_write')}
const T = 40u; const PER = ${N / 40}u; // threads, and keys per thread
var<workgroup> score: array<f32, N>;
var<workgroup> tops: array<f32, T>;
var<workgroup> sums: array<f32, T>;
var<workgroup> parts: array<array<vec4<f32>, DH4>, T>;
@compute @workgroup_size(T) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = w.x;
    let cell = i % N; let h = (i / N) % H; let board = i / (N * H); let base = (board * H + h) * N * DH4;
    var top = -1e30;
    for (var j = t * PER; j < (t + 1u) * PER; j++) {
        var s = 0.0; for (var k = 0u; k < DH4; k++) { s += dot(Q[base + cell * DH4 + k], K[base + j * DH4 + k]); }
        s *= ${(1 / Math.sqrt(Dh)).toFixed(9)}; score[j] = s; top = max(top, s);
    }
    tops[t] = top;
    workgroupBarrier();
    for (var u = 0u; u < T; u++) { top = max(top, tops[u]); }
    var sum = 0.0; var acc: array<vec4<f32>, DH4>;
    for (var j = t * PER; j < (t + 1u) * PER; j++) {
        let e = exp(score[j] - top); sum += e;
        for (var k = 0u; k < DH4; k++) { acc[k] += e * V[base + j * DH4 + k]; }
    }
    sums[t] = sum;
    for (var k = 0u; k < DH4; k++) { parts[t][k] = acc[k]; }
    workgroupBarrier();
    if (t >= DH4) { return; }
    var total = 0.0; var out = vec4(0.0);
    for (var u = 0u; u < T; u++) { total += sums[u]; out += parts[u][t]; }
    O[(board * N + cell) * D4 + h * DH4 + t] = out / total;
}`);
        // W: proj weight, proj bias, ln2 weight, ln2 bias, fc1 weight, fc1 bias, fc2 weight, fc2 bias (in vec4s)
        const oPb = D * D / 4, oLn = oPb + D / 4, oF1 = oLn + D / 2, oF1b = oF1 + M * D / 4, oF2 = oF1b + M / 4, oF2b = oF2 + D * M / 4;
        const pipeMlp = pipe(`${buf(1, 'O')} ${buf(2, 'W')} ${buf(3, 'X', 'vec4<f32>', 'read_write')}
var<workgroup> o: array<vec4<f32>, D4>;
var<workgroup> x: array<vec4<f32>, D4>;
var<workgroup> xn: array<vec4<f32>, D4>;
var<workgroup> hid: array<vec4<f32>, M4>;
@compute @workgroup_size(D4) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = w.x;
    o[t] = O[i * D4 + t];
    workgroupBarrier();
    var s = X[i * D4 + t] + W[${oPb}u + t];
    for (var d = 0u; d < D4; d++) { let v = o[d]; let a = t * D + d; s += vec4(dot(W[a], v), dot(W[a + D4], v), dot(W[a + 2u * D4], v), dot(W[a + 3u * D4], v)); }
    x[t] = s;
    workgroupBarrier();
    ${norm('x', 'W', oLn, 'xn')}
    workgroupBarrier();
    for (var r = t; r < M4; r += D4) {
        s = W[${oF1b}u + r];
        for (var d = 0u; d < D4; d++) { let v = xn[d]; let a = ${oF1}u + r * D + d; s += vec4(dot(W[a], v), dot(W[a + D4], v), dot(W[a + 2u * D4], v), dot(W[a + 3u * D4], v)); }
        hid[r] = gelu(s);
    }
    workgroupBarrier();
    s = x[t] + W[${oF2b}u + t];
    for (var m = 0u; m < M4; m++) { let v = hid[m]; let a = ${oF2}u + t * 4u * M4 + m; s += vec4(dot(W[a], v), dot(W[a + M4], v), dot(W[a + 2u * M4], v), dot(W[a + 3u * M4], v)); }
    X[i * D4 + t] = s;
}`);
        const pipeNorm = pipe(`${buf(1, 'X')} ${buf(2, 'W')} ${buf(3, 'Y', 'vec4<f32>', 'read_write')}
var<workgroup> x: array<vec4<f32>, D4>;
var<workgroup> xn: array<vec4<f32>, D4>;
@compute @workgroup_size(D4) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = w.x;
    x[t] = X[i * D4 + t];
    workgroupBarrier();
    ${norm('x', 'W', 0, 'xn')}
    Y[i * D4 + t] = xn[t];
}`);
        // W: actor_fc1 weight, bias (in vec4s). A: actor_fc2 weight, bias (floats)
        const pipeActor = pipe(`${P} ${buf(1, 'Y')} ${buf(2, 'W')} ${buf(3, 'A', 'f32')} ${buf(4, 'logits', 'f32', 'read_write')}
var<workgroup> x: array<vec4<f32>, ${D / 2}>;
var<workgroup> g: array<vec4<f32>, D4>;
@compute @workgroup_size(D4) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = w.x;
    x[t] = Y[(i * N + P.head[i / 4u][i % 4u]) * D4 + t];
    var mean = vec4(0.0); for (var c = 0u; c < N; c++) { mean += Y[(i * N + c) * D4 + t]; }
    x[D4 + t] = mean / f32(N);
    workgroupBarrier();
    var s = W[${D * D / 2}u + t];
    for (var d = 0u; d < 2u * D4; d++) { let v = x[d]; let a = t * 2u * D + d; s += vec4(dot(W[a], v), dot(W[a + 2u * D4], v), dot(W[a + 4u * D4], v), dot(W[a + 6u * D4], v)); }
    g[t] = gelu(s);
    workgroupBarrier();
    if (t >= 3u) { return; }
    var out = A[3u * D + t];
    for (var c = 0u; c < D; c++) { out += A[t * D + c] * g[c / 4u][c % 4u]; }
    logits[i * 3u + t] = out;
}`);

        const params = device.createBuffer({ size: 16 + 16 * Math.ceil(B / 4), usage: GPUBufferUsage.UNIFORM | DST });
        const feats = empty(B * N * F, S | DST), X = empty(B * N * D), Y = empty(B * N * D), O = empty(B * N * D);
        const [Q, K, V] = [0, 1, 2].map(() => empty(B * N * D));
        const logits = empty(B * 3, S | GPUBufferUsage.COPY_SRC), read = empty(B * 3, GPUBufferUsage.MAP_READ | DST);
        const ropeBuf = pack(rope);
        // Only the first and the last shader read the params (binding 0).
        const pass = (pipeline, groups, ...buffers) => bind(1, pipeline, groups, buffers);
        const passP = (pipeline, groups, ...buffers) => bind(0, pipeline, groups, [params, ...buffers]);
        const bind = (first, pipeline, groups, buffers) => ({
            pipeline,
            groups,
            group: device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: buffers.map((buffer, i) => ({ binding: i + first, resource: { buffer } })),
            }),
        });
        const passes = [passP(pipeInput, N / 64, feats, pack(w['input_proj.weight'], w['input_proj.bias']), X)];
        for (let l = 0; l < this.cfg.n_layers; l++) {
            const t = (...names) => pack(...names.flatMap((n) => [w[`blocks.${l}.${n}.weight`], w[`blocks.${l}.${n}.bias`]]));
            passes.push(pass(pipeQkv, N, X, t('ln1', 'qkv'), ropeBuf, Q, K, V));
            passes.push(pass(pipeAttn, N * H, Q, K, V, O));
            passes.push(pass(pipeMlp, N, O, t('proj', 'ln2', 'fc1', 'fc2'), X));
        }
        passes.push(pass(pipeNorm, N, X, pack(w['final_ln.weight'], w['final_ln.bias']), Y));
        passes.push(passP(pipeActor, 1, Y, pack(w['actor_fc1.weight'], w['actor_fc1.bias']), pack(w['actor_fc2.weight'], w['actor_fc2.bias']), logits));

        const error = await device.popErrorScope();
        if (error) throw new Error(`WebGPU validation error: ${error.message}`);
        this.gpu = { device, params, feats, logits, read, passes };
    }

    async forwardWebGPU(boards) {
        const g = this.gpu, size = 400 * this.inFeatures, head = new Uint32Array(4 + 4 * Math.ceil(MAX_BOARDS / 4));
        head[0] = boards.length;
        boards.forEach((b, i) => {
            head[4 + i] = b.headIdx;
            this._buildFeaturesInto(b.board, b.headIdx, b.length, this.scratch.feats, b.stallFrac);
            g.device.queue.writeBuffer(g.feats, i * size * 4, this.scratch.feats);
        });
        g.device.queue.writeBuffer(g.params, 0, head);
        const enc = g.device.createCommandEncoder(), pass = enc.beginComputePass();
        for (const p of g.passes) {
            pass.setPipeline(p.pipeline);
            pass.setBindGroup(0, p.group);
            pass.dispatchWorkgroups(Math.ceil(p.groups * boards.length));
        }
        pass.end();
        enc.copyBufferToBuffer(g.logits, 0, g.read, 0, boards.length * 12);
        g.device.queue.submit([enc.finish()]);
        await g.read.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(g.read.getMappedRange().slice(0));
        g.read.unmap();
        return boards.map((_, i) => out.slice(3 * i, 3 * i + 3));
    }

    /** The network's choice on each board (from encodeBoard). At most MAX_BOARDS boards. action: 0 left, 1 straight, 2 right. */
    async run(boards) {
        const all = this.backend === 'webgpu'
            ? await this.forwardWebGPU(boards)
            : boards.map((b) => this.forwardJS(b.board, b.headIdx, b.length, b.stallFrac));
        return all.map((logits) => ({ logits, action: logits.indexOf(Math.max(...logits)) }));
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { SnakeTransformerAgent };
}
