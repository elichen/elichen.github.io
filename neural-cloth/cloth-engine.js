// WebGPU inference for the Multigrid V-Cycle Cloth Graph Network (ClothNetV2, train/mgn_v2.py).
//
// One step() advances the cloth one frame (1/60 s) on the GPU:
//   1. find "world" edges: vertices within WORLD_R in space but far apart on the cloth
//   2. encode vertices (2-step velocity history, gripper, table, nearest obstacle, material, wind,
//      local surface normal, discrete Laplacian curvature, normal airflow, border flag, and nearest
//      held/contact vertices) and edges on all 4 multigrid levels (strides 1, 2, 4, 8) + world edges
//   3. run the Geometric Multigrid V-cycle:
//        down L0 -> restrict -> L1 -> restrict -> L2 -> restrict -> global L3
//        -> prolong residual -> L2 -> prolong residual -> L1 -> prolong residual -> L0
//   4. decode non-gravitational acceleration residual, apply ballistic Verlet gravity step,
//      push vertices out of obstacles, apply grippers
//
// MLP kernels keep a tile of ROWS rows in workgroup memory and give each of the 128 threads one
// output column. Edge lists are CSR (grouped by receiver).

const ROWS = 16;
const L = 128;
const SLOTS = 4; // position ring: x_{t-2}, x_{t-1}, x_t, x_{t+1}
const MAX_GRIPS = 15;
const MAX_GRIP_K = 4;
const UP_K = 4;
const DOWN_K = 9;
const VF_K = 6;
const VF_ITERS = 5;
const VF_H_SEP = 0.005;
const VF_DETECT_R = 0.016;
const VF_SOR = 0.6;
const VF_MAX_STEP = 0.0025;
const VF_SCALE = 1000000.0;

// ---------------------------------------------------------------- graph (mirrors mgn_v2.graph_tables)

export function gridMesh(nx, ny) {
  const vid = (i, j) => i * ny + j;
  const tris = [];
  for (let i = 0; i < nx - 1; i++) {
    for (let j = 0; j < ny - 1; j++) {
      const a = vid(i, j), b = vid(i + 1, j), c = vid(i + 1, j + 1), d = vid(i, j + 1);
      if ((i + j) % 2 === 0) tris.push(a, b, c, a, c, d);
      else tris.push(a, b, d, b, c, d);
    }
  }
  const edges = new Set();
  for (let t = 0; t < tris.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const p = tris[t + k], q = tris[t + ((k + 1) % 3)];
      edges.add(p < q ? p * 1e6 + q : q * 1e6 + p);
    }
  }
  const edgeList = [...edges].map((e) => [Math.floor(e / 1e6), e % 1e6]);
  return { nx, ny, n: nx * ny, tris: new Uint32Array(tris), edges: edgeList };
}

function coarseAxis(n, s) {
  const idx = [];
  for (let i = 0; i < n; i += s) idx.push(i);
  if (idx[idx.length - 1] !== n - 1) idx.push(n - 1);
  return idx;
}

function axisInterp(fineAx, coarseAx) {
  const out = [];
  let ci = 0;
  const nc = coarseAx.length;
  for (const x of fineAx) {
    while (ci + 1 < nc - 1 && coarseAx[ci + 1] < x) ci++;
    if (x === coarseAx[ci]) {
      out.push([ci, ci, 0]);
    } else if (ci + 1 < nc && x === coarseAx[ci + 1]) {
      out.push([ci + 1, ci + 1, 0]);
    } else {
      const c0 = ci, c1 = Math.min(ci + 1, nc - 1);
      const span = Math.max(1, coarseAx[c1] - coarseAx[c0]);
      out.push([c0, c1, (x - coarseAx[c0]) / span]);
    }
  }
  return out;
}

// Per level: global vertex ids (nodes), local CSR edges (send/recv), and inter-level R/P stencils.
export function buildGraph(mesh, strides) {
  const { nx, ny, n } = mesh;
  const axes = strides.map((s) => [coarseAxis(nx, s), coarseAxis(ny, s)]);
  const levels = [];

  // Level 0: fine mesh (local idx == global vertex id)
  const nb0 = Array.from({ length: n }, () => []);
  for (const [a, b] of mesh.edges) {
    nb0[a].push(b);
    nb0[b].push(a);
  }
  levels.push({ nodes: Array.from({ length: n }, (_, i) => i), nbrs: nb0, stride: strides[0] });

  // Coarse levels 1..L-1: local node indices 0..m-1, 8-neighborhood on strided grid
  for (let l = 1; l < strides.length; l++) {
    const [I, J] = axes[l];
    const ni = I.length, nj = J.length;
    const nodes = [];
    const nbrs = [];
    for (let a = 0; a < ni; a++) {
      for (let b = 0; b < nj; b++) {
        nodes.push(I[a] * ny + J[b]);
        const list = [];
        for (let da = -1; da <= 1; da++) {
          for (let db = -1; db <= 1; db++) {
            const na = a + da, nb = b + db;
            if ((da || db) && na >= 0 && na < ni && nb >= 0 && nb < nj) {
              list.push(na * nj + nb);
            }
          }
        }
        nbrs.push(list);
      }
    }
    levels.push({ nodes, nbrs, stride: strides[l] });
  }

  const built = levels.map((lv) => {
    const count = lv.nodes.length;
    const rowStart = new Uint32Array(count + 1);
    const send = [], recv = [], sendVid = [], recvVid = [];
    lv.nbrs.forEach((list, r) => {
      rowStart[r] = send.length;
      for (const s of list) {
        send.push(s);
        recv.push(r);
        sendVid.push(lv.nodes[s]);
        recvVid.push(lv.nodes[r]);
      }
    });
    rowStart[count] = send.length;
    return {
      nodes: new Uint32Array(lv.nodes),
      rowStart,
      send: new Uint32Array(send),
      recv: new Uint32Array(recv),
      sendVid: new Uint32Array(sendVid),
      recvVid: new Uint32Array(recvVid),
      count,
      edges: send.length,
      stride: lv.stride,
    };
  });

  // Inter-level prolongation (l+1 -> l) and full-weighting restriction (l -> l+1)
  const transfers = [];
  for (let l = 0; l < strides.length - 1; l++) {
    const [If, Jf] = axes[l];
    const [Ic, Jc] = axes[l + 1];
    const nif = If.length, njf = Jf.length;
    const nic = Ic.length, njc = Jc.length;
    const nf = nif * njf, nc = nic * njc;
    const ai = axisInterp(If, Ic);
    const aj = axisInterp(Jf, Jc);
    const upIdx = new Uint32Array(nf * UP_K);
    const upW = new Float32Array(nf * UP_K);
    const downAcc = Array.from({ length: nc }, () => new Map());

    for (let fa = 0; fa < nif; fa++) {
      const [ca0, ca1, wa] = ai[fa];
      for (let fb = 0; fb < njf; fb++) {
        const [cb0, cb1, wb] = aj[fb];
        const r = fa * njf + fb;
        const corners = [
          [ca0 * njc + cb0, (1 - wa) * (1 - wb)],
          [ca1 * njc + cb0, wa * (1 - wb)],
          [ca0 * njc + cb1, (1 - wa) * wb],
          [ca1 * njc + cb1, wa * wb],
        ];
        const merged = new Map();
        for (const [c, w] of corners) {
          if (w > 0) merged.set(c, (merged.get(c) || 0) + w);
        }
        const sorted = [...merged.entries()].sort((a, b) => a[0] - b[0]);
        sorted.forEach(([c, w], slot) => {
          upIdx[r * UP_K + slot] = c;
          upW[r * UP_K + slot] = w;
          downAcc[c].set(r, (downAcc[c].get(r) || 0) + w);
        });
      }
    }

    const downIdx = new Uint32Array(nc * DOWN_K);
    const downW = new Float32Array(nc * DOWN_K);
    for (let c = 0; c < nc; c++) {
      const items = [...downAcc[c].entries()].sort((a, b) => a[0] - b[0]);
      let tot = 0;
      for (const [, w] of items) tot += w;
      items.forEach(([r, w], slot) => {
        downIdx[c * DOWN_K + slot] = r;
        downW[c * DOWN_K + slot] = w / tot;
      });
    }
    transfers.push({ nf, nc, upIdx, upW, downIdx, downW });
  }

  // Per-vertex tangent indices [i-, i+, j-, j+], border indicator, and fine degree
  const tanIdx = new Uint32Array(n * 4);
  const border = new Float32Array(n);
  const deg = new Float32Array(n);
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      const v = i * ny + j;
      tanIdx[4 * v] = Math.max(i - 1, 0) * ny + j;
      tanIdx[4 * v + 1] = Math.min(i + 1, nx - 1) * ny + j;
      tanIdx[4 * v + 2] = i * ny + Math.max(j - 1, 0);
      tanIdx[4 * v + 3] = i * ny + Math.min(j + 1, ny - 1);
      border[v] = 0.5 * ((i === 0 || i === nx - 1 ? 1 : 0) + (j === 0 || j === ny - 1 ? 1 : 0));
      deg[v] = nb0[v].length;
    }
  }

  return { levels: built, transfers, tanIdx, border, deg };
}

// ---------------------------------------------------------------- engine

export class ClothEngine {
  static async create(device, meta, weights) {
    const e = new ClothEngine();
    e.device = device;
    e.meta = meta;
    e.off = {};
    for (const t of meta.tensors) e.off[t.name] = t.offset;
    const cfg = meta.config;
    if (meta.version !== 2) throw new Error(`cloth engine expects v2 model (got ${meta.version || 1})`);
    if (cfg.latent !== L || cfg.hidden !== L || cfg.mlp_layers !== 2) {
      throw new Error('cloth engine expects latent = hidden = 128, mlp_layers = 2');
    }
    if (!(meta.grip_k <= MAX_GRIP_K)) throw new Error('cloth engine grip_k exceeds MAX_GRIP_K');
    e.nodeIn = meta.node_in;
    e.edgeIn = meta.edge_in;
    e.worldIn = meta.world_in;
    e.downSteps = cfg.down_steps;
    e.botSteps = cfg.bot_steps;
    e.upSteps = cfg.up_steps;
    e.selfContact = true;
    e.W = device.createBuffer({ size: weights.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(e.W, 0, weights);
    return e;
  }

  async setCloth(nx, ny) {
    const d = this.device;
    const meta = this.meta;
    this.mesh = gridMesh(nx, ny);
    const built = buildGraph(this.mesh, meta.strides);
    this.graph = built.levels;
    this.transfers = built.transfers;
    const n = (this.n = this.mesh.n);
    this.head = 2;
    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;
    const mk = (bytes, usage = S) => d.createBuffer({ size: Math.max(16, bytes), usage });
    const upload = (arr, usage = S) => {
      const b = mk(arr.byteLength, usage | CD);
      d.queue.writeBuffer(b, 0, arr);
      return b;
    };
    const rest = new Float32Array(n * 2);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      rest[2 * (i * ny + j)] = i * meta.spacing;
      rest[2 * (i * ny + j) + 1] = j * meta.spacing;
    }
    const restMeta = new Float32Array(n * 4);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const v = i * ny + j;
      restMeta[4 * v] = i * meta.spacing;
      restMeta[4 * v + 1] = j * meta.spacing;
      restMeta[4 * v + 2] = built.border[v];
      restMeta[4 * v + 3] = built.deg[v];
    }
    this.rest = rest;
    const WK = meta.world_k;
    const maxEw = n * WK;
    const maxE = Math.max(...this.graph.map((g) => g.edges));
    this.triCount = this.mesh.tris.length / 3;
    this.buf = {
      pos: mk(SLOTS * n * 16, S | CD | CS | GPUBufferUsage.VERTEX),
      kin: mk(n * 16, S | CD),
      held: mk(n * 4, S | CD),
      grips: mk((1 + MAX_GRIPS) * 4, GPUBufferUsage.UNIFORM | CD),
      flags: mk(n * 4),
      rest: upload(rest),
      restMeta: upload(restMeta),
      tanIdx: upload(built.tanIdx),
      tris: upload(this.mesh.tris),
      triLo: mk(this.triCount * 16),
      triHi: mk(this.triCount * 16),
      vfPos: mk(n * 16),
      vfList: mk(n * VF_K * 8),
      vfDelta: mk(n * 16),
      vfTouched: mk(n * 4, S | CS),
      nodeGeom: mk(n * 2 * 16),
      nodeFeats: mk(n * this.nodeIn * 4),
      scene: mk(64, GPUBufferUsage.UNIFORM | CD),
      obs: mk(96 * 4, S | CD),
      st: mk(16, S | CD | CS),
      wCnt: mk(n * 4),
      wNbr: mk(n * WK * 4),
      wRow: mk((n + 1) * 4),
      wSend: mk(maxEw * 4),
      wRecv: mk(maxEw * 4),
      wIndirect: mk(16, S | GPUBufferUsage.INDIRECT),
      ps: mk(n * L * 4),
      pr: mk(n * L * 4),
      psw: mk(n * L * 4),
      prw: mk(n * L * 4),
      enew: mk(maxE * L * 4),
      ew: mk(maxEw * L * 4),
      ewnew: mk(maxEw * L * 4),
      acc: mk(n * 16, S | CS),
      lv: this.graph.map((g, l) => ({
        rowStart: upload(g.rowStart),
        send: upload(g.send),
        recv: upload(g.recv),
        sendVid: upload(g.sendVid),
        recvVid: upload(g.recvVid),
        v: mk(g.count * L * 4),
        vIn: l > 0 ? mk(g.count * L * 4) : null,
        e: mk(g.edges * L * 4),
      })),
      tr: this.transfers.map((tr) => ({
        upIdx: upload(tr.upIdx),
        upW: upload(tr.upW),
        downIdx: upload(tr.downIdx),
        downW: upload(tr.downW),
      })),
    };
    d.queue.writeBuffer(this.buf.st, 0, new Uint32Array([this.head, 0, 0, 0]));
    this.setScene({ kb: 3e-6, mu: 0.5, wind: [0, 0, 0] });
    this.setObstacles({ spheres: [], capsules: [] });
    await this.buildPipelines();
  }

  // ---------------------------------------------------------------- WGSL helpers

  common() {
    const m = this.meta;
    const s = m.stats;
    const v3 = (a) => `vec3f(${a[0]}, ${a[1]}, ${a[2]})`;
    const gDt2 = m.gravity_y * m.frame_dt * m.frame_dt;
    return /* wgsl */ `
const L = 128u;
const ROWS = ${ROWS}u;
const N = ${this.n}u;
const WK = ${m.world_k}u;
const WORLD_R = ${m.world_r};
const SELF_THICK = ${m.self_thick};
const SELF_EXCL = ${m.self_exclude};
const D_CLIP = ${m.d_clip};
const OBS_OFFSET = ${m.obs_offset};
const SPACING = ${m.spacing};
const GRIP_K = ${m.grip_k}u;
const GRIP_SCALE = ${m.grip_scale};
const CONTACT_D = ${m.contact_d};
const FRAME_DT = ${m.frame_dt};
const WIND_SCALE = ${m.wind_scale};
const G_DT2_Y = ${gDt2};
const VEL_MEAN = ${v3(s.vel_mean)};
const VEL_STD = ${v3(s.vel_std)};
const ACC_MEAN = ${v3(s.acc_mean)};
const ACC_STD = ${v3(s.acc_std)};
struct Scene { kbFeat: f32, mu: f32, pad0: f32, pad1: f32, wind: vec4f };
struct St { head: u32, EW: u32, pad0: u32, pad1: u32 };
fn prev2Slot(h: u32) -> u32 { return (h + ${SLOTS - 2}u) % ${SLOTS}u; }
fn prevSlot(h: u32) -> u32 { return (h + ${SLOTS - 1}u) % ${SLOTS}u; }
fn nextSlot(h: u32) -> u32 { return (h + 1u) % ${SLOTS}u; }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
`;
  }

  obstacleWGSL() {
    return /* wgsl */ `
struct Hit { d: f32, n: vec3f, v: vec3f };
fn nearestObstacle(p: vec3f, base: u32) -> Hit {
  var best = Hit(1e9, vec3f(0.0), vec3f(0.0));
  for (var k = 0u; k < 2u; k++) {
    let o = base + k * 8u;
    if (obs[o + 7u] > 0.0) {
      let c = vec3f(obs[o], obs[o + 1u], obs[o + 2u]);
      let dv = p - c;
      let dist = sqrt(dot(dv, dv) + 1e-20);
      let dd = dist - obs[o + 3u] - OBS_OFFSET;
      if (dd < best.d) { best = Hit(dd, dv / dist, vec3f(obs[o + 4u], obs[o + 5u], obs[o + 6u])); }
    }
  }
  for (var k = 0u; k < 2u; k++) {
    let o = base + 16u + k * 16u;
    if (obs[o + 7u] > 0.0) {
      let a = vec3f(obs[o], obs[o + 1u], obs[o + 2u]);
      let b = vec3f(obs[o + 4u], obs[o + 5u], obs[o + 6u]);
      let ab = b - a;
      let t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-12), 0.0, 1.0);
      let dq = p - (a + t * ab);
      let dist = sqrt(dot(dq, dq) + 1e-20);
      let dd = dist - obs[o + 3u] - OBS_OFFSET;
      let va = vec3f(obs[o + 8u], obs[o + 9u], obs[o + 10u]);
      let vb = vec3f(obs[o + 12u], obs[o + 13u], obs[o + 14u]);
      if (dd < best.d) { best = Hit(dd, dq / dist, va + t * (vb - va)); }
    }
  }
  return best;
}
`;
  }

  tiles() {
    return /* wgsl */ `
var<workgroup> ta: array<f32, ${ROWS * L}>;
var<workgroup> tb: array<f32, ${ROWS * L}>;
`;
  }

  matmul(src, woff, dims = L) {
    return `for (var i = 0u; i < ${dims}u; i++) {
    let w = W[${woff}u + i * L + t];
    for (var r = 0u; r < ROWS; r++) { acc[r] += ${src}[r * L + i] * w; }
  }`;
  }

  initAcc(boff) {
    return `var acc: array<f32, ${ROWS}>;
  { let b = W[${boff}u + t]; for (var r = 0u; r < ROWS; r++) { acc[r] = b; } }`;
  }

  dense(src, dst, prefix, layer, act = true) {
    const o = this.off;
    return `{
  ${this.initAcc(o[`${prefix}.l${layer}.b`])}
  ${this.matmul(src, o[`${prefix}.l${layer}.w`])}
  workgroupBarrier();
  for (var r = 0u; r < ROWS; r++) { ${dst}[r * L + t] = ${act ? 'silu(acc[r])' : 'acc[r]'}; }
  workgroupBarrier();
}`;
  }

  lnStats(src, scratch) {
    return `if (t < ROWS) {
    var m = 0.0;
    for (var i = 0u; i < L; i++) { m += ${src}[t * L + i]; }
    m /= 128.0;
    var v = 0.0;
    for (var i = 0u; i < L; i++) { let d = ${src}[t * L + i] - m; v += d * d; }
    ${scratch}[t * 2u] = m;
    ${scratch}[t * 2u + 1u] = inverseSqrt(v / 128.0 + 1e-5);
  }
  workgroupBarrier();`;
  }

  lnApply(prefix, r, src, scratch) {
    const o = this.off;
    return `((${src}[${r} * L + t] - ${scratch}[${r} * 2u]) * ${scratch}[${r} * 2u + 1u] * W[${o[`${prefix}.ln.g`]}u + t] + W[${o[`${prefix}.ln.b`]}u + t])`;
  }

  encoder(prefix, dims) {
    const o = this.off;
    return `{
    ${this.initAcc(o[`${prefix}.l0.b`])}
    ${this.matmul('ta', o[`${prefix}.l0.w`], dims)}
    workgroupBarrier();
    for (var r = 0u; r < ROWS; r++) { tb[r * L + t] = silu(acc[r]); }
    workgroupBarrier();
  }
  ${this.dense('tb', 'ta', prefix, 1)}
  ${this.dense('ta', 'tb', prefix, 2, false)}
  ${this.lnStats('tb', 'ta')}`;
  }

  // ---------------------------------------------------------------- kernels

  srcWorldSearch() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> rest: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> wCnt: array<u32>;
@group(0) @binding(4) var<storage, read_write> wNbr: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= N) { return; }
  let base = st.head * N;
  let p = pos[base + i].xyz;
  let ri = rest[i];
  var bd: array<f32, ${this.meta.world_k}>;
  var bj: array<u32, ${this.meta.world_k}>;
  var cnt = 0u;
  for (var j = 0u; j < N; j++) {
    let dv = pos[base + j].xyz - p;
    let d2 = dot(dv, dv);
    let dr = rest[j] - ri;
    if (d2 < WORLD_R * WORLD_R && dot(dr, dr) > SELF_EXCL * SELF_EXCL) {
      var k = min(cnt, WK - 1u);
      if (cnt < WK || d2 < bd[WK - 1u]) {
        while (k > 0u && bd[k - 1u] > d2) {
          bd[k] = bd[k - 1u];
          bj[k] = bj[k - 1u];
          k--;
        }
        bd[k] = d2;
        bj[k] = j;
        cnt = min(cnt + 1u, WK);
      }
    }
  }
  wCnt[i] = cnt;
  for (var k = 0u; k < cnt; k++) { wNbr[i * WK + k] = bj[k]; }
}`;
  }

  srcWorldScan() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read> wCnt: array<u32>;
@group(0) @binding(1) var<storage, read_write> wRow: array<u32>;
@group(0) @binding(2) var<storage, read_write> st: St;
@group(0) @binding(3) var<storage, read_write> ind: array<u32>;
var<workgroup> part: array<u32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) {
  let per = (N + 255u) / 256u;
  let a = min(t * per, N);
  let b = min(a + per, N);
  var s = 0u;
  for (var i = a; i < b; i++) { s += wCnt[i]; }
  part[t] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var v = 0u;
    if (t >= off) { v = part[t - off]; }
    workgroupBarrier();
    part[t] += v;
    workgroupBarrier();
  }
  var run = 0u;
  if (t > 0u) { run = part[t - 1u]; }
  for (var i = a; i < b; i++) { wRow[i] = run; run += wCnt[i]; }
  if (t == 255u) {
    wRow[N] = part[255];
    st.EW = part[255];
    ind[0] = max((part[255] + ROWS - 1u) / ROWS, 1u);
    ind[1] = 1u;
    ind[2] = 1u;
  }
}`;
  }

  srcWorldWrite() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read> wCnt: array<u32>;
@group(0) @binding(1) var<storage, read> wNbr: array<u32>;
@group(0) @binding(2) var<storage, read> wRow: array<u32>;
@group(0) @binding(3) var<storage, read_write> wSend: array<u32>;
@group(0) @binding(4) var<storage, read_write> wRecv: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= N) { return; }
  for (var k = 0u; k < wCnt[i]; k++) {
    wSend[wRow[i] + k] = wNbr[i * WK + k];
    wRecv[wRow[i] + k] = i;
  }
}`;
  }

  srcFlags() {
    return `${this.common()}${this.obstacleWGSL()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> held: array<u32>;
@group(0) @binding(3) var<storage, read> obs: array<f32>;
@group(0) @binding(4) var<storage, read_write> flags: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= N) { return; }
  let h = held[i] != 0u;
  let touching = !h && nearestObstacle(pos[st.head * N + i].xyz, 0u).d < CONTACT_D;
  flags[i] = select(0u, 1u, h) | select(0u, 2u, touching);
}`;
  }

  // Pass 1 of node encoding: pure-geometry surface normal, Laplacian curvature, normal airflow. (7 storage bufs)
  srcNodeGeom() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> tanIdx: array<u32>;
@group(0) @binding(3) var<storage, read> restMeta: array<vec4f>;
@group(0) @binding(4) var<storage, read> rowStart0: array<u32>;
@group(0) @binding(5) var<storage, read> send0: array<u32>;
@group(0) @binding(6) var<storage, read_write> nodeGeom: array<vec4f>;
@group(0) @binding(7) var<uniform> scene: Scene;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  if (row >= N) { return; }
  let h = st.head;
  let hBase = h * N;
  let x0 = pos[hBase + row].xyz;
  let x1 = pos[prevSlot(h) * N + row].xyz;
  let ti = pos[hBase + tanIdx[4u * row + 1u]].xyz - pos[hBase + tanIdx[4u * row]].xyz;
  let tj = pos[hBase + tanIdx[4u * row + 3u]].xyz - pos[hBase + tanIdx[4u * row + 2u]].xyz;
  let nRaw = cross(tj, ti);
  let nSurf = nRaw / sqrt(dot(nRaw, nRaw) + 1e-12);
  var lapSum = vec3f(0.0);
  for (var ei = rowStart0[row]; ei < rowStart0[row + 1u]; ei++) {
    lapSum += (pos[hBase + send0[ei]].xyz - x0) / SPACING;
  }
  let degVal = max(restMeta[row].w, 1.0);
  let lap = lapSum / degVal;
  let vMps = (x0 - x1) / FRAME_DT;
  let windMps = scene.wind.xyz * WIND_SCALE;
  let vnWind = clamp(dot(vMps - windMps, nSurf) / WIND_SCALE, -4.0, 4.0);
  nodeGeom[2u * row] = vec4f(nSurf, vnWind);
  nodeGeom[2u * row + 1u] = vec4f(lap, restMeta[row].z);
}`;
  }

  // Pass 2 of node encoding: pack all 52 node features into nodeFeats. (8 storage bufs + 2 uniforms)
  srcNodeFeats() {
    return `${this.common()}${this.obstacleWGSL()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> kin: array<vec4f>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> obs: array<f32>;
@group(0) @binding(5) var<storage, read> restMeta: array<vec4f>;
@group(0) @binding(6) var<storage, read> nodeGeom: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> outF: array<f32>;
@group(0) @binding(8) var<uniform> scene: Scene;
@group(0) @binding(9) var<uniform> grips: array<vec4u, ${(1 + MAX_GRIPS) / 4}>;
fn grip(k: u32) -> u32 { return grips[k / 4u][k % 4u]; }
struct Near { keys: array<u32, ${MAX_GRIP_K}>, ids: array<u32, ${MAX_GRIP_K}> };
fn emptyNear() -> Near {
  var nr: Near;
  for (var s = 0u; s < GRIP_K; s++) { nr.keys[s] = 0xffffffffu; }
  return nr;
}
fn insertNear(nr: ptr<function, Near>, cell: vec2i, v: u32) {
  let dc = vec2i(round(restMeta[v].xy / SPACING)) - cell;
  var key = u32(dc.x * dc.x + dc.y * dc.y) * 1024u + v;
  var id = v;
  for (var s = 0u; s < GRIP_K; s++) {
    if (key < (*nr).keys[s]) {
      let tk = (*nr).keys[s]; let ti = (*nr).ids[s];
      (*nr).keys[s] = key; (*nr).ids[s] = id;
      key = tk; id = ti;
    }
  }
}
fn writeNear(q0: u32, nr: Near, x0: vec3f, h: u32) {
  for (var s = 0u; s < GRIP_K; s++) {
    let q = q0 + 5u * s;
    if (nr.keys[s] != 0xffffffffu) {
      let off = (pos[h * N + nr.ids[s]].xyz - x0) / GRIP_SCALE;
      outF[q] = 1.0;
      outF[q + 1u] = off.x; outF[q + 2u] = off.y; outF[q + 3u] = off.z;
      outF[q + 4u] = sqrt(f32(nr.keys[s] / 1024u)) * SPACING / GRIP_SCALE;
    } else {
      for (var c = 0u; c < 5u; c++) { outF[q + c] = 0.0; }
    }
  }
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  if (row >= N) { return; }
  let h = st.head;
  let x0 = pos[h * N + row].xyz;
  let x1 = pos[prevSlot(h) * N + row].xyz;
  let x2 = pos[prev2Slot(h) * N + row].xyz;
  let isHeld = (flags[row] & 1u) != 0u;
  let o = row * ${this.nodeIn}u;
  let v0 = (x0 - x1 - VEL_MEAN) / VEL_STD;
  let v1 = (x1 - x2 - VEL_MEAN) / VEL_STD;
  outF[o] = v0.x; outF[o + 1u] = v0.y; outF[o + 2u] = v0.z;
  outF[o + 3u] = v1.x; outF[o + 4u] = v1.y; outF[o + 5u] = v1.z;
  outF[o + 6u] = select(1.0, 0.0, isHeld);
  outF[o + 7u] = select(0.0, 1.0, isHeld);
  var k = vec3f(0.0);
  if (isHeld) { k = (kin[row].xyz - x0) / VEL_STD; }
  outF[o + 8u] = k.x; outF[o + 9u] = k.y; outF[o + 10u] = k.z;
  outF[o + 11u] = clamp((x0.y - OBS_OFFSET) / D_CLIP, -0.5, 1.0);
  let hit = nearestObstacle(x0, 0u);
  let near = hit.d < D_CLIP;
  outF[o + 12u] = clamp(hit.d / D_CLIP, -1.0, 1.0);
  let nn = select(vec3f(0.0), hit.n, near);
  let nv = select(vec3f(0.0), hit.v * FRAME_DT / VEL_STD, near);
  outF[o + 13u] = nn.x; outF[o + 14u] = nn.y; outF[o + 15u] = nn.z;
  outF[o + 16u] = nv.x; outF[o + 17u] = nv.y; outF[o + 18u] = nv.z;
  outF[o + 19u] = scene.kbFeat;
  outF[o + 20u] = scene.mu;
  outF[o + 21u] = scene.wind.x; outF[o + 22u] = scene.wind.y; outF[o + 23u] = scene.wind.z;
  let g0 = nodeGeom[2u * row];
  let g1 = nodeGeom[2u * row + 1u];
  outF[o + 24u] = g0.x; outF[o + 25u] = g0.y; outF[o + 26u] = g0.z;
  outF[o + 27u] = g1.x; outF[o + 28u] = g1.y; outF[o + 29u] = g1.z;
  outF[o + 30u] = g0.w;
  outF[o + 31u] = g1.w;
  let cell = vec2i(round(restMeta[row].xy / SPACING));
  var nh = emptyNear();
  for (var gi = 0u; gi < grip(0u); gi++) { insertNear(&nh, cell, grip(1u + gi)); }
  writeNear(o + 32u, nh, x0, h);
  var nc = emptyNear();
  for (var j = 0u; j < N; j++) { if ((flags[j] & 2u) != 0u) { insertNear(&nc, cell, j); } }
  writeNear(o + 32u + 5u * GRIP_K, nc, x0, h);
}`;
  }

  // Pass 3 of node encoding: encode nodeFeats via MLP + LayerNorm into V. (3 storage bufs)
  srcEncodeNodes() {
    return `${this.common()}${this.tiles()}
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> inF: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<f32>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * ROWS;
  if (t < ${this.nodeIn}u) {
    for (var r = 0u; r < ROWS; r++) {
      let row = min(base + r, N - 1u);
      ta[r * L + t] = inF[row * ${this.nodeIn}u + t];
    }
  }
  workgroupBarrier();
  ${this.encoder('enc_node', this.nodeIn)}
  for (var r = 0u; r < ROWS; r++) {
    let row = base + r;
    if (row < N) { V[row * L + t] = ${this.lnApply('enc_node', 'r', 'tb', 'ta')}; }
  }
}`;
  }

  srcEncodeEdges(l) {
    const world = l === 'world';
    const scale = world ? 'WORLD_R' : `${this.graph[l].stride}.0 * SPACING`;
    const count = world ? 'st.EW' : `${this.graph[l].edges}u`;
    const dims = world ? this.worldIn : this.edgeIn;
    return `${this.common()}${this.tiles()}
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: St;
@group(0) @binding(3) var<storage, read> sendVid: array<u32>;
@group(0) @binding(4) var<storage, read> recvVid: array<u32>;
@group(0) @binding(5) var<storage, read_write> E: array<f32>;
${world ? '' : '@group(0) @binding(6) var<storage, read> rest: array<vec2f>;'}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * ROWS;
  let nE = ${count};
  if (base >= nE) { return; }
  if (t < ROWS) {
    let row = min(base + t, nE - 1u);
    let s = sendVid[row];
    let r = recvVid[row];
    let h0 = st.head * N;
    let h1 = prevSlot(st.head) * N;
    let x0s = pos[h0 + s].xyz;
    let x0r = pos[h0 + r].xyz;
    let vs = x0s - pos[h1 + s].xyz;
    let vr = x0r - pos[h1 + r].xyz;
    let dv = (vs - vr) / VEL_STD;
    let o = t * L;
    ${world ? `
    let dxRaw = x0s - x0r;
    let lxRaw = sqrt(dot(dxRaw, dxRaw) + 1e-12);
    let dx = dxRaw / WORLD_R;
    ta[o] = dx.x; ta[o + 1u] = dx.y; ta[o + 2u] = dx.z;
    ta[o + 3u] = lxRaw / WORLD_R;
    ta[o + 4u] = (lxRaw - SELF_THICK) / WORLD_R;
    ta[o + 5u] = dv.x; ta[o + 6u] = dv.y; ta[o + 7u] = dv.z;` : `
    let u = (rest[s] - rest[r]) / (${scale});
    let lu = sqrt(dot(u, u) + 1e-12);
    let dx = (x0s - x0r) / (${scale});
    let lx = sqrt(dot(dx, dx) + 1e-12);
    ta[o] = u.x; ta[o + 1u] = u.y; ta[o + 2u] = lu;
    ta[o + 3u] = dx.x; ta[o + 4u] = dx.y; ta[o + 5u] = dx.z; ta[o + 6u] = lx;
    ta[o + 7u] = (lx / lu - 1.0) * 10.0;
    ta[o + 8u] = dv.x; ta[o + 9u] = dv.y; ta[o + 10u] = dv.z;`}
  }
  workgroupBarrier();
  ${this.encoder(world ? 'enc_world' : `enc_edge${l}`, dims)}
  for (var r = 0u; r < ROWS; r++) {
    let row = base + r;
    if (row < nE) { E[row * L + t] = ${this.lnApply(world ? 'enc_world' : `enc_edge${l}`, 'r', 'tb', 'ta')}; }
  }
}`;
  }

  srcRestrict(l) {
    const nc = this.transfers[l].nc;
    return `${this.common()}
@group(0) @binding(0) var<storage, read> Vf: array<f32>;
@group(0) @binding(1) var<storage, read> downIdx: array<u32>;
@group(0) @binding(2) var<storage, read> downW: array<f32>;
@group(0) @binding(3) var<storage, read_write> Vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> VcIn: array<f32>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let c = wg.x;
  if (c >= ${nc}u) { return; }
  var s = 0.0;
  let base = c * ${DOWN_K}u;
  for (var k = 0u; k < ${DOWN_K}u; k++) {
    let w = downW[base + k];
    if (w > 0.0) { s += w * Vf[downIdx[base + k] * L + t]; }
  }
  Vc[c * L + t] = s;
  VcIn[c * L + t] = s;
}`;
  }

  srcProlong(l) {
    const nf = this.transfers[l].nf;
    return `${this.common()}
@group(0) @binding(0) var<storage, read> Vc: array<f32>;
@group(0) @binding(1) var<storage, read> VcIn: array<f32>;
@group(0) @binding(2) var<storage, read> upIdx: array<u32>;
@group(0) @binding(3) var<storage, read> upW: array<f32>;
@group(0) @binding(4) var<storage, read_write> Vf: array<f32>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let r = wg.x;
  if (r >= ${nf}u) { return; }
  var s = 0.0;
  let base = r * ${UP_K}u;
  for (var k = 0u; k < ${UP_K}u; k++) {
    let w = upW[base + k];
    if (w > 0.0) {
      let c = upIdx[base + k];
      s += w * (Vc[c * L + t] - VcIn[c * L + t]);
    }
  }
  Vf[r * L + t] += s;
}`;
  }

  srcProj(prefix, lvl) {
    const count = this.graph[lvl].count;
    const w = this.off[`${prefix}.edge.l0.w`];
    const hasW = lvl === 0;
    const ww = hasW ? this.off[`${prefix}.world.l0.w`] : 0;
    const part = (woff, out) => `{
    var acc: array<f32, ${ROWS}>;
    ${this.matmul('ta', woff)}
    for (var r = 0u; r < ROWS; r++) { if (base + r < ${count}u) { ${out}[(base + r) * L + t] = acc[r]; } }
  }`;
    return `${this.common()}${this.tiles()}
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> PS: array<f32>;
@group(0) @binding(3) var<storage, read_write> PR: array<f32>;
${hasW ? `@group(0) @binding(4) var<storage, read_write> PSW: array<f32>;
@group(0) @binding(5) var<storage, read_write> PRW: array<f32>;` : ''}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * ROWS;
  for (var r = 0u; r < ROWS; r++) { ta[r * L + t] = V[min(base + r, ${count - 1}u) * L + t]; }
  workgroupBarrier();
  ${part(w + L * L, 'PS')}
  ${part(w + 2 * L * L, 'PR')}
  ${hasW ? part(ww + L * L, 'PSW') : ''}
  ${hasW ? part(ww + 2 * L * L, 'PRW') : ''}
}`;
  }

  srcEdge(prefix, lvl, world) {
    const p = `${prefix}.${world ? 'world' : 'edge'}`;
    const o = this.off;
    const count = world ? 'st.EW' : `${this.graph[lvl].edges}u`;
    return `${this.common()}${this.tiles()}
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read_write> E: array<f32>;
@group(0) @binding(3) var<storage, read_write> ENEW: array<f32>;
@group(0) @binding(4) var<storage, read> PS: array<f32>;
@group(0) @binding(5) var<storage, read> PR: array<f32>;
@group(0) @binding(6) var<storage, read> send: array<u32>;
@group(0) @binding(7) var<storage, read> recv: array<u32>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * ROWS;
  let nE = ${count};
  if (base >= nE) { return; }
  for (var r = 0u; r < ROWS; r++) { ta[r * L + t] = E[min(base + r, nE - 1u) * L + t]; }
  workgroupBarrier();
  {
    var acc: array<f32, ${ROWS}>;
    let b = W[${o[`${p}.l0.b`]}u + t];
    for (var r = 0u; r < ROWS; r++) {
      let row = min(base + r, nE - 1u);
      acc[r] = b + PS[send[row] * L + t] + PR[recv[row] * L + t];
    }
    ${this.matmul('ta', o[`${p}.l0.w`])}
    workgroupBarrier();
    for (var r = 0u; r < ROWS; r++) { tb[r * L + t] = silu(acc[r]); }
    workgroupBarrier();
  }
  ${this.dense('tb', 'ta', p, 1)}
  ${this.dense('ta', 'tb', p, 2, false)}
  ${this.lnStats('tb', 'ta')}
  for (var r = 0u; r < ROWS; r++) {
    let row = base + r;
    if (row < nE) {
      let val = ${this.lnApply(p, 'r', 'tb', 'ta')};
      ENEW[row * L + t] = val;
      E[row * L + t] += val;
    }
  }
}`;
  }

  srcNode(prefix, lvl) {
    const p = `${prefix}.node`;
    const o = this.off;
    const count = this.graph[lvl].count;
    const w0 = o[`${p}.l0.w`];
    const hasW = lvl === 0;
    return `${this.common()}${this.tiles()}
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read_write> V: array<f32>;
@group(0) @binding(2) var<storage, read> rowStart: array<u32>;
@group(0) @binding(3) var<storage, read> ENEW: array<f32>;
${hasW ? `@group(0) @binding(4) var<storage, read> wRow: array<u32>;
@group(0) @binding(5) var<storage, read> EWNEW: array<f32>;` : ''}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * ROWS;
  ${this.initAcc(o[`${p}.l0.b`])}
  for (var r = 0u; r < ROWS; r++) { ta[r * L + t] = V[min(base + r, ${count - 1}u) * L + t]; }
  workgroupBarrier();
  ${this.matmul('ta', w0)}
  workgroupBarrier();
  for (var r = 0u; r < ROWS; r++) {
    let row = min(base + r, ${count - 1}u);
    var s = 0.0;
    for (var k = rowStart[row]; k < rowStart[row + 1u]; k++) { s += ENEW[k * L + t]; }
    ta[r * L + t] = s;
  }
  workgroupBarrier();
  ${this.matmul('ta', w0 + L * L)}
  workgroupBarrier();
  ${hasW ? `for (var r = 0u; r < ROWS; r++) {
    let row = min(base + r, ${count - 1}u);
    var s = 0.0;
    for (var k = wRow[row]; k < wRow[row + 1u]; k++) { s += EWNEW[k * L + t]; }
    ta[r * L + t] = s;
  }
  workgroupBarrier();
  ${this.matmul('ta', w0 + 2 * L * L)}
  workgroupBarrier();` : ''}
  for (var r = 0u; r < ROWS; r++) { ta[r * L + t] = silu(acc[r]); }
  workgroupBarrier();
  ${this.dense('ta', 'tb', p, 1)}
  ${this.dense('tb', 'ta', p, 2, false)}
  ${this.lnStats('ta', 'tb')}
  for (var r = 0u; r < ROWS; r++) {
    if (base + r < ${count}u) {
      V[(base + r) * L + t] += ${this.lnApply(p, 'r', 'ta', 'tb')};
    }
  }
}`;
  }

  srcDecode() {
    const o = this.off;
    return `${this.common()}${this.obstacleWGSL()}${this.tiles()}
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(3) var<storage, read> st: St;
@group(0) @binding(4) var<storage, read> kin: array<vec4f>;
@group(0) @binding(5) var<storage, read> held: array<u32>;
@group(0) @binding(6) var<storage, read> obs: array<f32>;
@group(0) @binding(7) var<storage, read_write> accOut: array<vec4f>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * ROWS;
  for (var r = 0u; r < ROWS; r++) { ta[r * L + t] = V[min(base + r, N - 1u) * L + t]; }
  workgroupBarrier();
  ${this.dense('ta', 'tb', 'dec', 0)}
  ${this.dense('tb', 'ta', 'dec', 1)}
  if (t < 3u) {
    for (var r = 0u; r < ROWS; r++) {
      var a = W[${o['dec.l2.b']}u + t];
      for (var i = 0u; i < L; i++) { a += ta[r * L + i] * W[${o['dec.l2.w']}u + i * 3u + t]; }
      tb[r * 4u + t] = a;
    }
  }
  workgroupBarrier();
  if (t < ROWS) {
    let row = base + t;
    if (row < N) {
      let an = vec3f(tb[t * 4u], tb[t * 4u + 1u], tb[t * 4u + 2u]);
      accOut[row] = vec4f(an, 0.0);
      let h = st.head;
      let x0 = pos[h * N + row].xyz;
      let x1 = pos[prevSlot(h) * N + row].xyz;
      let q = 2.0 * x0 - x1 + vec3f(0.0, G_DT2_Y, 0.0) + an * ACC_STD + ACC_MEAN;
      var p = q;
      let dt = q.y - OBS_OFFSET;
      if (dt < 0.0) { p.y -= dt; }
      for (var k = 0u; k < 4u; k++) {
        let hit = nearestObstacleK(q, 48u, k);
        if (hit.d < 0.0) { p -= hit.d * hit.n; }
      }
      if (held[row] != 0u) { p = kin[row].xyz; }
      pos[nextSlot(h) * N + row] = vec4f(p, 1.0);
    }
  }
}

fn nearestObstacleK(p: vec3f, base: u32, k: u32) -> Hit {
  if (k < 2u) {
    let o = base + k * 8u;
    if (obs[o + 7u] <= 0.0) { return Hit(1e9, vec3f(0.0), vec3f(0.0)); }
    let c = vec3f(obs[o], obs[o + 1u], obs[o + 2u]);
    let dv = p - c;
    let dist = sqrt(dot(dv, dv) + 1e-20);
    return Hit(dist - obs[o + 3u] - OBS_OFFSET, dv / dist, vec3f(0.0));
  }
  let o = base + 16u + (k - 2u) * 16u;
  if (obs[o + 7u] <= 0.0) { return Hit(1e9, vec3f(0.0), vec3f(0.0)); }
  let a = vec3f(obs[o], obs[o + 1u], obs[o + 2u]);
  let b = vec3f(obs[o + 4u], obs[o + 5u], obs[o + 6u]);
  let ab = b - a;
  let tt = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-12), 0.0, 1.0);
  let dq = p - (a + tt * ab);
  let dist = sqrt(dot(dq, dq) + 1e-20);
  return Hit(dist - obs[o + 3u] - OBS_OFFSET, dq / dist, vec3f(0.0));
}`;
  }

  srcAdvance() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read_write> st: St;
@compute @workgroup_size(1) fn main() { st.head = nextSlot(st.head); }`;
  }

  // ---- Verlet-safe GPU vertex-face self-contact projection (runs between decode and advance)

  vfGeomWGSL() {
    const vfEx2 = (2.1 * this.meta.spacing) ** 2;
    return /* wgsl */ `
const TRI_COUNT = ${this.triCount}u;
const VF_K = ${VF_K}u;
const VF_H_SEP = ${VF_H_SEP};
const VF_H2 = ${VF_H_SEP * VF_H_SEP};
const VF_DETECT_R = ${VF_DETECT_R};
const VF_DETECT_R2 = ${VF_DETECT_R * VF_DETECT_R};
const VF_EX2 = ${vfEx2};
const VF_SOR = ${VF_SOR};
const VF_MAX_STEP = ${VF_MAX_STEP};
const VF_SCALE = ${VF_SCALE};
struct ClosestTri { pt: vec3f, bary: vec3f };
fn closestPointOnTri(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> ClosestTri {
  let ab = b - a;
  let ac = c - a;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return ClosestTri(a, vec3f(1.0, 0.0, 0.0)); }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return ClosestTri(b, vec3f(0.0, 1.0, 0.0)); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let v = d1 / (d1 - d3);
    return ClosestTri(a + v * ab, vec3f(1.0 - v, v, 0.0));
  }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return ClosestTri(c, vec3f(0.0, 0.0, 1.0)); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let w = d2 / (d2 - d6);
    return ClosestTri(a + w * ac, vec3f(1.0 - w, 0.0, w));
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return ClosestTri(b + w * (c - b), vec3f(0.0, 1.0 - w, w));
  }
  let denom = 1.0 / (va + vb + vc);
  let v = vb * denom;
  let w = vc * denom;
  return ClosestTri(a + ab * v + ac * w, vec3f(1.0 - v - w, v, w));
}
`;
  }

  srcVfInit() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read_write> vfPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vfTouched: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= N) { return; }
  vfPos[v] = pos[nextSlot(st.head) * N + v];
  vfTouched[v] = 0u;
}`;
  }

  srcVfBounds() {
    return `${this.common()}${this.vfGeomWGSL()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> tris: array<u32>;
@group(0) @binding(3) var<storage, read_write> triLo: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> triHi: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let ti = id.x;
  if (ti >= TRI_COUNT) { return; }
  let a = tris[3u * ti];
  let b = tris[3u * ti + 1u];
  let c = tris[3u * ti + 2u];
  let h0 = st.head * N;
  let h1 = nextSlot(st.head) * N;
  let p0 = pos[h0 + a].xyz; let p1 = pos[h0 + b].xyz; let p2 = pos[h0 + c].xyz;
  let q0 = pos[h1 + a].xyz; let q1 = pos[h1 + b].xyz; let q2 = pos[h1 + c].xyz;
  let lo = min(min(p0, min(p1, p2)), min(q0, min(q1, q2))) - vec3f(VF_DETECT_R);
  let hi = max(max(p0, max(p1, p2)), max(q0, max(q1, q2))) + vec3f(VF_DETECT_R);
  triLo[ti] = vec4f(lo, 0.0);
  triHi[ti] = vec4f(hi, 0.0);
}`;
  }

  srcVfDetect() {
    return `${this.common()}${this.vfGeomWGSL()}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> tris: array<u32>;
@group(0) @binding(3) var<storage, read> triLo: array<vec4f>;
@group(0) @binding(4) var<storage, read> triHi: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> vfList: array<vec2u>;
@group(0) @binding(6) var<storage, read> rest: array<vec2f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= N) { return; }
  let rv = rest[v];
  let h0 = st.head * N;
  let h1 = nextSlot(st.head) * N;
  let x0v = pos[h0 + v].xyz;
  let qv = pos[h1 + v].xyz;
  let vlo = min(x0v, qv);
  let vhi = max(x0v, qv);
  var bestScore = array<f32, 6>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
  var bestTri = array<u32, 6>(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  var bestSide = array<f32, 6>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
  for (var ti = 0u; ti < TRI_COUNT; ti++) {
    let lo = triLo[ti].xyz;
    let hi = triHi[ti].xyz;
    if (vhi.x < lo.x || vlo.x > hi.x || vhi.y < lo.y || vlo.y > hi.y || vhi.z < lo.z || vlo.z > hi.z) { continue; }
    let a = tris[3u * ti];
    let b = tris[3u * ti + 1u];
    let c = tris[3u * ti + 2u];
    if (v == a || v == b || v == c) { continue; }
    let da = rest[a] - rv;
    let db = rest[b] - rv;
    let dc = rest[c] - rv;
    if (dot(da, da) <= VF_EX2 || dot(db, db) <= VF_EX2 || dot(dc, dc) <= VF_EX2) { continue; }
    let x0a = pos[h0 + a].xyz; let x0b = pos[h0 + b].xyz; let x0c = pos[h0 + c].xyz;
    let nf0 = cross(x0b - x0a, x0c - x0a);
    let l0 = length(nf0);
    if (l0 < 1e-8) { continue; }
    let n0 = nf0 / l0;
    let c0 = closestPointOnTri(x0v, x0a, x0b, x0c);
    let sd0 = dot(x0v - c0.pt, n0);
    let qa = pos[h1 + a].xyz; let qb = pos[h1 + b].xyz; let qc = pos[h1 + c].xyz;
    let nf1 = cross(qb - qa, qc - qa);
    let l1 = length(nf1);
    if (l1 < 1e-8) { continue; }
    let n1 = nf1 / l1;
    let c1 = closestPointOnTri(qv, qa, qb, qc);
    let dv1 = qv - c1.pt;
    let sd1 = dot(dv1, n1);
    var side = select(-1.0, 1.0, sd0 >= 0.0);
    if (abs(sd0) < 1e-6) { side = select(-1.0, 1.0, sd1 >= 0.0); }
    let sn1 = side * sd1;
    let dLat = dv1 - sd1 * n1;
    let lat2 = dot(dLat, dLat);
    if (lat2 >= VF_DETECT_R2 || sn1 > VF_DETECT_R || sn1 < -0.025) { continue; }
    let score = sn1 + select(0.0, 1.0, lat2 >= VF_H2);
    var worst = 0u;
    for (var k = 1u; k < VF_K; k++) { if (bestScore[k] > bestScore[worst]) { worst = k; } }
    if (score < bestScore[worst]) {
      bestScore[worst] = score;
      bestTri[worst] = ti;
      bestSide[worst] = side;
    }
  }
  for (var k = 0u; k < VF_K; k++) {
    vfList[v * VF_K + k] = vec2u(bestTri[k], bitcast<u32>(bestSide[k]));
  }
}`;
  }

  srcVfZero() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read_write> vfDelta: array<i32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= N) { return; }
  let base = v * 4u;
  vfDelta[base] = 0;
  vfDelta[base + 1u] = 0;
  vfDelta[base + 2u] = 0;
  vfDelta[base + 3u] = 0;
}`;
  }

  srcVfSolve() {
    return `${this.common()}${this.vfGeomWGSL()}
@group(0) @binding(0) var<storage, read> vfPos: array<vec4f>;
@group(0) @binding(1) var<storage, read> tris: array<u32>;
@group(0) @binding(2) var<storage, read> held: array<u32>;
@group(0) @binding(3) var<storage, read> vfList: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> vfDelta: array<atomic<i32>>;
fn addDelta(idx: u32, dp: vec3f) {
  let base = idx * 4u;
  atomicAdd(&vfDelta[base], i32(round(dp.x * VF_SCALE)));
  atomicAdd(&vfDelta[base + 1u], i32(round(dp.y * VF_SCALE)));
  atomicAdd(&vfDelta[base + 2u], i32(round(dp.z * VF_SCALE)));
  atomicAdd(&vfDelta[base + 3u], 1);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= N) { return; }
  let pv = vfPos[v].xyz;
  let wv = select(1.0, 0.0, held[v] != 0u);
  for (var k = 0u; k < VF_K; k++) {
    let entry = vfList[v * VF_K + k];
    let ti = entry.x;
    if (ti == 0xFFFFFFFFu) { continue; }
    let side = bitcast<f32>(entry.y);
    let a = tris[3u * ti];
    let b = tris[3u * ti + 1u];
    let c = tris[3u * ti + 2u];
    let pa = vfPos[a].xyz; let pb = vfPos[b].xyz; let pc = vfPos[c].xyz;
    let nf = cross(pb - pa, pc - pa);
    let l = length(nf);
    if (l < 1e-8) { continue; }
    let n = (nf / l) * side;
    let ct = closestPointOnTri(pv, pa, pb, pc);
    let dv = pv - ct.pt;
    let sn = dot(dv, n);
    let dLat = dv - sn * n;
    let lat2 = dot(dLat, dLat);
    if (lat2 >= VF_H2) { continue; }
    let hEff = sqrt(max(0.0, VF_H2 - lat2));
    let C = sn - hEff;
    if (C >= 0.0) { continue; }
    let wa = select(1.0, 0.0, held[a] != 0u);
    let wb = select(1.0, 0.0, held[b] != 0u);
    let wc = select(1.0, 0.0, held[c] != 0u);
    let ba = ct.bary.x; let bb = ct.bary.y; let bc = ct.bary.z;
    let denom = wv + wa * ba * ba + wb * bb * bb + wc * bc * bc + 1e-6;
    let lam = min((-C / denom) * VF_SOR, VF_MAX_STEP);
    if (wv > 0.0) { addDelta(v, (lam * wv) * n); }
    if (wa > 0.0 && ba > 1e-5) { addDelta(a, (-lam * wa * ba) * n); }
    if (wb > 0.0 && bb > 1e-5) { addDelta(b, (-lam * wb * bb) * n); }
    if (wc > 0.0 && bc > 1e-5) { addDelta(c, (-lam * wc * bc) * n); }
  }
}`;
  }

  srcVfApply() {
    return `${this.common()}${this.obstacleWGSL()}${this.vfGeomWGSL()}
@group(0) @binding(0) var<storage, read_write> vfPos: array<vec4f>;
@group(0) @binding(1) var<storage, read> vfDelta: array<i32>;
@group(0) @binding(2) var<storage, read> kin: array<vec4f>;
@group(0) @binding(3) var<storage, read> held: array<u32>;
@group(0) @binding(4) var<storage, read> obs: array<f32>;
@group(0) @binding(5) var<storage, read_write> vfTouched: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= N) { return; }
  if (held[v] != 0u) {
    vfPos[v] = vec4f(kin[v].xyz, 1.0);
    return;
  }
  let base = v * 4u;
  let cnt = vfDelta[base + 3u];
  if (cnt <= 0) { return; }
  vfTouched[v] = 1u;
  var dp = vec3f(f32(vfDelta[base]), f32(vfDelta[base + 1u]), f32(vfDelta[base + 2u])) / (VF_SCALE * f32(cnt));
  let dl = length(dp);
  if (dl > VF_MAX_STEP) { dp *= VF_MAX_STEP / dl; }
  var p = vfPos[v].xyz + dp;
  let dt = p.y - OBS_OFFSET;
  if (dt < 0.0) { p.y -= dt; }
  let q = p;
  for (var k = 0u; k < 4u; k++) {
    let hit = nearestObstacleK(q, 48u, k);
    if (hit.d < 0.0) { p -= hit.d * hit.n; }
  }
  vfPos[v] = vec4f(p, 1.0);
}
fn nearestObstacleK(p: vec3f, base: u32, k: u32) -> Hit {
  if (k < 2u) {
    let o = base + k * 8u;
    if (obs[o + 7u] <= 0.0) { return Hit(1e9, vec3f(0.0), vec3f(0.0)); }
    let c = vec3f(obs[o], obs[o + 1u], obs[o + 2u]);
    let dv = p - c;
    let dist = sqrt(dot(dv, dv) + 1e-20);
    return Hit(dist - obs[o + 3u] - OBS_OFFSET, dv / dist, vec3f(0.0));
  }
  let o = base + 16u + (k - 2u) * 16u;
  if (obs[o + 7u] <= 0.0) { return Hit(1e9, vec3f(0.0), vec3f(0.0)); }
  let a = vec3f(obs[o], obs[o + 1u], obs[o + 2u]);
  let b = vec3f(obs[o + 4u], obs[o + 5u], obs[o + 6u]);
  let ab = b - a;
  let tt = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-12), 0.0, 1.0);
  let dq = p - (a + tt * ab);
  let dist = sqrt(dot(dq, dq) + 1e-20);
  return Hit(dist - obs[o + 3u] - OBS_OFFSET, dq / dist, vec3f(0.0));
}`;
  }

  srcVfCommit() {
    return `${this.common()}
@group(0) @binding(0) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> vfPos: array<vec4f>;
@group(0) @binding(3) var<storage, read> vfTouched: array<u32>;
@group(0) @binding(4) var<storage, read> held: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= N || held[v] != 0u || vfTouched[v] == 0u) { return; }
  let h = st.head;
  let iPrev = prevSlot(h) * N + v;
  let iCur = h * N + v;
  let iNext = nextSlot(h) * N + v;
  let oldX1 = pos[iPrev].xyz;
  let oldX0 = pos[iCur].xyz;
  let q = pos[iNext].xyz;
  let p = vfPos[v].xyz;
  let d = q - oldX0;
  let vPrev = oldX0 - oldX1;
  let corr = p - q;
  let cl = length(corr);
  var dStar = d;
  var vPrevStar = vPrev;
  if (cl > 1e-7) {
    let nSep = corr / cl;
    let vn = dot(d, nSep);
    if (vn < 0.0) { dStar = d - vn * nSep; }
    let vnPrev = dot(vPrev, nSep);
    if (vnPrev < 0.0) { vPrevStar = vPrev - vnPrev * nSep; }
    if (cl > 1e-4) {
      dStar *= 0.85;
      vPrevStar *= 0.85;
    }
  }
  pos[iNext] = vec4f(p, 1.0);
  pos[iCur] = vec4f(p - dStar, 1.0);
  pos[iPrev] = vec4f((p - dStar) - vPrevStar, 1.0);
}`;
  }

  // ---------------------------------------------------------------- pipelines

  async buildPipelines() {
    const d = this.device;
    const b = this.buf;
    const make = async (label, code, entries) => {
      const module = d.createShaderModule({ code, label });
      const info = await module.getCompilationInfo();
      const errs = info.messages.filter((x) => x.type === 'error');
      if (errs.length) {
        console.error(label, errs.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('\n'));
        throw new Error(`WGSL compile failed: ${label}`);
      }
      const pipeline = await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
      const used = (binding) => {
        const m = code.match(new RegExp(`@binding\\(${binding}\\) var(?:<[^>]*>)? (\\w+)`));
        return m && (code.match(new RegExp(`\\b${m[1]}\\b`, 'g')) || []).length > 1;
      };
      const bind = d.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })).filter((e) => used(e.binding)),
      });
      return { pipeline, bind };
    };

    const lv = b.lv;
    const tr = b.tr;
    const jobs = [
      ['wsearch', this.srcWorldSearch(), [b.pos, b.st, b.rest, b.wCnt, b.wNbr]],
      ['wscan', this.srcWorldScan(), [b.wCnt, b.wRow, b.st, b.wIndirect]],
      ['wwrite', this.srcWorldWrite(), [b.wCnt, b.wNbr, b.wRow, b.wSend, b.wRecv]],
      ['flags', this.srcFlags(), [b.pos, b.st, b.held, b.obs, b.flags]],
      ['nodeGeom', this.srcNodeGeom(), [b.pos, b.st, b.tanIdx, b.restMeta, lv[0].rowStart, lv[0].send, b.nodeGeom, b.scene]],
      ['nodeFeats', this.srcNodeFeats(), [b.pos, b.st, b.kin, b.flags, b.obs, b.restMeta, b.nodeGeom, b.nodeFeats, b.scene, b.grips]],
      ['encNodes', this.srcEncodeNodes(), [this.W, b.nodeFeats, lv[0].v]],
      ['encWorld', this.srcEncodeEdges('world'), [this.W, b.pos, b.st, b.wSend, b.wRecv, b.ew]],
      ['decode', this.srcDecode(), [this.W, lv[0].v, b.pos, b.st, b.kin, b.held, b.obs, b.acc]],
      ['vfInit', this.srcVfInit(), [b.pos, b.st, b.vfPos, b.vfTouched]],
      ['vfBounds', this.srcVfBounds(), [b.pos, b.st, b.tris, b.triLo, b.triHi]],
      ['vfDetect', this.srcVfDetect(), [b.pos, b.st, b.tris, b.triLo, b.triHi, b.vfList, b.rest]],
      ['vfZero', this.srcVfZero(), [b.vfDelta]],
      ['vfSolve', this.srcVfSolve(), [b.vfPos, b.tris, b.held, b.vfList, b.vfDelta]],
      ['vfApply', this.srcVfApply(), [b.vfPos, b.vfDelta, b.kin, b.held, b.obs, b.vfTouched]],
      ['vfCommit', this.srcVfCommit(), [b.pos, b.st, b.vfPos, b.vfTouched, b.held]],
      ['advance', this.srcAdvance(), [b.st]],
    ];
    this.graph.forEach((g, l) => {
      jobs.push([`enc${l}`, this.srcEncodeEdges(l), [this.W, b.pos, b.st, lv[l].sendVid, lv[l].recvVid, lv[l].e, b.rest]]);
    });
    for (let l = 0; l < this.transfers.length; l++) {
      jobs.push([`restrict${l}`, this.srcRestrict(l), [lv[l].v, tr[l].downIdx, tr[l].downW, lv[l + 1].v, lv[l + 1].vIn]]);
      jobs.push([`prolong${l}`, this.srcProlong(l), [lv[l + 1].v, lv[l + 1].vIn, tr[l].upIdx, tr[l].upW, lv[l].v]]);
    }

    const addBlock = (prefix, lvl) => {
      const L0 = lvl === 0;
      jobs.push([`${prefix}_proj`, this.srcProj(prefix, lvl), [this.W, lv[lvl].v, b.ps, b.pr, ...(L0 ? [b.psw, b.prw] : [])]]);
      jobs.push([`${prefix}_edge`, this.srcEdge(prefix, lvl, false), [this.W, b.st, lv[lvl].e, b.enew, b.ps, b.pr, lv[lvl].send, lv[lvl].recv]]);
      if (L0) jobs.push([`${prefix}_wedge`, this.srcEdge(prefix, lvl, true), [this.W, b.st, b.ew, b.ewnew, b.psw, b.prw, b.wSend, b.wRecv]]);
      jobs.push([`${prefix}_node`, this.srcNode(prefix, lvl), [this.W, lv[lvl].v, lv[lvl].rowStart, b.enew, ...(L0 ? [b.wRow, b.ewnew] : [])]]);
    };

    this.vPlan = [];
    // Downward V-cycle: L0 -> restrict0 -> L1 -> restrict1 -> L2 -> restrict2 -> L3
    for (let lvl = 0; lvl < this.downSteps.length; lvl++) {
      for (let i = 0; i < this.downSteps[lvl]; i++) {
        const prefix = `down${lvl}_${i}`;
        addBlock(prefix, lvl);
        this.vPlan.push({ kind: 'block', prefix, lvl });
      }
      this.vPlan.push({ kind: 'restrict', l: lvl });
    }
    // Bottom global solve on L3
    for (let i = 0; i < this.botSteps; i++) {
      const prefix = `bot3_${i}`;
      addBlock(prefix, 3);
      this.vPlan.push({ kind: 'block', prefix, lvl: 3 });
    }
    // Upward V-cycle: prolong2 -> L2 -> prolong1 -> L1 -> prolong0 -> L0
    const upLvls = [2, 1, 0];
    upLvls.forEach((lvl, idx) => {
      this.vPlan.push({ kind: 'prolong', l: lvl });
      for (let i = 0; i < this.upSteps[idx]; i++) {
        const prefix = `up${lvl}_${i}`;
        addBlock(prefix, lvl);
        this.vPlan.push({ kind: 'block', prefix, lvl });
      }
    });

    const built = await Promise.all(jobs.map(([label, code, entries]) => make(label, code, entries)));
    this.P = {};
    jobs.forEach(([label], k) => { this.P[label] = built[k]; });
  }

  // ---------------------------------------------------------------- state

  // x1, x0: Float32Array [n*3] previous/current positions; optional x2 defaults to x1.
  setState(x1, x0, x2 = null) {
    const n = this.n;
    const q = this.device.queue;
    const v4 = (x) => {
      const out = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) {
        out[4 * i] = x[3 * i];
        out[4 * i + 1] = x[3 * i + 1];
        out[4 * i + 2] = x[3 * i + 2];
        out[4 * i + 3] = 1;
      }
      return out;
    };
    this.head = 2;
    q.writeBuffer(this.buf.pos, 0, v4(x2 || x1));
    q.writeBuffer(this.buf.pos, n * 16, v4(x1));
    q.writeBuffer(this.buf.pos, 2 * n * 16, v4(x0));
    q.writeBuffer(this.buf.st, 0, new Uint32Array([this.head, 0, 0, 0]));
  }

  setGrippers(grips) {
    const n = this.n;
    const kin = new Float32Array(n * 4);
    const held = new Uint32Array(n);
    for (const g of grips) {
      held[g.vertex] = 1;
      kin.set([g.target[0], g.target[1], g.target[2], 1], 4 * g.vertex);
    }
    const list = new Uint32Array(1 + MAX_GRIPS);
    for (const g of grips.slice(0, MAX_GRIPS)) list[1 + list[0]++] = g.vertex;
    this.device.queue.writeBuffer(this.buf.kin, 0, kin);
    this.device.queue.writeBuffer(this.buf.held, 0, held);
    this.device.queue.writeBuffer(this.buf.grips, 0, list);
  }

  setScene({ kb, mu, wind }) {
    const m = this.meta;
    const u = new Float32Array(8);
    u[0] = (Math.log10(kb) - m.kb_log_mid) / m.kb_log_half;
    u[1] = mu;
    u[4] = wind[0] / m.wind_scale;
    u[5] = wind[1] / m.wind_scale;
    u[6] = wind[2] / m.wind_scale;
    this.device.queue.writeBuffer(this.buf.scene, 0, u);
  }

  setObstacles(cur, next = cur) {
    const pack = (o, into, base) => {
      (o.spheres || []).slice(0, 2).forEach((s, k) => {
        into.set([...s.c, s.r, ...(s.v || [0, 0, 0]), 1], base + k * 8);
      });
      (o.capsules || []).slice(0, 2).forEach((c, k) => {
        into.set([...c.a, c.r, ...c.b, 1, ...(c.va || [0, 0, 0]), 0, ...(c.vb || [0, 0, 0]), 0], base + 16 + k * 16);
      });
    };
    const f = new Float32Array(96);
    pack(cur, f, 0);
    pack(next, f, 48);
    this.device.queue.writeBuffer(this.buf.obs, 0, f);
  }

  async readBuffer(buffer, bytes, offset = 0) {
    const d = this.device;
    const staging = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, offset, staging, 0, bytes);
    d.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return out;
  }

  async readPositions() {
    return new Float32Array(await this.readBuffer(this.buf.pos, this.n * 16, this.head * this.n * 16));
  }

  // ---------------------------------------------------------------- step

  encodeStep(enc) {
    const P = this.P;
    const pass = enc.beginComputePass();
    const run = (name, x) => {
      pass.setPipeline(P[name].pipeline);
      pass.setBindGroup(0, P[name].bind);
      pass.dispatchWorkgroups(x);
    };
    const runW = (name) => {
      pass.setPipeline(P[name].pipeline);
      pass.setBindGroup(0, P[name].bind);
      pass.dispatchWorkgroupsIndirect(this.buf.wIndirect, 0);
    };
    const n = this.n;
    const tiles = (rows) => Math.ceil(rows / ROWS);
    run('wsearch', Math.ceil(n / 64));
    run('wscan', 1);
    run('wwrite', Math.ceil(n / 64));
    run('flags', Math.ceil(n / 64));
    run('nodeGeom', Math.ceil(n / 64));
    run('nodeFeats', Math.ceil(n / 64));
    run('encNodes', tiles(n));
    runW('encWorld');
    this.graph.forEach((g, l) => run(`enc${l}`, tiles(g.edges)));
    for (const op of this.vPlan) {
      if (op.kind === 'block') {
        const g = this.graph[op.lvl];
        run(`${op.prefix}_proj`, tiles(g.count));
        run(`${op.prefix}_edge`, tiles(g.edges));
        if (op.lvl === 0) runW(`${op.prefix}_wedge`);
        run(`${op.prefix}_node`, tiles(g.count));
      } else if (op.kind === 'restrict') {
        run(`restrict${op.l}`, this.transfers[op.l].nc);
      } else {
        run(`prolong${op.l}`, this.transfers[op.l].nf);
      }
    }
    run('decode', tiles(n));
    if (this.selfContact) {
      const vWg = Math.ceil(n / 64);
      const tWg = Math.ceil(this.triCount / 64);
      run('vfInit', vWg);
      run('vfBounds', tWg);
      run('vfDetect', vWg);
      for (let it = 0; it < VF_ITERS; it++) {
        run('vfZero', vWg);
        run('vfSolve', vWg);
        run('vfApply', vWg);
      }
      run('vfCommit', vWg);
    }
    run('advance', 1);
    pass.end();
    this.head = (this.head + 1) % SLOTS;
  }

  step() {
    const enc = this.device.createCommandEncoder();
    this.encodeStep(enc);
    this.device.queue.submit([enc.finish()]);
  }
}
