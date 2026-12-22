// Self-contact for the cloth engine, run between the network's proposal and the end of the frame.
//
// The positions at the start of a frame have no layer passing through another. The pass keeps it that way:
//   1. find every vertex-triangle and edge-edge pair that could meet during the frame (only pairs that
//      share a vertex are skipped, so tight creases count too)
//   2. push the pairs apart to a small gap, on the side they were on at the start of the frame
//   3. test every edge against every triangle; where one still passes through the other, let the vertices
//      involved move together, which cannot create a crossing, and test again
//   4. if some remain, halve the frame's motion of their vertices until none do. In the limit nothing
//      moves, and the start of the frame has no crossings, so this always ends well
//
// Elements are sorted by place on the cloth and grouped in chunks with bounding boxes, so each search
// skips most of the cloth. Every shader loop has a fixed bound.

const CHUNK = 32;
const KV = 12;         // triangles kept per vertex
const KE = 16;         // edges kept per edge
export const GAP = 0.005;
const MARGIN = 0.003;
const ITERS = 12;
const TOGETHER = 20;   // most rounds of step 3; rounds after the last crossing is gone cost nothing
const BACK_OFF = 24;   // most rounds of step 4
const SCALE = 1e6;     // fixed point for the atomic sums (1 µm)

const place = (mesh, vs) => {
  let i = 0, j = 0;
  for (const v of vs) { i += Math.floor(v / mesh.ny); j += v % mesh.ny; }
  i /= vs.length; j /= vs.length;
  return Math.floor(i / 4) * 1e6 + Math.floor(j / 4) * 1e3 + i + j * 0.01;
};

export function contactElements(mesh) {
  const tris = [];
  for (let t = 0; t < mesh.tris.length; t += 3) tris.push([...mesh.tris.subarray(t, t + 3)]);
  tris.sort((a, b) => place(mesh, a) - place(mesh, b));
  const edges = mesh.edges.map((e) => [...e]).sort((a, b) => place(mesh, a) - place(mesh, b));
  const tri4 = new Uint32Array(tris.length * 4);
  tris.forEach((t, k) => tri4.set(t, 4 * k));
  return { tri4, edge2: new Uint32Array(edges.flat()), nT: tris.length, nE: edges.length };
}

const GEOM = /* wgsl */ `
struct Tri { pt: vec3f, w: vec3f };
fn closestTri(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> Tri {
  let ab = b - a; let ac = c - a; let ap = p - a;
  let d1 = dot(ab, ap); let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return Tri(a, vec3f(1.0, 0.0, 0.0)); }
  let bp = p - b;
  let d3 = dot(ab, bp); let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return Tri(b, vec3f(0.0, 1.0, 0.0)); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { let v = d1 / (d1 - d3); return Tri(a + v * ab, vec3f(1.0 - v, v, 0.0)); }
  let cp = p - c;
  let d5 = dot(ab, cp); let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return Tri(c, vec3f(0.0, 0.0, 1.0)); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { let w = d2 / (d2 - d6); return Tri(a + w * ac, vec3f(1.0 - w, 0.0, w)); }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return Tri(b + w * (c - b), vec3f(0.0, 1.0 - w, w));
  }
  let k = 1.0 / (va + vb + vc);
  return Tri(a + ab * (vb * k) + ac * (vc * k), vec3f(1.0 - (vb + vc) * k, vb * k, vc * k));
}
// closest points of segments p + s d1 and q + t d2 -> (s, t)
fn closestSeg(p: vec3f, d1: vec3f, q: vec3f, d2: vec3f) -> vec2f {
  let r = p - q;
  let a = max(dot(d1, d1), 1e-12); let e = max(dot(d2, d2), 1e-12);
  let f = dot(d2, r); let c = dot(d1, r); let b = dot(d1, d2);
  let den = a * e - b * b;
  var s = 0.5;
  if (den > 1e-6 * a * e) { s = clamp((b * f - c * e) / den, 0.0, 1.0); }
  var t = (b * s + f) / e;
  if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
  else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
  return vec2f(s, t);
}
fn apart(alo: vec3f, ahi: vec3f, blo: vec3f, bhi: vec3f) -> bool { return any(ahi < blo) || any(bhi < alo); }
`;

export class SelfContact {
  constructor(engine) {
    const { device: d, mesh, n } = engine;
    const el = contactElements(mesh);
    Object.assign(this, { n, nT: el.nT, nE: el.nE, cT: Math.ceil(el.nT / CHUNK), cE: Math.ceil(el.nE / CHUNK) });
    const S = GPUBufferUsage.STORAGE;
    const mk = (bytes, usage = S) => d.createBuffer({ size: Math.max(16, bytes), usage });
    const upload = (arr) => {
      const b = mk(arr.byteLength, S | GPUBufferUsage.COPY_DST);
      d.queue.writeBuffer(b, 0, arr);
      return b;
    };
    this.buf = {
      tri: upload(el.tri4), edge: upload(el.edge2),
      p: mk(n * 16), sum: mk(n * 16),
      boxT: mk(this.cT * 32), boxE: mk(this.cE * 32),
      candV: mk(n * KV * 4), candE: mk(this.nE * KE * 4),
      stat: mk(16, S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      args: mk(48, S | GPUBufferUsage.INDIRECT),
    };
  }

  head(common) {
    return `${common}
const CHUNK = ${CHUNK}u;
const NT = ${this.nT}u;
const NE = ${this.nE}u;
const CT = ${this.cT}u;
const CE = ${this.cE}u;
const KV = ${KV}u;
const KE = ${KE}u;
const GAP = ${GAP};
const REACH = ${GAP + MARGIN};
const SCALE = ${SCALE.toFixed(1)};
const NONE = 0xffffffffu;
const HAIR = 1e-4;
${GEOM}`;
  }

  // [label, WGSL, buffers] for ClothEngine.buildPipelines
  jobs(engine) {
    const head = this.head(engine.common());
    const obstacles = engine.obstacleWGSL() + engine.obstacleKWGSL();
    const b = engine.buf, c = this.buf;
    const vertexMain = '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u)';

    const init = `${head}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read_write> p: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sum: array<i32>;
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  p[v] = pos[nextSlot(st.head) * N + v];
  for (var k = 0u; k < 4u; k++) { sum[4u * v + k] = 0; }
}`;

    // Boxes of each chunk of 32 elements over the whole frame (start and proposed positions).
    const boxes = (what) => {
      const T = what === 'T';
      return `${head}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> p: array<vec4f>;
@group(0) @binding(3) var<storage, read> el: array<${T ? 'vec4u' : 'vec2u'}>;
@group(0) @binding(4) var<storage, read_write> box: array<vec4f>;
${vertexMain} {
  let c = id.x;
  if (c >= ${T ? 'CT' : 'CE'}) { return; }
  let h = st.head * N;
  var lo = vec3f(1e9); var hi = vec3f(-1e9);
  for (var k = c * CHUNK; k < min((c + 1u) * CHUNK, ${T ? 'NT' : 'NE'}); k++) {
    for (var s = 0u; s < ${T ? 3 : 2}u; s++) {
      let v = el[k][s];
      let a = pos[h + v].xyz; let b = p[v].xyz;
      lo = min(lo, min(a, b)); hi = max(hi, max(a, b));
    }
  }
  box[2u * c] = vec4f(lo - REACH, 0.0);
  box[2u * c + 1u] = vec4f(hi + REACH, 0.0);
}`;
    };

    const keep = (K) => `
  if (score >= worst) { continue; }
  best[slot] = score; ids[slot] = k;
  worst = -1.0;
  for (var s = 0u; s < ${K}; s++) { if (best[s] > worst) { worst = best[s]; slot = s; } }`;

    const findV = `${head}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> p: array<vec4f>;
@group(0) @binding(3) var<storage, read> tri: array<vec4u>;
@group(0) @binding(4) var<storage, read> box: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> cand: array<u32>;
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  let h = st.head * N;
  let x0 = pos[h + v].xyz; let x1 = p[v].xyz;
  let lo = min(x0, x1); let hi = max(x0, x1);
  var best: array<f32, ${KV}>; var ids: array<u32, ${KV}>;
  for (var s = 0u; s < KV; s++) { best[s] = 1e9; ids[s] = NONE; }
  var worst = 1e9; var slot = 0u;
  for (var c = 0u; c < CT; c++) {
    if (apart(lo, hi, box[2u * c].xyz, box[2u * c + 1u].xyz)) { continue; }
    for (var k = c * CHUNK; k < min((c + 1u) * CHUNK, NT); k++) {
      let t = tri[k];
      if (t.x == v || t.y == v || t.z == v) { continue; }
      let a0 = pos[h + t.x].xyz; let b0 = pos[h + t.y].xyz; let c0 = pos[h + t.z].xyz;
      let a1 = p[t.x].xyz; let b1 = p[t.y].xyz; let c1 = p[t.z].xyz;
      let tl = min(min(min(a0, b0), c0), min(min(a1, b1), c1)) - REACH;
      let th = max(max(max(a0, b0), c0), max(max(a1, b1), c1)) + REACH;
      if (apart(lo, hi, tl, th)) { continue; }
      let score = min(distance(x0, closestTri(x0, a0, b0, c0).pt), distance(x1, closestTri(x1, a1, b1, c1).pt));
      ${keep('KV')}
    }
  }
  for (var s = 0u; s < KV; s++) { cand[v * KV + s] = ids[s]; }
}`;

    const findE = `${head}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> p: array<vec4f>;
@group(0) @binding(3) var<storage, read> edge: array<vec2u>;
@group(0) @binding(4) var<storage, read> box: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> cand: array<u32>;
${vertexMain} {
  let e = id.x;
  if (e >= NE) { return; }
  let h = st.head * N;
  let u = edge[e];
  let a0 = pos[h + u.x].xyz; let b0 = pos[h + u.y].xyz;
  let a1 = p[u.x].xyz; let b1 = p[u.y].xyz;
  let lo = min(min(a0, b0), min(a1, b1)); let hi = max(max(a0, b0), max(a1, b1));
  var best: array<f32, ${KE}>; var ids: array<u32, ${KE}>;
  for (var s = 0u; s < KE; s++) { best[s] = 1e9; ids[s] = NONE; }
  var worst = 1e9; var slot = 0u;
  for (var c = e / CHUNK; c < CE; c++) {
    if (apart(lo, hi, box[2u * c].xyz, box[2u * c + 1u].xyz)) { continue; }
    for (var k = max(c * CHUNK, e + 1u); k < min((c + 1u) * CHUNK, NE); k++) {
      let w = edge[k];
      if (w.x == u.x || w.x == u.y || w.y == u.x || w.y == u.y) { continue; }
      let c0 = pos[h + w.x].xyz; let d0 = pos[h + w.y].xyz;
      let c1 = p[w.x].xyz; let d1 = p[w.y].xyz;
      if (apart(lo, hi, min(min(c0, d0), min(c1, d1)) - REACH, max(max(c0, d0), max(c1, d1)) + REACH)) { continue; }
      let s0 = closestSeg(a0, b0 - a0, c0, d0 - c0);
      let s1 = closestSeg(a1, b1 - a1, c1, d1 - c1);
      let score = min(distance(mix(a0, b0, s0.x), mix(c0, d0, s0.y)), distance(mix(a1, b1, s1.x), mix(c1, d1, s1.y)));
      ${keep('KE')}
    }
  }
  for (var s = 0u; s < KE; s++) { cand[e * KE + s] = ids[s]; }
}`;

    const addSum = `
fn add(v: u32, d: vec3f) {
  atomicAdd(&sum[4u * v], i32(round(d.x * SCALE)));
  atomicAdd(&sum[4u * v + 1u], i32(round(d.y * SCALE)));
  atomicAdd(&sum[4u * v + 2u], i32(round(d.z * SCALE)));
  atomicAdd(&sum[4u * v + 3u], 1);
}`;
    const solveBind = (el, type) => `
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> p: array<vec4f>;
@group(0) @binding(3) var<storage, read> ${el}: array<${type}>;
@group(0) @binding(4) var<storage, read> cand: array<u32>;
@group(0) @binding(5) var<storage, read> held: array<u32>;
@group(0) @binding(6) var<storage, read_write> sum: array<atomic<i32>>;
fn mobile(v: u32) -> f32 { return select(1.0, 0.0, held[v] != 0u); }
${addSum}`;

    const solveV = `${head}${solveBind('tri', 'vec4u')}
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  let h = st.head * N;
  let x0 = pos[h + v].xyz; let x = p[v].xyz; let mv = mobile(v);
  for (var s = 0u; s < KV; s++) {
    let k = cand[v * KV + s];
    if (k == NONE) { continue; }
    let t = tri[k];
    let a0 = pos[h + t.x].xyz; let b0 = pos[h + t.y].xyz; let c0 = pos[h + t.z].xyz;
    let a = p[t.x].xyz; let b = p[t.y].xyz; let c = p[t.z].xyz;
    let nf = cross(b - a, c - a);
    let l = length(nf);
    if (l < 1e-9) { continue; }
    let side = select(-1.0, 1.0, dot(x0 - a0, cross(b0 - a0, c0 - a0)) >= 0.0);
    let q = closestTri(x, a, b, c);
    let dv = x - q.pt;
    let n = nf * (side / l);
    let sn = dot(dv, n);
    let lat2 = max(dot(dv, dv) - sn * sn, 0.0);
    let start = distance(x0, closestTri(x0, a0, b0, c0).pt);
    let gap = min(GAP, start + 0.001);
    if (lat2 >= gap * gap) { continue; }
    let C = sn - sqrt(gap * gap - lat2);
    if (C >= 0.0) { continue; }
    let m = vec3f(mobile(t.x), mobile(t.y), mobile(t.z));
    let lam = -C / (mv + dot(m, q.w * q.w) + 1e-6);
    if (mv > 0.0) { add(v, lam * n); }
    if (m.x * q.w.x > 1e-4) { add(t.x, -lam * q.w.x * n); }
    if (m.y * q.w.y > 1e-4) { add(t.y, -lam * q.w.y * n); }
    if (m.z * q.w.z > 1e-4) { add(t.z, -lam * q.w.z * n); }
  }
}`;

    const solveE = `${head}${solveBind('edge', 'vec2u')}
${vertexMain} {
  let e = id.x;
  if (e >= NE) { return; }
  let h = st.head * N;
  let u = edge[e];
  let a0 = pos[h + u.x].xyz; let b0 = pos[h + u.y].xyz;
  let a = p[u.x].xyz; let b = p[u.y].xyz;
  for (var s = 0u; s < KE; s++) {
    let k = cand[e * KE + s];
    if (k == NONE) { continue; }
    let w = edge[k];
    let c0 = pos[h + w.x].xyz; let d0 = pos[h + w.y].xyz;
    let c = p[w.x].xyz; let d = p[w.y].xyz;
    let s1 = closestSeg(a, b - a, c, d - c);
    let s0 = closestSeg(a0, b0 - a0, c0, d0 - c0);
    let was = mix(a0, b0, s0.x) - mix(c0, d0, s0.y);
    let now = mix(a, b, s1.x) - mix(c, d, s1.y);
    let start = length(was);
    let dist = length(now);
    var n = now / max(dist, 1e-9);
    var sn = dist;
    let inside = s1.x > 0.0 && s1.x < 1.0 && s1.y > 0.0 && s1.y < 1.0;
    if (dist < 1e-5) { n = was / max(start, 1e-9); sn = 0.0; }
    else if (inside && dot(now, was) < 0.0) { n = -n; sn = -dist; }
    let C = sn - min(GAP, start + 0.001);
    if (C >= 0.0) { continue; }
    let g = vec4f(1.0 - s1.x, s1.x, 1.0 - s1.y, s1.y);
    let m = vec4f(mobile(u.x), mobile(u.y), mobile(w.x), mobile(w.y));
    let lam = -C / (dot(m, g * g) + 1e-6);
    if (m.x * g.x > 1e-4) { add(u.x, lam * g.x * n); }
    if (m.y * g.y > 1e-4) { add(u.y, lam * g.y * n); }
    if (m.z * g.z > 1e-4) { add(w.x, -lam * g.z * n); }
    if (m.w * g.w > 1e-4) { add(w.y, -lam * g.w * n); }
  }
}`;

    const apply = `${head}${obstacles}
@group(0) @binding(0) var<storage, read_write> p: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> sum: array<vec4i>;
@group(0) @binding(2) var<storage, read> held: array<u32>;
@group(0) @binding(3) var<storage, read> obs: array<f32>;
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  let s = sum[v];
  sum[v] = vec4i(0);
  if (s.w <= 0 || held[v] != 0u) { return; }
  var x = p[v].xyz + vec3f(s.xyz) / (SCALE * f32(s.w)) * 1.3;
  x.y = max(x.y, OBS_OFFSET);
  let q = x;
  for (var k = 0u; k < 4u; k++) {
    let hit = nearestObstacleK(q, 48u, k);
    if (hit.d < 0.0) { x -= hit.d * hit.n; }
  }
  p[v] = vec4f(x, 1.0);
}`;

    // Edges that pass through a triangle: all five vertices get the mean of their displacements.
    const cross = `${head}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> p: array<vec4f>;
@group(0) @binding(3) var<storage, read> tri: array<vec4u>;
@group(0) @binding(4) var<storage, read> edge: array<vec2u>;
@group(0) @binding(5) var<storage, read> box: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> sum: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> stat: array<atomic<u32>>;
${addSum}
${vertexMain} {
  let e = id.x;
  if (e >= NE) { return; }
  let u = edge[e];
  let a = p[u.x].xyz; let b = p[u.y].xyz;
  let lo = min(a, b); let hi = max(a, b);
  let dir = b - a;
  for (var c = 0u; c < CT; c++) {
    if (apart(lo, hi, box[2u * c].xyz, box[2u * c + 1u].xyz)) { continue; }
    for (var k = c * CHUNK; k < min((c + 1u) * CHUNK, NT); k++) {
      let t = tri[k];
      let x = p[t.x].xyz; let y = p[t.y].xyz; let z = p[t.z].xyz;
      if (apart(lo, hi, min(min(x, y), z), max(max(x, y), z))) { continue; }
      if (any(t.xyz == u.xxx) || any(t.xyz == u.yyy)) { continue; }
      let e1 = y - x; let e2 = z - x;
      let hh = cross(dir, e2);
      let det = dot(e1, hh);
      if (abs(det) < 1e-13) { continue; }
      let f = 1.0 / det;
      let s = a - x;
      let uu = f * dot(s, hh);
      let q = cross(s, e1);
      let vv = f * dot(dir, q);
      let r = f * dot(e2, q);
      // a hair wider than the triangle, so rounding cannot hide a crossing
      if (uu < -HAIR || vv < -HAIR || uu + vv > 1.0 + HAIR || r < -HAIR || r > 1.0 + HAIR) { continue; }
      atomicAdd(&stat[0], 1u);
      let h = st.head * N;
      let m = 0.25 * (a - pos[h + u.x].xyz + b - pos[h + u.y].xyz)
        + (x - pos[h + t.x].xyz + y - pos[h + t.y].xyz + z - pos[h + t.z].xyz) / 6.0;
      add(u.x, m); add(u.y, m); add(t.x, m); add(t.y, m); add(t.z, m);
    }
  }
}`;

    const together = `${head}${obstacles}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read_write> p: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sum: array<vec4i>;
@group(0) @binding(4) var<storage, read> obs: array<f32>;
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  let s = sum[v];
  sum[v] = vec4i(0);
  if (s.w <= 0) { return; }
  var x = pos[st.head * N + v].xyz + vec3f(s.xyz) / (SCALE * f32(s.w));
  x.y = max(x.y, OBS_OFFSET);
  let q = x;
  for (var k = 0u; k < 4u; k++) {
    let hit = nearestObstacleK(q, 48u, k);
    if (hit.d < 0.0) { x -= hit.d * hit.n; }
  }
  p[v] = vec4f(x, 1.0);
}`;

    const backOff = (all) => `${head}
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read_write> p: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sum: array<vec4i>;
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  let s = sum[v];
  sum[v] = vec4i(0);
  let x0 = pos[st.head * N + v].xyz;
  ${all ? 'p[v] = vec4f(x0, 1.0);' : `if (s.w <= 0) { return; }
  let d = 0.5 * (p[v].xyz - x0);
  p[v] = vec4f(x0 + select(d, vec3f(0.0), dot(d, d) < 1e-7), 1.0);`}
}`;

    // Dispatch sizes for the next round: zero once a round finds no crossing.
    const next = `${head}
@group(0) @binding(0) var<storage, read_write> stat: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let on = select(0u, 1u, stat[0] > 0u);
  args[0] = on * ${Math.ceil(this.cT / 64)}u; args[1] = 1u; args[2] = 1u;
  args[4] = on * ${Math.ceil(this.nE / 64)}u; args[5] = 1u; args[6] = 1u;
  args[8] = on * ${Math.ceil(this.n / 64)}u; args[9] = 1u; args[10] = 1u;
  stat[1] = stat[0];
  stat[2] += on;
  stat[0] = 0u;
}`;

    const commit = `${head}
@group(0) @binding(0) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> st: St;
@group(0) @binding(2) var<storage, read> p: array<vec4f>;
${vertexMain} {
  let v = id.x;
  if (v >= N) { return; }
  pos[nextSlot(st.head) * N + v] = p[v];
}`;

    return [
      ['scInit', init, [b.pos, b.st, c.p, c.sum]],
      ['scBoxT', boxes('T'), [b.pos, b.st, c.p, c.tri, c.boxT]],
      ['scBoxE', boxes('E'), [b.pos, b.st, c.p, c.edge, c.boxE]],
      ['scFindV', findV, [b.pos, b.st, c.p, c.tri, c.boxT, c.candV]],
      ['scFindE', findE, [b.pos, b.st, c.p, c.edge, c.boxE, c.candE]],
      ['scSolveV', solveV, [b.pos, b.st, c.p, c.tri, c.candV, b.held, c.sum]],
      ['scSolveE', solveE, [b.pos, b.st, c.p, c.edge, c.candE, b.held, c.sum]],
      ['scApply', apply, [c.p, c.sum, b.held, b.obs]],
      ['scCross', cross, [b.pos, b.st, c.p, c.tri, c.edge, c.boxT, c.sum, c.stat]],
      ['scTogether', together, [b.pos, b.st, c.p, c.sum, b.obs]],
      ['scBackOff', backOff(false), [b.pos, b.st, c.p, c.sum]],
      ['scStop', backOff(true), [b.pos, b.st, c.p, c.sum]],
      ['scNext', next, [c.stat, c.args]],
      ['scCommit', commit, [b.pos, b.st, c.p]],
    ];
  }

  encode(run) {
    const wg = (x) => Math.ceil(x / 64);
    run('scInit', wg(this.n));
    run('scBoxT', wg(this.cT));
    run('scBoxE', wg(this.cE));
    run('scFindV', wg(this.n));
    run('scFindE', wg(this.nE));
    for (let i = 0; i < ITERS; i++) {
      run('scSolveV', wg(this.n));
      run('scSolveE', wg(this.nE));
      run('scApply', wg(this.n));
    }
    const { args } = this.buf;
    for (let i = 0; i <= TOGETHER + BACK_OFF; i++) {
      if (i === 0) {
        run('scBoxT', wg(this.cT));
        run('scCross', wg(this.nE));
      } else {
        run('scBoxT', args, 0);
        run('scCross', args, 16);
      }
      run('scNext', 1);
      run(i < TOGETHER ? 'scTogether' : i < TOGETHER + BACK_OFF ? 'scBackOff' : 'scStop', args, 32);
    }
    run('scCommit', wg(this.n));
  }
}
