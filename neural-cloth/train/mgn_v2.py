"""Multigrid V-Cycle Graph Neural Network (v2) for high-realism cloth simulation.

Upgrades over v1 (mgn_torch.py):
  * 4-level Geometric Multigrid V-cycle (strides 1, 2, 4, 8) with exact bilinear
    prolongation (coarse -> fine residual correction) and full-weighting restriction
    (fine -> coarse pooling). Every vertex gets unaliased global tension/release
    information across the full 31x31 towel in a single forward pass.
  * Ballistic Verlet gravity baseline: the network predicts non-gravitational
    acceleration residual around exact 1g free fall, eliminating hovering/slow fall.
  * 2-step velocity history (x2, x1, x0), exact per-node surface normal, discrete
    mean-curvature Laplacian, normal relative airflow, and boundary/corner indicator.
  * Relative velocities on both mesh edges (strain rate for viscoelastic damping)
    and world self-contact edges (approaching/sliding velocity for self-collision
    and cloth-on-cloth friction), plus signed gap to SELF_THICK.
  * SiLU activations throughout and SO(2)-symmetric zero-mean normalization.

The WebGPU engine (cloth-engine.js) mirrors this exact forward pass.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Physics / geometry constants (kept in sync with cloth.py and cloth-engine.js)
GRAVITY_Y = -9.81
FRAME_DT = 1.0 / 60.0
G_DT2_Y = GRAVITY_Y * FRAME_DT * FRAME_DT
SPACING = 0.02
OBS_OFFSET = 0.003
SELF_THICK = 0.008
SELF_EXCLUDE = 2.1 * SPACING
D_CLIP = 0.05
WORLD_R = 0.03
WORLD_K = 8
NBR_K = 8
UP_K = 4
DOWN_K = 9
STRIDES = (1, 2, 4, 8)
N_MAX = 31 * 31
LEVEL_MAX = (N_MAX, 16 * 16, 9 * 9, 5 * 5)
KB_LOG_MID, KB_LOG_HALF = -5.25, 1.0
WIND_SCALE = 4.0
GRIP_K = 2
GRIP_SCALE = 0.5
CONTACT_D = 0.006

# Input feature dimensions
# v0(3) + v1(3) + typ(2) + kin(3) + table(1) + obs_d(1) + obs_n(3) + obs_v(3)
# + mat(2) + wind(3) + n_surf(3) + lap(3) + vn_wind(1) + border(1) + grip(10*GRIP_K)
NODE_IN = 32 + 10 * GRIP_K  # 52
# u(2) + |u|(1) + dx(3) + |dx|(1) + strain(1) + dv(3)
EDGE_IN = 11
# dx(3) + |dx|(1) + gap(1) + dv(3)
WORLD_IN = 8

# Default V-cycle block counts: down[0,1,2], bot[3], up[2,1,0]
DEFAULT_V_CFG = {
    "version": 2,
    "latent": 128,
    "hidden": 128,
    "mlp_layers": 2,
    "down_steps": [2, 2, 2],
    "bot_steps": 3,
    "up_steps": [2, 2, 3],
    "activation": "silu",
}


# ---------------------------------------------------------------------------- mesh & multigrid tables (numpy)

def grid_tris(nx, ny):
    vid = lambda i, j: i * ny + j
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return np.array(tris, np.int32)


def grid_edges(nx, ny):
    vid = lambda i, j: i * ny + j
    edges = set()
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            tris = [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            for t in tris:
                for k in range(3):
                    p, q = t[k], t[(k + 1) % 3]
                    edges.add((min(p, q), max(p, q)))
    return sorted(edges)


def coarse_axis(n, s):
    idx = list(range(0, n, s))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def _axis_interp(fine_ax, coarse_ax):
    """For each fine coord in fine_ax, return (c0, c1, alpha) in coarse_ax."""
    out = []
    ci = 0
    nc = len(coarse_ax)
    for x in fine_ax:
        while ci + 1 < nc - 1 and coarse_ax[ci + 1] < x:
            ci += 1
        if x == coarse_ax[ci]:
            out.append((ci, ci, 0.0))
        elif ci + 1 < nc and x == coarse_ax[ci + 1]:
            out.append((ci + 1, ci + 1, 0.0))
        else:
            c0, c1 = ci, min(ci + 1, nc - 1)
            span = max(1, coarse_ax[c1] - coarse_ax[c0])
            out.append((c0, c1, float(x - coarse_ax[c0]) / span))
    return out


def graph_tables(nx, ny):
    """Padded multigrid tables for one cloth size (vertex id = i * ny + j)."""
    n = nx * ny
    out = {}
    axes = [(coarse_axis(nx, s), coarse_axis(ny, s)) for s in STRIDES]

    # Level 0: fine mesh edges (local idx == vertex id)
    nb0 = [[] for _ in range(n)]
    for a, b in grid_edges(nx, ny):
        nb0[a].append(b)
        nb0[b].append(a)
    nodes0 = np.full(LEVEL_MAX[0], N_MAX, np.int64)
    nodes0[:n] = np.arange(n)
    nbr0 = np.zeros((LEVEL_MAX[0], NBR_K), np.int64)
    mask0 = np.zeros((LEVEL_MAX[0], NBR_K), bool)
    deg0 = np.ones(LEVEL_MAX[0], np.float32)
    for v, lst in enumerate(nb0):
        nbr0[v, :len(lst)] = lst
        mask0[v, :len(lst)] = True
        deg0[v] = float(len(lst))
    valid0 = np.zeros(LEVEL_MAX[0], bool)
    valid0[:n] = True
    out.update(nodes0=nodes0, nbr0=nbr0, mask0=mask0, valid0=valid0, deg0=deg0)

    # Coarse levels 1..3: local node indices 0..m-1, 8-neighborhood on strided grid
    for lvl in range(1, len(STRIDES)):
        I, J = axes[lvl]
        ni, nj = len(I), len(J)
        m = ni * nj
        assert m <= LEVEL_MAX[lvl], (lvl, m, LEVEL_MAX[lvl])
        nodes = np.full(LEVEL_MAX[lvl], N_MAX, np.int64)
        nbr = np.zeros((LEVEL_MAX[lvl], NBR_K), np.int64)
        mask = np.zeros((LEVEL_MAX[lvl], NBR_K), bool)
        valid = np.zeros(LEVEL_MAX[lvl], bool)
        for a in range(ni):
            for b in range(nj):
                k = a * nj + b
                nodes[k] = I[a] * ny + J[b]
                valid[k] = True
                slot = 0
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        na, nb = a + da, b + db
                        if (da, db) != (0, 0) and 0 <= na < ni and 0 <= nb < nj:
                            nbr[k, slot] = na * nj + nb
                            mask[k, slot] = True
                            slot += 1
        out.update({f"nodes{lvl}": nodes, f"nbr{lvl}": nbr, f"mask{lvl}": mask, f"valid{lvl}": valid})

    # Inter-level prolongation (l+1 -> l) and full-weighting restriction (l -> l+1)
    for lvl in range(len(STRIDES) - 1):
        If, Jf = axes[lvl]
        Ic, Jc = axes[lvl + 1]
        nif, njf = len(If), len(Jf)
        nic, njc = len(Ic), len(Jc)
        nf, nc = nif * njf, nic * njc
        ai = _axis_interp(If, Ic)
        aj = _axis_interp(Jf, Jc)

        up_idx = np.zeros((LEVEL_MAX[lvl], UP_K), np.int64)
        up_w = np.zeros((LEVEL_MAX[lvl], UP_K), np.float32)
        down_acc = [{} for _ in range(nc)]

        for fa in range(nif):
            ca0, ca1, wa = ai[fa]
            for fb in range(njf):
                cb0, cb1, wb = aj[fb]
                r = fa * njf + fb
                corners = [
                    (ca0 * njc + cb0, (1.0 - wa) * (1.0 - wb)),
                    (ca1 * njc + cb0, wa * (1.0 - wb)),
                    (ca0 * njc + cb1, (1.0 - wa) * wb),
                    (ca1 * njc + cb1, wa * wb),
                ]
                # Deduplicate corners for clean weights (keeping 4 slots, unused weight=0)
                merged = {}
                for c, w in corners:
                    if w > 0.0:
                        merged[c] = merged.get(c, 0.0) + w
                for slot, (c, w) in enumerate(sorted(merged.items())):
                    up_idx[r, slot] = c
                    up_w[r, slot] = w
                    down_acc[c][r] = down_acc[c].get(r, 0.0) + w

        down_idx = np.zeros((LEVEL_MAX[lvl + 1], DOWN_K), np.int64)
        down_w = np.zeros((LEVEL_MAX[lvl + 1], DOWN_K), np.float32)
        for c in range(nc):
            items = sorted(down_acc[c].items())
            assert len(items) <= DOWN_K, f"level {lvl}->{lvl+1} coarse node {c} has {len(items)} fine nbrs > {DOWN_K}"
            tot = sum(w for _, w in items)
            for slot, (r, w) in enumerate(items):
                down_idx[c, slot] = r
                down_w[c, slot] = w / tot

        out.update({
            f"up_idx{lvl}": up_idx, f"up_w{lvl}": up_w,
            f"down_idx{lvl}": down_idx, f"down_w{lvl}": down_w,
        })

    # Per-vertex rest coords, tangent indices for surface normal, and border indicator
    rest = np.zeros((N_MAX, 2), np.float32)
    tan_idx = np.zeros((N_MAX, 4), np.int64)
    border = np.zeros(N_MAX, np.float32)
    for i in range(nx):
        for j in range(ny):
            v = i * ny + j
            rest[v, 0] = i * SPACING
            rest[v, 1] = j * SPACING
            tan_idx[v, 0] = max(i - 1, 0) * ny + j
            tan_idx[v, 1] = min(i + 1, nx - 1) * ny + j
            tan_idx[v, 2] = i * ny + max(j - 1, 0)
            tan_idx[v, 3] = i * ny + min(j + 1, ny - 1)
            border[v] = 0.5 * (int(i == 0 or i == nx - 1) + int(j == 0 or j == ny - 1))

    out.update(rest=rest, valid=valid0, tan_idx=tan_idx, border=border)
    return out


# ---------------------------------------------------------------------------- batched geometry helpers

def bgather(x, idx):
    """x [B, N, ...], idx [B, ...] -> x[b, idx[b]]."""
    B = x.shape[0]
    bi = torch.arange(B, device=x.device).view((B,) + (1,) * (idx.dim() - 1))
    return x[bi, idx]


def pad(x):
    return torch.cat([x, torch.zeros_like(x[:, :1])], 1)


def obstacle_sdf(x, obs):
    """Batched analytic SDF for table + spheres + capsules. x [B, N, 3]."""
    B, N, _ = x.shape
    d_table = x[..., 1:2]
    n_table = torch.tensor([0.0, 1.0, 0.0], device=x.device, dtype=x.dtype).expand(B, N, 1, 3)
    v_table = torch.zeros(B, N, 1, 3, device=x.device, dtype=x.dtype)

    ds = x[:, :, None, :] - obs["sph_c"][:, None]
    dist = torch.sqrt((ds * ds).sum(-1) + 1e-20)
    d_sph = torch.where(obs["sph_on"][:, None] > 0, dist - obs["sph_r"][:, None], torch.full_like(dist, float("inf")))
    n_sph = ds / dist[..., None]
    v_sph = obs["sph_v"][:, None].expand_as(ds)

    ca, cb = obs["cap_a"], obs["cap_b"]
    ab = cb - ca
    t = ((x[:, :, None, :] - ca[:, None]) * ab[:, None]).sum(-1) / ((ab * ab).sum(-1)[:, None] + 1e-12)
    t = t.clamp(0.0, 1.0)
    q = ca[:, None] + t[..., None] * ab[:, None]
    dq = x[:, :, None, :] - q
    dist = torch.sqrt((dq * dq).sum(-1) + 1e-20)
    d_cap = torch.where(obs["cap_on"][:, None] > 0, dist - obs["cap_r"][:, None], torch.full_like(dist, float("inf")))
    n_cap = dq / dist[..., None]
    v_cap = obs["cap_va"][:, None] + t[..., None] * (obs["cap_vb"] - obs["cap_va"])[:, None]

    d = torch.cat([d_table, d_sph, d_cap], 2) - OBS_OFFSET
    return d, torch.cat([n_table, n_sph, n_cap], 2), torch.cat([v_table, v_sph, v_cap], 2)


def world_neighbors(x, rest, valid):
    """Up to WORLD_K spatially close non-neighbor cloth vertices."""
    d2 = ((x[:, :, None] - x[:, None]) ** 2).sum(-1)
    r2 = ((rest[:, :, None] - rest[:, None]) ** 2).sum(-1)
    ok = (d2 < WORLD_R ** 2) & (r2 > SELF_EXCLUDE ** 2) & valid[:, :, None] & valid[:, None]
    val, idx = torch.topk(torch.where(ok, -d2, torch.full_like(d2, -float("inf"))), WORLD_K, dim=-1)
    return idx, torch.isfinite(val)


def grip_features(x0, rest, held):
    """Nearest GRIP_K active vertices in rest grid distance (ties -> lower index)."""
    B, N, _ = x0.shape
    cells = torch.round(rest / SPACING).long()
    d = cells[:, None] - cells[:, :, None]
    key = (d[..., 0] ** 2 + d[..., 1] ** 2) * 1024 + torch.arange(N, device=x0.device)[None, None]
    big = torch.iinfo(torch.int64).max
    val, idx = torch.topk(torch.where(held[:, None], key, torch.full_like(key, big)), GRIP_K, dim=-1, largest=False)
    on = (val < big)[..., None]
    off = torch.where(on, (bgather(x0, idx) - x0[:, :, None]) / GRIP_SCALE, torch.zeros(1, device=x0.device, dtype=x0.dtype))
    dist = torch.where(on, torch.sqrt((val // 1024).clamp(max=10 ** 6).to(x0.dtype))[..., None] * SPACING / GRIP_SCALE,
                       torch.zeros(1, device=x0.device, dtype=x0.dtype))
    return torch.cat([on.to(x0.dtype), off, dist], -1).reshape(B, N, 5 * GRIP_K)


def node_features(stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g):
    """Compute [B, N_MAX, NODE_IN] per-vertex input features."""
    vs = stats["vel_std"]
    vm = stats["vel_mean"]
    v0 = (x0 - x1 - vm) / vs
    v1 = (x1 - x2 - vm) / vs
    typ = torch.stack([~held, held], -1).to(x0.dtype)
    kin = torch.where(held[..., None], (kin_next - x0) / vs, torch.zeros_like(x0))
    table = ((x0[..., 1:2] - OBS_OFFSET) / D_CLIP).clamp(-0.5, 1.0)

    d, nrm, vel = obstacle_sdf(x0, obs)
    d, nrm, vel = d[..., 1:], nrm[..., 1:, :], vel[..., 1:, :]
    k = torch.argmin(d, -1)
    dn = torch.gather(d, 2, k[..., None])
    near = dn < D_CLIP
    nn_ = torch.where(near, torch.gather(nrm, 2, k[..., None, None].expand(-1, -1, 1, 3))[:, :, 0], torch.zeros_like(x0))
    nv = torch.gather(vel, 2, k[..., None, None].expand(-1, -1, 1, 3))[:, :, 0] * FRAME_DT / vs
    nv = torch.where(near, nv, torch.zeros_like(x0))
    dfeat = (dn / D_CLIP).clamp(-1.0, 1.0)

    B, N, _ = x0.shape
    mat = torch.stack([(torch.log10(kb) - KB_LOG_MID) / KB_LOG_HALF, mu], -1)[:, None].expand(B, N, 2)
    w = (wind / WIND_SCALE)[:, None].expand(B, N, 3)

    # Pure-geometry surface normal & discrete mean-curvature Laplacian
    tan = g["tan_idx"]  # [B, N, 4]: i-, i+, j-, j+
    ti = bgather(x0, tan[..., 1]) - bgather(x0, tan[..., 0])
    tj = bgather(x0, tan[..., 3]) - bgather(x0, tan[..., 2])
    n_raw = torch.cross(tj, ti, dim=-1)
    n_surf = n_raw / torch.sqrt((n_raw * n_raw).sum(-1, keepdim=True) + 1e-12)
    n_surf = torch.where(g["valid"][..., None], n_surf, torch.zeros_like(n_surf))

    # Discrete 1-ring Laplacian: mean of (x_j - x_i) / SPACING
    nb_dx = (bgather(x0, g["nbr0"]) - x0[:, :, None]) / SPACING
    lap = (nb_dx * g["mask0"][..., None].to(x0.dtype)).sum(2) / g["deg0"][..., None].clamp(min=1.0)
    lap = torch.where(g["valid"][..., None], lap, torch.zeros_like(lap))

    # Normal airflow relative to cloth surface
    v_mps = (x0 - x1) / FRAME_DT
    vn_wind = (((v_mps - wind[:, None]) * n_surf).sum(-1, keepdim=True) / WIND_SCALE).clamp(-4.0, 4.0)
    border = g["border"][..., None].to(x0.dtype)

    touching = (dn[..., 0] < CONTACT_D) & ~held & g["valid"]
    feats = torch.cat([
        v0, v1, typ, kin, table, dfeat, nn_, nv, mat, w,
        n_surf, lap, vn_wind, border,
        grip_features(x0, g["rest"], held),
        grip_features(x0, g["rest"], touching),
    ], -1)
    return torch.where(g["valid"][..., None], feats, torch.zeros_like(feats))


def edge_features(xp, vp, restp, nodes, nbr, scale, vel_std):
    """Level-l edge features [B, M_l, NBR_K, EDGE_IN].
    nodes: [B, M_l] global vertex ids (N_MAX=pad); nbr: [B, M_l, NBR_K] local level-l node indices.
    """
    send_vid = bgather(nodes, nbr)  # [B, M_l, NBR_K] global vertex ids
    recv_vid = nodes[:, :, None]    # [B, M_l, 1]
    u = (bgather(restp, send_vid) - bgather(restp, nodes)[:, :, None]) / scale
    dx = (bgather(xp, send_vid) - bgather(xp, nodes)[:, :, None]) / scale
    dv = (bgather(vp, send_vid) - bgather(vp, nodes)[:, :, None]) / vel_std
    lu = torch.sqrt((u * u).sum(-1, keepdim=True) + 1e-12)
    lx = torch.sqrt((dx * dx).sum(-1, keepdim=True) + 1e-12)
    return torch.cat([u, lu, dx, lx, (lx / lu - 1.0) * 10.0, dv], -1)


def world_edge_features(x, v_step, nbr, vel_std):
    """Dynamic self-contact edge features [B, N_MAX, WORLD_K, WORLD_IN]."""
    dx_raw = bgather(x, nbr) - x[:, :, None]
    lx_raw = torch.sqrt((dx_raw * dx_raw).sum(-1, keepdim=True) + 1e-12)
    dx = dx_raw / WORLD_R
    lx = lx_raw / WORLD_R
    gap = (lx_raw - SELF_THICK) / WORLD_R
    dv = (bgather(v_step, nbr) - v_step[:, :, None]) / vel_std
    return torch.cat([dx, lx, gap, dv], -1)


# ---------------------------------------------------------------------------- neural modules

class MLP(nn.Module):
    def __init__(self, din, hidden, layers, dout, layer_norm=True, out_scale=1.0):
        super().__init__()
        sizes = [din] + [hidden] * layers + [dout]
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
        for lin in self.layers:
            nn.init.trunc_normal_(lin.weight, std=1.0 / math.sqrt(lin.in_features), a=-2.0 / math.sqrt(lin.in_features), b=2.0 / math.sqrt(lin.in_features))
            nn.init.zeros_(lin.bias)
        if out_scale != 1.0:
            self.layers[-1].weight.data.mul_(out_scale)
        self.ln = nn.LayerNorm(dout, eps=1e-5) if layer_norm else None

    def forward(self, x):
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < len(self.layers) - 1:
                x = F.silu(x)
        if self.ln is not None:
            x = self.ln(x)
        return x


class FactoredEdgeMLP(nn.Module):
    """First linear layer split into W_e @ e + W_s @ v_send + W_r @ v_recv + b for fast GPU execution."""
    def __init__(self, latent, hidden, layers):
        super().__init__()
        self.l0 = nn.Linear(3 * latent, hidden)
        nn.init.trunc_normal_(self.l0.weight, std=1.0 / math.sqrt(3 * latent),
                              a=-2.0 / math.sqrt(3 * latent), b=2.0 / math.sqrt(3 * latent))
        nn.init.zeros_(self.l0.bias)
        self.tail = MLP(hidden, hidden, layers - 1, latent, layer_norm=True)

    def forward(self, e, v, nbr):
        """e [B, M, K, L], v [B, M, L], nbr [B, M, K] local indices -> [B, M, K, L]."""
        L = e.shape[-1]
        w = self.l0.weight  # [H, 3*L]
        we, ws, wr = w[:, :L], w[:, L:2 * L], w[:, 2 * L:]
        ps = F.linear(v, ws)  # [B, M, H]
        pr = F.linear(v, wr)  # [B, M, H]
        h = F.linear(e, we, self.l0.bias) + bgather(ps, nbr) + pr[:, :, None, :]
        return self.tail(F.silu(h))


class ProcessorBlock(nn.Module):
    def __init__(self, latent, hidden, mlp_layers, has_world=False):
        super().__init__()
        self.has_world = has_world
        self.edge = FactoredEdgeMLP(latent, hidden, mlp_layers)
        if has_world:
            self.world = FactoredEdgeMLP(latent, hidden, mlp_layers)
        self.node = MLP((3 if has_world else 2) * latent, hidden, mlp_layers, latent, layer_norm=True)

    def forward(self, v, e, nbr, mask, ew=None, wnbr=None, wmask=None):
        e_new = self.edge(e, v, nbr) * mask
        if self.has_world:
            ew_new = self.world(ew, v, wnbr) * wmask
            v = v + self.node(torch.cat([v, e_new.sum(2), ew_new.sum(2)], -1))
            ew = ew + ew_new
            e = e + e_new
            return v, e, ew
        v = v + self.node(torch.cat([v, e_new.sum(2)], -1))
        e = e + e_new
        return v, e


def restrict_op(v_fine, down_idx, down_w):
    """Full-weighting restriction fine -> coarse: [B, M_f, L] -> [B, M_c, L]."""
    return (bgather(v_fine, down_idx) * down_w[..., None]).sum(2)


def prolong_op(dv_coarse, up_idx, up_w):
    """Bilinear prolongation coarse -> fine: [B, M_c, L] -> [B, M_f, L]."""
    return (bgather(dv_coarse, up_idx) * up_w[..., None]).sum(2)


class ClothNetV2(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = dict(DEFAULT_V_CFG if cfg is None else cfg)
        L = self.cfg["latent"]
        H = self.cfg["hidden"]
        nl = self.cfg["mlp_layers"]
        self.down_steps = list(self.cfg["down_steps"])
        self.bot_steps = int(self.cfg["bot_steps"])
        self.up_steps = list(self.cfg["up_steps"])

        self.enc_node = MLP(NODE_IN, H, nl, L, layer_norm=True)
        self.enc_edge = nn.ModuleList([MLP(EDGE_IN, H, nl, L, layer_norm=True) for _ in STRIDES])
        self.enc_world = MLP(WORLD_IN, H, nl, L, layer_norm=True)

        self.down_blocks = nn.ModuleList([
            nn.ModuleList([ProcessorBlock(L, H, nl, has_world=(lvl == 0)) for _ in range(cnt)])
            for lvl, cnt in enumerate(self.down_steps)
        ])
        self.bot_blocks = nn.ModuleList([
            ProcessorBlock(L, H, nl, has_world=False) for _ in range(self.bot_steps)
        ])
        # up_steps corresponds to levels [2, 1, 0]
        self.up_blocks = nn.ModuleList([
            nn.ModuleList([ProcessorBlock(L, H, nl, has_world=(lvl == 0)) for _ in range(cnt)])
            for lvl, cnt in zip((2, 1, 0), self.up_steps)
        ])
        self.dec = MLP(L, H, nl, 3, layer_norm=False, out_scale=0.1)

    def forward_encoded(self, node_in, x0, v_step, vel_std, g, world_nbr, world_mask):
        v0 = self.enc_node(node_in)
        xp = pad(x0)
        vp = pad(v_step)
        restp = pad(g["rest"])

        es = []
        for l, s in enumerate(STRIDES):
            ef = edge_features(xp, vp, restp, g[f"nodes{l}"], g[f"nbr{l}"], s * SPACING, vel_std)
            es.append(self.enc_edge[l](ef))
        ew = self.enc_world(world_edge_features(x0, v_step, world_nbr, vel_std))
        wm = world_mask[..., None].to(v0.dtype)
        masks = [g[f"mask{l}"][..., None].to(v0.dtype) for l in range(len(STRIDES))]
        valids = [g[f"valid{l}"][..., None].to(v0.dtype) for l in range(len(STRIDES))]

        # ---- V-cycle Downward pass (levels 0 -> 1 -> 2 -> 3)
        vs = [None] * len(STRIDES)
        vs_in = [None] * len(STRIDES)

        # Level 0 down
        v = v0 * valids[0]
        for blk in self.down_blocks[0]:
            v, es[0], ew = blk(v, es[0], g["nbr0"], masks[0], ew, world_nbr, wm)
            v = v * valids[0]
        vs[0] = v

        # Levels 1, 2 down
        for lvl in (1, 2):
            v = restrict_op(vs[lvl - 1], g[f"down_idx{lvl - 1}"], g[f"down_w{lvl - 1}"]) * valids[lvl]
            vs_in[lvl] = v
            for blk in self.down_blocks[lvl]:
                v, es[lvl] = blk(v, es[lvl], g[f"nbr{lvl}"], masks[lvl])
                v = v * valids[lvl]
            vs[lvl] = v

        # Level 3 bottom (global solve!)
        v = restrict_op(vs[2], g["down_idx2"], g["down_w2"]) * valids[3]
        v3_in = v
        for blk in self.bot_blocks:
            v, es[3] = blk(v, es[3], g["nbr3"], masks[3])
            v = v * valids[3]

        # ---- V-cycle Upward pass (coarse-grid residual correction: 3 -> 2 -> 1 -> 0)
        # 3 -> 2
        v = (vs[2] + prolong_op(v - v3_in, g["up_idx2"], g["up_w2"])) * valids[2]
        for blk in self.up_blocks[0]:
            v, es[2] = blk(v, es[2], g["nbr2"], masks[2])
            v = v * valids[2]

        # 2 -> 1
        v = (vs[1] + prolong_op(v - vs_in[2], g["up_idx1"], g["up_w1"])) * valids[1]
        for blk in self.up_blocks[1]:
            v, es[1] = blk(v, es[1], g["nbr1"], masks[1])
            v = v * valids[1]

        # 1 -> 0
        v = (vs[0] + prolong_op(v - vs_in[1], g["up_idx0"], g["up_w0"])) * valids[0]
        for blk in self.up_blocks[2]:
            v, es[0], ew = blk(v, es[0], g["nbr0"], masks[0], ew, world_nbr, wm)
            v = v * valids[0]

        return self.dec(v)

    def predict(self, stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g):
        node_in = node_features(stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g)
        with torch.no_grad():
            world_nbr, world_mask = world_neighbors(x0, g["rest"], g["valid"])
        v_step = x0 - x1
        return self.forward_encoded(node_in, x0, v_step, stats["vel_std"], g, world_nbr, world_mask)


# ---------------------------------------------------------------------------- ballistic integration & projection

def project(x, obs):
    d, nrm, _ = obstacle_sdf(x, obs)
    push = (torch.where(torch.isfinite(d) & (d < 0), -d, torch.zeros_like(d))[..., None] * nrm).sum(2)
    return x + push


def integrate(stats, a_norm, x1, x0, kin_next, held, obs_next):
    """Ballistic Verlet step with exact gravity baseline + learned residual acceleration."""
    g_dt2 = torch.tensor([0.0, G_DT2_Y, 0.0], device=x0.device, dtype=x0.dtype)
    x_next = 2.0 * x0 - x1 + g_dt2 + a_norm * stats["acc_std"] + stats["acc_mean"]
    x_next = project(x_next, obs_next)
    return torch.where(held[..., None], kin_next, x_next)


def step(model, stats, x2, x1, x0, kin_next, held, obs, obs_next, kb, mu, wind, g, acc_clip=None):
    a = model.predict(stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g)
    if acc_clip is not None:
        a = a.clamp(-acc_clip, acc_clip)
    x_next = integrate(stats, a, x1, x0, kin_next, held, obs_next)
    x_next = torch.where(g["valid"][..., None], x_next, torch.zeros_like(x_next))
    return x_next, a


# ---------------------------------------------------------------------------- flat tensor export helper

def flatten_state(model):
    """Flatten ClothNetV2 weights in row-major [in, out] convention matching cloth-engine.js."""
    out = []

    def add_mlp(prefix, mlp):
        for i, lin in enumerate(mlp.layers):
            out.append((f"{prefix}.l{i}.w", lin.weight.detach().cpu().float().numpy().T.copy()))
            out.append((f"{prefix}.l{i}.b", lin.bias.detach().cpu().float().numpy().copy()))
        if mlp.ln is not None:
            out.append((f"{prefix}.ln.g", mlp.ln.weight.detach().cpu().float().numpy().copy()))
            out.append((f"{prefix}.ln.b", mlp.ln.bias.detach().cpu().float().numpy().copy()))

    def add_edge(prefix, emlp):
        out.append((f"{prefix}.l0.w", emlp.l0.weight.detach().cpu().float().numpy().T.copy()))
        out.append((f"{prefix}.l0.b", emlp.l0.bias.detach().cpu().float().numpy().copy()))
        for i, lin in enumerate(emlp.tail.layers, start=1):
            out.append((f"{prefix}.l{i}.w", lin.weight.detach().cpu().float().numpy().T.copy()))
            out.append((f"{prefix}.l{i}.b", lin.bias.detach().cpu().float().numpy().copy()))
        if emlp.tail.ln is not None:
            out.append((f"{prefix}.ln.g", emlp.tail.ln.weight.detach().cpu().float().numpy().copy()))
            out.append((f"{prefix}.ln.b", emlp.tail.ln.bias.detach().cpu().float().numpy().copy()))

    def add_block(prefix, blk):
        add_edge(f"{prefix}.edge", blk.edge)
        if blk.has_world:
            add_edge(f"{prefix}.world", blk.world)
        add_mlp(f"{prefix}.node", blk.node)

    add_mlp("enc_node", model.enc_node)
    for l, m in enumerate(model.enc_edge):
        add_mlp(f"enc_edge{l}", m)
    add_mlp("enc_world", model.enc_world)
    for lvl, blks in enumerate(model.down_blocks):
        for i, blk in enumerate(blks):
            add_block(f"down{lvl}_{i}", blk)
    for i, blk in enumerate(model.bot_blocks):
        add_block(f"bot3_{i}", blk)
    for lvl, blks in zip((2, 1, 0), model.up_blocks):
        for i, blk in enumerate(blks):
            add_block(f"up{lvl}_{i}", blk)
    add_mlp("dec", model.dec)
    return out
