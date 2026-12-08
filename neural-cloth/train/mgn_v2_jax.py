"""JAX/XLA implementation of ClothNetV2 (Multigrid V-Cycle Cloth GNN).

Exact op-for-op mirror of mgn_v2.py and cloth-engine.js, enabling XLA-fused
multi-step differentiable BPTT training directly in Nitro's existing JAX+Optax CUDA venv.
"""
import numpy as np
import jax
import jax.numpy as jnp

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

NODE_IN = 32 + 10 * GRIP_K  # 52
EDGE_IN = 11
WORLD_IN = 8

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
    """Padded multigrid tables for one cloth size (identical to mgn_v2.graph_tables)."""
    n = nx * ny
    out = {}
    axes = [(coarse_axis(nx, s), coarse_axis(ny, s)) for s in STRIDES]

    nb0 = [[] for _ in range(n)]
    for a, b in grid_edges(nx, ny):
        nb0[a].append(b)
        nb0[b].append(a)
    nodes0 = np.full(LEVEL_MAX[0], N_MAX, np.int32)
    nodes0[:n] = np.arange(n)
    nbr0 = np.zeros((LEVEL_MAX[0], NBR_K), np.int32)
    mask0 = np.zeros((LEVEL_MAX[0], NBR_K), bool)
    deg0 = np.ones(LEVEL_MAX[0], np.float32)
    for v, lst in enumerate(nb0):
        nbr0[v, :len(lst)] = lst
        mask0[v, :len(lst)] = True
        deg0[v] = float(len(lst))
    valid0 = np.zeros(LEVEL_MAX[0], bool)
    valid0[:n] = True
    out.update(nodes0=nodes0, nbr0=nbr0, mask0=mask0, valid0=valid0, deg0=deg0)

    for lvl in range(1, len(STRIDES)):
        I, J = axes[lvl]
        ni, nj = len(I), len(J)
        m = ni * nj
        assert m <= LEVEL_MAX[lvl]
        nodes = np.full(LEVEL_MAX[lvl], N_MAX, np.int32)
        nbr = np.zeros((LEVEL_MAX[lvl], NBR_K), np.int32)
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

    for lvl in range(len(STRIDES) - 1):
        If, Jf = axes[lvl]
        Ic, Jc = axes[lvl + 1]
        nif, njf = len(If), len(Jf)
        nic, njc = len(Ic), len(Jc)
        nc = nic * njc
        ai = _axis_interp(If, Ic)
        aj = _axis_interp(Jf, Jc)

        up_idx = np.zeros((LEVEL_MAX[lvl], UP_K), np.int32)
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
                merged = {}
                for c, w in corners:
                    if w > 0.0:
                        merged[c] = merged.get(c, 0.0) + w
                for slot, (c, w) in enumerate(sorted(merged.items())):
                    up_idx[r, slot] = c
                    up_w[r, slot] = w
                    down_acc[c][r] = down_acc[c].get(r, 0.0) + w

        down_idx = np.zeros((LEVEL_MAX[lvl + 1], DOWN_K), np.int32)
        down_w = np.zeros((LEVEL_MAX[lvl + 1], DOWN_K), np.float32)
        for c in range(nc):
            items = sorted(down_acc[c].items())
            assert len(items) <= DOWN_K
            tot = sum(w for _, w in items)
            for slot, (r, w) in enumerate(items):
                down_idx[c, slot] = r
                down_w[c, slot] = w / tot

        out.update({
            f"up_idx{lvl}": up_idx, f"up_w{lvl}": up_w,
            f"down_idx{lvl}": down_idx, f"down_w{lvl}": down_w,
        })

    rest = np.zeros((N_MAX, 2), np.float32)
    tan_idx = np.zeros((N_MAX, 4), np.int32)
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


# ---------------------------------------------------------------------------- params

def _init_linear(key, din, dout, scale=1.0):
    w = jax.random.truncated_normal(key, -2.0, 2.0, (din, dout), dtype=jnp.float32) * (scale / np.sqrt(din))
    return {"w": w, "b": jnp.zeros((dout,), dtype=jnp.float32)}


def _init_mlp(key, din, hidden, layers, dout, layer_norm=True, out_scale=1.0):
    sizes = [din] + [hidden] * layers + [dout]
    keys = jax.random.split(key, len(sizes) - 1)
    lyrs = [
        _init_linear(k, a, b, scale=(out_scale if i == len(sizes) - 2 else 1.0))
        for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:]))
    ]
    p = {"layers": lyrs}
    if layer_norm:
        p["ln"] = {"g": jnp.ones((dout,), dtype=jnp.float32), "b": jnp.zeros((dout,), dtype=jnp.float32)}
    return p


def _init_block(key, L, H, nl, has_world):
    k1, k2, k3 = jax.random.split(key, 3)
    blk = {
        "edge": _init_mlp(k1, 3 * L, H, nl, L),
        "node": _init_mlp(k2, (3 if has_world else 2) * L, H, nl, L),
    }
    if has_world:
        blk["world"] = _init_mlp(k3, 3 * L, H, nl, L)
    return blk


def init_params(key, cfg=None):
    cfg = dict(DEFAULT_V_CFG if cfg is None else cfg)
    L, H, nl = cfg["latent"], cfg["hidden"], cfg["mlp_layers"]
    n_keys = 10 + sum(cfg["down_steps"]) + cfg["bot_steps"] + sum(cfg["up_steps"])
    keys = iter(jax.random.split(key, n_keys))
    down = [
        [_init_block(next(keys), L, H, nl, has_world=(lvl == 0)) for _ in range(cnt)]
        for lvl, cnt in enumerate(cfg["down_steps"])
    ]
    bot = [_init_block(next(keys), L, H, nl, has_world=False) for _ in range(cfg["bot_steps"])]
    up = [
        [_init_block(next(keys), L, H, nl, has_world=(lvl == 0)) for _ in range(cnt)]
        for lvl, cnt in zip((2, 1, 0), cfg["up_steps"])
    ]
    return {
        "enc_node": _init_mlp(next(keys), NODE_IN, H, nl, L),
        "enc_edge": [_init_mlp(next(keys), EDGE_IN, H, nl, L) for _ in STRIDES],
        "enc_world": _init_mlp(next(keys), WORLD_IN, H, nl, L),
        "down": down,
        "bot": bot,
        "up": up,
        "dec": _init_mlp(next(keys), L, H, nl, 3, layer_norm=False, out_scale=0.1),
    }


def flatten_params(params):
    """Flatten param tree in exact cloth-engine.js naming & [in, out] row-major order."""
    out = []

    def add_mlp(prefix, p):
        for i, lyr in enumerate(p["layers"]):
            out.append((f"{prefix}.l{i}.w", np.asarray(lyr["w"], np.float32)))
            out.append((f"{prefix}.l{i}.b", np.asarray(lyr["b"], np.float32)))
        if "ln" in p:
            out.append((f"{prefix}.ln.g", np.asarray(p["ln"]["g"], np.float32)))
            out.append((f"{prefix}.ln.b", np.asarray(p["ln"]["b"], np.float32)))

    def add_block(prefix, blk):
        add_mlp(f"{prefix}.edge", blk["edge"])
        if "world" in blk:
            add_mlp(f"{prefix}.world", blk["world"])
        add_mlp(f"{prefix}.node", blk["node"])

    add_mlp("enc_node", params["enc_node"])
    for l, p in enumerate(params["enc_edge"]):
        add_mlp(f"enc_edge{l}", p)
    add_mlp("enc_world", params["enc_world"])
    for lvl, blks in enumerate(params["down"]):
        for i, blk in enumerate(blks):
            add_block(f"down{lvl}_{i}", blk)
    for i, blk in enumerate(params["bot"]):
        add_block(f"bot3_{i}", blk)
    for lvl, blks in zip((2, 1, 0), params["up"]):
        for i, blk in enumerate(blks):
            add_block(f"up{lvl}_{i}", blk)
    add_mlp("dec", params["dec"])
    return out


# ---------------------------------------------------------------------------- forward ops (single cloth, vmap for batch)

def _mlp(p, x, compute_dtype=jnp.float32):
    x = x.astype(compute_dtype)
    layers = p["layers"]
    for i, lyr in enumerate(layers):
        x = x @ lyr["w"].astype(compute_dtype) + lyr["b"].astype(compute_dtype)
        if i < len(layers) - 1:
            x = jax.nn.silu(x)
    if "ln" in p:
        xf = x.astype(jnp.float32)
        mu = jnp.mean(xf, -1, keepdims=True)
        var = jnp.mean((xf - mu) ** 2, -1, keepdims=True)
        xf = (xf - mu) * jax.lax.rsqrt(var + 1e-5) * p["ln"]["g"] + p["ln"]["b"]
        return xf.astype(compute_dtype)
    return x.astype(jnp.float32)


def _edge_mlp(p, e, v, nbr, compute_dtype=jnp.float32):
    L = e.shape[-1]
    first = p["layers"][0]
    w = first["w"].astype(compute_dtype)
    ec = e.astype(compute_dtype)
    vc = v.astype(compute_dtype)
    ps = vc @ w[L:2 * L]
    pr = vc @ w[2 * L:]
    h = ec @ w[:L] + ps[nbr] + pr[:, None, :] + first["b"].astype(compute_dtype)
    return _mlp({"layers": p["layers"][1:], "ln": p["ln"]}, jax.nn.silu(h), compute_dtype=compute_dtype)


def obstacle_sdf(x, obs):
    n = x.shape[0]
    d_table = x[:, 1:2]
    n_table = jnp.broadcast_to(jnp.array([0.0, 1.0, 0.0], jnp.float32), (n, 1, 3))
    v_table = jnp.zeros((n, 1, 3), jnp.float32)

    sc, sr, son, sv = obs["sph_c"], obs["sph_r"], obs["sph_on"], obs["sph_v"]
    ds = x[:, None, :] - sc[None]
    dist = jnp.sqrt(jnp.sum(ds * ds, -1) + 1e-20)
    d_sph = jnp.where(son[None] > 0, dist - sr[None], jnp.inf)
    n_sph = ds / dist[..., None]
    v_sph = jnp.broadcast_to(sv[None], ds.shape)

    ca, cb, cr, con = obs["cap_a"], obs["cap_b"], obs["cap_r"], obs["cap_on"]
    va, vb = obs["cap_va"], obs["cap_vb"]
    ab = cb - ca
    t = jnp.clip(jnp.sum((x[:, None, :] - ca[None]) * ab[None], -1) / (jnp.sum(ab * ab, -1)[None] + 1e-12), 0.0, 1.0)
    q = ca[None] + t[..., None] * ab[None]
    dq = x[:, None, :] - q
    dist = jnp.sqrt(jnp.sum(dq * dq, -1) + 1e-20)
    d_cap = jnp.where(con[None] > 0, dist - cr[None], jnp.inf)
    n_cap = dq / dist[..., None]
    v_cap = va[None] + t[..., None] * (vb - va)[None]

    d = jnp.concatenate([d_table, d_sph, d_cap], 1) - OBS_OFFSET
    return d, jnp.concatenate([n_table, n_sph, n_cap], 1), jnp.concatenate([v_table, v_sph, v_cap], 1)


def world_neighbors(x, rest, valid):
    d2 = jnp.sum((x[:, None] - x[None]) ** 2, -1)
    r2 = jnp.sum((rest[:, None] - rest[None]) ** 2, -1)
    ok = (d2 < WORLD_R ** 2) & (r2 > SELF_EXCLUDE ** 2) & valid[:, None] & valid[None]
    val, idx = jax.lax.top_k(jnp.where(ok, -d2, -jnp.inf), WORLD_K)
    return idx, jnp.isfinite(val)


def grip_features(x0, rest, held):
    n = x0.shape[0]
    big = jnp.iinfo(jnp.int32).max
    cells = jnp.round(rest / SPACING).astype(jnp.int32)
    d = cells[None] - cells[:, None]
    key = (d[..., 0] ** 2 + d[..., 1] ** 2) * 1024 + jnp.arange(n, dtype=jnp.int32)[None]
    neg, idx = jax.lax.top_k(-jnp.where(held[None], key, big), GRIP_K)
    on = (-neg < big)[..., None]
    off = jnp.where(on, (x0[idx] - x0[:, None]) / GRIP_SCALE, 0.0)
    dist = jnp.where(on, jnp.sqrt(((-neg) // 1024).astype(jnp.float32))[..., None] * SPACING / GRIP_SCALE, 0.0)
    return jnp.concatenate([on.astype(jnp.float32), off, dist], -1).reshape(n, 5 * GRIP_K)


def node_features(stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g):
    vs, vm = stats["vel_std"], stats["vel_mean"]
    v0 = (x0 - x1 - vm) / vs
    v1 = (x1 - x2 - vm) / vs
    typ = jnp.stack([~held, held], -1).astype(jnp.float32)
    kin = jnp.where(held[:, None], (kin_next - x0) / vs, 0.0)
    table = jnp.clip((x0[:, 1:2] - OBS_OFFSET) / D_CLIP, -0.5, 1.0)

    d, nrm, vel = obstacle_sdf(x0, obs)
    d, nrm, vel = d[:, 1:], nrm[:, 1:], vel[:, 1:]
    k = jnp.argmin(d, 1)
    dn = jnp.take_along_axis(d, k[:, None], 1)
    near = dn < D_CLIP
    nn = jnp.where(near, jnp.take_along_axis(nrm, k[:, None, None], 1)[:, 0], 0.0)
    nv = jnp.where(near, jnp.take_along_axis(vel, k[:, None, None], 1)[:, 0] * FRAME_DT / vs, 0.0)
    dfeat = jnp.clip(dn / D_CLIP, -1.0, 1.0)

    n = x0.shape[0]
    mat = jnp.broadcast_to(jnp.stack([(jnp.log10(kb) - KB_LOG_MID) / KB_LOG_HALF, mu]), (n, 2))
    w = jnp.broadcast_to(wind / WIND_SCALE, (n, 3))

    tan = g["tan_idx"]
    ti = x0[tan[:, 1]] - x0[tan[:, 0]]
    tj = x0[tan[:, 3]] - x0[tan[:, 2]]
    n_raw = jnp.cross(tj, ti)
    n_surf = n_raw / jnp.sqrt(jnp.sum(n_raw * n_raw, -1, keepdims=True) + 1e-12)
    n_surf = jnp.where(g["valid"][:, None], n_surf, 0.0)

    nb_dx = (x0[g["nbr0"]] - x0[:, None]) / SPACING
    lap = jnp.sum(nb_dx * g["mask0"][..., None].astype(jnp.float32), 1) / jnp.maximum(g["deg0"][:, None], 1.0)
    lap = jnp.where(g["valid"][:, None], lap, 0.0)

    v_mps = (x0 - x1) / FRAME_DT
    vn_wind = jnp.clip(jnp.sum((v_mps - wind[None]) * n_surf, -1, keepdims=True) / WIND_SCALE, -4.0, 4.0)
    border = g["border"][:, None]

    touching = (dn[:, 0] < CONTACT_D) & ~held & g["valid"]
    feats = jnp.concatenate([
        v0, v1, typ, kin, table, dfeat, nn, nv, mat, w,
        n_surf, lap, vn_wind, border,
        grip_features(x0, g["rest"], held),
        grip_features(x0, g["rest"], touching),
    ], -1)
    return jnp.where(g["valid"][:, None], feats, 0.0)


def _pad(x):
    return jnp.concatenate([x, jnp.zeros((1,) + x.shape[1:], x.dtype)], 0)


def edge_features(xp, vp, restp, nodes, nbr, scale, vel_std):
    send_vid = nodes[nbr]
    u = (restp[send_vid] - restp[nodes][:, None]) / scale
    dx = (xp[send_vid] - xp[nodes][:, None]) / scale
    dv = (vp[send_vid] - vp[nodes][:, None]) / vel_std
    lu = jnp.sqrt(jnp.sum(u * u, -1, keepdims=True) + 1e-12)
    lx = jnp.sqrt(jnp.sum(dx * dx, -1, keepdims=True) + 1e-12)
    return jnp.concatenate([u, lu, dx, lx, (lx / lu - 1.0) * 10.0, dv], -1)


def world_edge_features(x, v_step, nbr, vel_std):
    dx_raw = x[nbr] - x[:, None]
    lx_raw = jnp.sqrt(jnp.sum(dx_raw * dx_raw, -1, keepdims=True) + 1e-12)
    dx = dx_raw / WORLD_R
    lx = lx_raw / WORLD_R
    gap = (lx_raw - SELF_THICK) / WORLD_R
    dv = (v_step[nbr] - v_step[:, None]) / vel_std
    return jnp.concatenate([dx, lx, gap, dv], -1)


def _restrict(vf, down_idx, down_w):
    return jnp.sum(vf[down_idx] * down_w[..., None].astype(vf.dtype), 1)


def _prolong(dvc, up_idx, up_w):
    return jnp.sum(dvc[up_idx] * up_w[..., None].astype(dvc.dtype), 1)


@jax.checkpoint
def _run_block_mesh(blk, v, e, nbr, mask):
    dt = v.dtype
    e_new = _edge_mlp(blk["edge"], e, v, nbr, dt) * mask
    v = v + _mlp(blk["node"], jnp.concatenate([v, jnp.sum(e_new, 1)], -1), dt)
    return v, e + e_new


@jax.checkpoint
def _run_block_world(blk, v, e, nbr, mask, ew, wnbr, wmask):
    dt = v.dtype
    e_new = _edge_mlp(blk["edge"], e, v, nbr, dt) * mask
    ew_new = _edge_mlp(blk["world"], ew, v, wnbr, dt) * wmask
    v = v + _mlp(blk["node"], jnp.concatenate([v, jnp.sum(e_new, 1), jnp.sum(ew_new, 1)], -1), dt)
    return v, e + e_new, ew + ew_new


def _run_block(blk, v, e, nbr, mask, dt, ew=None, wnbr=None, wmask=None):
    if ew is not None:
        return _run_block_world(blk, v, e, nbr, mask, ew, wnbr, wmask)
    return _run_block_mesh(blk, v, e, nbr, mask)


def forward(params, node_in, x0, v_step, vel_std, g, world_nbr, world_mask, use_bf16=False):
    dt = jnp.bfloat16 if use_bf16 else jnp.float32
    v0 = _mlp(params["enc_node"], node_in, dt)
    xp, vp, restp = _pad(x0), _pad(v_step), _pad(g["rest"])
    es = [
        _mlp(params["enc_edge"][l], edge_features(xp, vp, restp, g[f"nodes{l}"], g[f"nbr{l}"], s * SPACING, vel_std), dt)
        for l, s in enumerate(STRIDES)
    ]
    ew = _mlp(params["enc_world"], world_edge_features(x0, v_step, world_nbr, vel_std), dt)
    wm = world_mask[..., None].astype(dt)
    masks = [g[f"mask{l}"][..., None].astype(dt) for l in range(len(STRIDES))]
    valids = [g[f"valid{l}"][..., None].astype(dt) for l in range(len(STRIDES))]

    vs = [None] * len(STRIDES)
    vs_in = [None] * len(STRIDES)

    v = v0 * valids[0]
    for blk in params["down"][0]:
        v, es[0], ew = _run_block(blk, v, es[0], g["nbr0"], masks[0], dt, ew, world_nbr, wm)
        v = v * valids[0]
    vs[0] = v

    for lvl in (1, 2):
        v = _restrict(vs[lvl - 1], g[f"down_idx{lvl - 1}"], g[f"down_w{lvl - 1}"]) * valids[lvl]
        vs_in[lvl] = v
        for blk in params["down"][lvl]:
            v, es[lvl] = _run_block(blk, v, es[lvl], g[f"nbr{lvl}"], masks[lvl], dt)
            v = v * valids[lvl]
        vs[lvl] = v

    v = _restrict(vs[2], g["down_idx2"], g["down_w2"]) * valids[3]
    v3_in = v
    for blk in params["bot"]:
        v, es[3] = _run_block(blk, v, es[3], g["nbr3"], masks[3], dt)
        v = v * valids[3]

    v = (vs[2] + _prolong(v - v3_in, g["up_idx2"], g["up_w2"])) * valids[2]
    for blk in params["up"][0]:
        v, es[2] = _run_block(blk, v, es[2], g["nbr2"], masks[2], dt)
        v = v * valids[2]

    v = (vs[1] + _prolong(v - vs_in[2], g["up_idx1"], g["up_w1"])) * valids[1]
    for blk in params["up"][1]:
        v, es[1] = _run_block(blk, v, es[1], g["nbr1"], masks[1], dt)
        v = v * valids[1]

    v = (vs[0] + _prolong(v - vs_in[1], g["up_idx0"], g["up_w0"])) * valids[0]
    for blk in params["up"][2]:
        v, es[0], ew = _run_block(blk, v, es[0], g["nbr0"], masks[0], dt, ew, world_nbr, wm)
        v = v * valids[0]

    return _mlp(params["dec"], v, dt)


def predict(params, stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g, use_bf16=False):
    node_in = node_features(stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g)
    wnbr, wmask = world_neighbors(jax.lax.stop_gradient(x0), g["rest"], g["valid"])
    return forward(params, node_in, x0, x0 - x1, stats["vel_std"], g, wnbr, wmask, use_bf16=use_bf16)


def project(x, obs):
    d, nrm, _ = obstacle_sdf(x, obs)
    push = jnp.sum(jnp.where(jnp.isfinite(d) & (d < 0), -d, 0.0)[..., None] * nrm, 1)
    return x + push


def integrate(stats, a_norm, x1, x0, kin_next, held, obs_next):
    g_dt2 = jnp.array([0.0, G_DT2_Y, 0.0], jnp.float32)
    x_next = 2.0 * x0 - x1 + g_dt2 + a_norm * stats["acc_std"] + stats["acc_mean"]
    x_next = project(x_next, obs_next)
    return jnp.where(held[:, None], kin_next, x_next)
