"""XLA-fused multi-stage BPTT trainer for ClothNetV2 in JAX + Optax (low-RAM / low-VRAM edition).

Key memory optimizations for 8 GB VRAM / 7.6 GiB WSL RAM:
  * Trajectory pool lives in CPU NumPy; only the sampled [B, K+3, N_MAX, 3] window is sent to GPU.
  * Synthetic still-on-table zero-creep samples are injected cleanly into the sampled batch (zero
    extra XLA graph overhead, and automatically get full K-step BPTT zero-creep supervision!).
  * Block-level + step-level jax.checkpoint keeps peak VRAM under ~2.5 GB even for 8-step BPTT.
"""
import argparse
import glob
import math
import os
import pickle
import random
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

import mgn_v2_jax as M

SCENE_KEYS = ["h_vid", "h_t0", "h_t1", "sph_c", "sph_r", "sph_on", "cap_a", "cap_b", "cap_r", "cap_on", "wind", "kb", "mu"]
GRAPH_KEYS = [
    "nodes0", "nbr0", "mask0", "valid0", "deg0",
    "nodes1", "nbr1", "mask1", "valid1",
    "nodes2", "nbr2", "mask2", "valid2",
    "nodes3", "nbr3", "mask3", "valid3",
    "up_idx0", "up_w0", "down_idx0", "down_w0",
    "up_idx1", "up_w1", "down_idx1", "down_w1",
    "up_idx2", "up_w2", "down_idx2", "down_w2",
    "rest", "valid", "tan_idx", "border",
]
HUBER_DELTA = 3.0
ACC_CLIP = 50.0
_TABLES = {}


def tables(size):
    if size not in _TABLES:
        _TABLES[size] = M.graph_tables(*size)
    return _TABLES[size]


def load_chunk(path):
    with np.load(path) as z:
        size = tuple(int(v) for v in z["size"])
        pos = z["pos"]
        B, T1, n, _ = pos.shape
        out = {"pos": np.zeros((B, T1, M.N_MAX, 3), np.float32)}
        out["pos"][:, :, :n] = pos
        for k in SCENE_KEYS:
            out[k] = z[k]
        kinds = z["kinds"] if "kinds" in z else np.array(["unknown"] * B)
    for k, v in tables(size).items():
        out[k] = np.broadcast_to(v, (B,) + v.shape).copy()
    ok = np.isfinite(pos).all((1, 2, 3)) & (pos[..., 1].min((1, 2)) > 0.0)
    if not ok.all():
        print(f"{os.path.basename(path)}: dropping {int((~ok).sum())} bad clip(s)", flush=True)
        out = {k: v[ok] for k, v in out.items()}
        kinds = kinds[ok]
    out["size"] = np.array([size] * out["pos"].shape[0])
    out["kinds"] = kinds
    return out


def compute_symmetric_stats(files, noise_std=3e-4, noise_gamma=0.1, max_chunks=8):
    v_xz_sq, v_y_sq, a_xz_sq, a_y_sq, count = 0.0, 0.0, 0.0, 0.0, 0
    g_dt2 = np.array([0.0, M.G_DT2_Y, 0.0], np.float64)
    for path in files[:max_chunks]:
        ch = load_chunk(path)
        pos, valid = ch["pos"].astype(np.float64), ch["valid"]
        if len(pos) == 0:
            continue
        m = np.broadcast_to(valid[:, None], pos[:, 1:].shape[:3])
        vel = (pos[:, 1:] - pos[:, :-1])[m]
        m2 = np.broadcast_to(valid[:, None], pos[:, 2:].shape[:3])
        acc = (pos[:, 2:] - 2.0 * pos[:, 1:-1] + pos[:, :-2] - g_dt2)[m2]
        v_xz_sq += 0.5 * (np.sum(vel[:, 0] ** 2) + np.sum(vel[:, 2] ** 2))
        v_y_sq += np.sum(vel[:, 1] ** 2)
        a_xz_sq += 0.5 * (np.sum(acc[:, 0] ** 2) + np.sum(acc[:, 2] ** 2))
        a_y_sq += np.sum(acc[:, 1] ** 2)
        count += len(acc)
    v_xz = math.sqrt(v_xz_sq / max(count, 1) + noise_std ** 2)
    v_y = math.sqrt(v_y_sq / max(count, 1) + noise_std ** 2)
    a_noise = ((1.0 + noise_gamma) * noise_std) ** 2
    a_xz = math.sqrt(a_xz_sq / max(count, 1) + a_noise)
    a_y = math.sqrt(a_y_sq / max(count, 1) + a_noise)
    return {
        "vel_mean": np.zeros(3, np.float32),
        "vel_std": np.array([v_xz, v_y, v_xz], np.float32),
        "acc_mean": np.zeros(3, np.float32),
        "acc_std": np.array([a_xz, a_y, a_xz], np.float32),
    }


def graph_of(sc):
    return {k: sc[k] for k in GRAPH_KEYS}


def held_at(sc, t):
    active = (sc["h_vid"] >= 0) & (sc["h_t0"] <= t) & (t < sc["h_t1"])
    idx = jnp.where(active, sc["h_vid"], M.N_MAX)
    return jnp.zeros(M.N_MAX, bool).at[idx].set(True, mode="drop")


def obs_at(sc, t):
    tmax = sc["sph_c"].shape[0] - 1
    tc = jnp.minimum(t, tmax)
    nxt = jnp.minimum(t + 1, tmax)
    return {
        "sph_c": sc["sph_c"][tc], "sph_v": (sc["sph_c"][nxt] - sc["sph_c"][tc]) / M.FRAME_DT,
        "sph_r": sc["sph_r"], "sph_on": sc["sph_on"],
        "cap_a": sc["cap_a"][tc], "cap_b": sc["cap_b"][tc],
        "cap_va": (sc["cap_a"][nxt] - sc["cap_a"][tc]) / M.FRAME_DT,
        "cap_vb": (sc["cap_b"][nxt] - sc["cap_b"][tc]) / M.FRAME_DT,
        "cap_r": sc["cap_r"], "cap_on": sc["cap_on"],
    }


def grip_kin(sc, t, x0, grip_off, grip_on):
    vid = jnp.maximum(sc["h_vid"], 0)
    active = (sc["h_vid"] >= 0) & (sc["h_t0"] <= t) & (t < sc["h_t1"])
    new = active & ~grip_on
    teacher = sc["pos"][t, vid]
    grip_off = jnp.where(new[:, None], x0[vid] - teacher, grip_off)
    grip_on = grip_on | new
    nxt = sc["pos"][t + 1]
    idx = jnp.where(active, vid, M.N_MAX)
    nxt = nxt.at[idx].add(jnp.where(active[:, None], grip_off, 0.0), mode="drop")
    return nxt, grip_off, grip_on


def strain_penalty(x, g):
    dx = x[g["nbr0"]] - x[:, None]
    du = g["rest"][g["nbr0"]] - g["rest"][:, None]
    strain = jnp.sqrt(jnp.sum(dx * dx, -1) + 1e-12) / jnp.sqrt(jnp.sum(du * du, -1) + 1e-12) - 1.0
    m = g["mask0"]
    return jnp.sum(jnp.where(m, strain ** 2, 0.0)) / jnp.maximum(jnp.sum(m), 1.0) / (0.01 ** 2)


def self_pen_penalty(x, g):
    wnbr, wmask = M.world_neighbors(jax.lax.stop_gradient(x), g["rest"], g["valid"])
    diff = x[:, None] - x[wnbr]
    dist = jnp.sqrt(jnp.sum(diff * diff, -1) + 1e-12)
    pen = jnp.maximum(M.SELF_THICK - dist, 0.0)
    return jnp.sum(jnp.where(wmask, (pen / 0.002) ** 2, 0.0)) / jnp.maximum(jnp.sum(g["valid"]), 1.0)


def huber(err, delta=HUBER_DELTA):
    a = jnp.abs(err)
    return jnp.where(a < delta, 0.5 * a * a, delta * (a - 0.5 * delta)) * 2.0


def rotate_chunk_np(chunk, rng):
    k = chunk["pos"].shape[0]
    th = rng.uniform(0.0, 2.0 * np.pi, size=k).astype(np.float32)
    cs, sn = np.cos(th), np.sin(th)
    shift = rng.uniform(-0.15, 0.15, size=(k, 2)).astype(np.float32)
    out = {key: v.copy() if key in ("pos", "sph_c", "cap_a", "cap_b", "wind") else v for key, v in chunk.items()}
    for key in ("pos", "sph_c", "cap_a", "cap_b", "wind"):
        v = out[key]
        shp = (k,) + (1,) * (v.ndim - 2)
        x, z = v[..., 0].copy(), v[..., 2].copy()
        v[..., 0] = cs.reshape(shp) * x + sn.reshape(shp) * z
        v[..., 2] = -sn.reshape(shp) * x + cs.reshape(shp) * z
        if key != "wind":
            v[..., 0] += shift[:, 0].reshape(shp)
            v[..., 2] += shift[:, 1].reshape(shp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--pool", type=int, default=60)
    ap.add_argument("--swap-every", type=int, default=250)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--noise", type=float, default=3e-4)
    ap.add_argument("--noise-gamma", type=float, default=0.1)
    ap.add_argument("--bptt", type=int, default=1)
    ap.add_argument("--push-max", type=int, default=0)
    ap.add_argument("--strain-weight", type=float, default=0.05)
    ap.add_argument("--self-weight", type=float, default=0.5)
    ap.add_argument("--com-weight", type=float, default=0.25)
    ap.add_argument("--vel-weight", type=float, default=0.3)
    ap.add_argument("--release-focus", type=float, default=0.15)
    ap.add_argument("--release-weight", type=float, default=2.0)
    ap.add_argument("--still-prob", type=float, default=0.06, help="prob per batch row to substitute a flat still-on-table window")
    ap.add_argument("--freefall-prob", type=float, default=0.05, help="prob per batch row to substitute an exact mid-air free-fall/wind window")
    ap.add_argument("--wind-focus", type=float, default=0.0, help="prob per batch row to pick a windy trajectory from the pool")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--save-every", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-inline-eval", action="store_true", help="save checkpoints at eval_every without compiling eval in-process")
    ap.add_argument("--ckpt", default=None, help="specific checkpoint pickle to evaluate with --eval-only")
    ap.add_argument("--max-run-steps", type=int, default=0, help="exit cleanly after this many steps in this process (0 = run to --steps)")
    ap.add_argument("--duty-sleep", type=float, default=0.0, help="sleep seconds after each step to keep laptop GPU cool")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    os.makedirs(args.run, exist_ok=True)

    data_files = sorted(glob.glob(os.path.join(args.data, "chunk_*.npz")))
    assert data_files, f"No chunk_*.npz in {args.data}"
    first = load_chunk(data_files[0])
    T = first["pos"].shape[1] - 1
    H = first["h_vid"].shape[1]

    resume_path = os.path.join(args.run, "latest.pkl")
    start_step = 0
    opt_state = None

    if args.eval_only and args.ckpt is not None:
        with open(args.ckpt, "rb") as f:
            ck = pickle.load(f)
        cfg, stats_np = ck["cfg"], ck["stats"]
        src = ck.get("ema") or ck["params"]
        params = jax.tree.map(jnp.asarray, src)
        ema_params = params
        start_step = int(ck.get("step", 0))
        print(f"Loaded {args.ckpt} (step {start_step})", flush=True)
    elif os.path.exists(resume_path):
        with open(resume_path, "rb") as f:
            ck = pickle.load(f)
        cfg, stats_np = ck["cfg"], ck["stats"]
        params = jax.tree.map(jnp.asarray, ck["params"])
        ema_params = jax.tree.map(jnp.asarray, ck.get("ema", ck["params"]))
        opt_state = ck["opt_state"]
        start_step = int(ck["step"])
        print(f"Resumed {resume_path} at step {start_step}", flush=True)
    elif args.init is not None:
        with open(args.init, "rb") as f:
            ck = pickle.load(f)
        cfg, stats_np = ck["cfg"], ck["stats"]
        src = ck.get("ema") or ck["params"]
        params = jax.tree.map(jnp.asarray, src)
        ema_params = jax.tree.map(jnp.asarray, src)
        print(f"Warm-started from {args.init}", flush=True)
    else:
        cfg = dict(M.DEFAULT_V_CFG)
        stats_np = compute_symmetric_stats(data_files, args.noise, args.noise_gamma)
        params = M.init_params(jax.random.PRNGKey(args.seed), cfg)
        ema_params = jax.tree.map(jnp.array, params)
        n_p = sum(x.size for x in jax.tree.leaves(params))
        print(f"Initialized ClothNetV2 (JAX): {n_p:,} params", flush=True)
        print("Symmetric stats:", {k: np.round(v, 6).tolist() for k, v in stats_np.items()}, flush=True)

    # Re-seed RNG using start_step so resumed slices always sample fresh chunks and frames!
    rng = np.random.default_rng([args.seed, start_step])
    random.seed(args.seed + start_step * 9973)

    stats = {k: jnp.asarray(v, jnp.float32) for k, v in stats_np.items()}
    g_dt2 = jnp.array([0.0, M.G_DT2_Y, 0.0], jnp.float32)
    h2g = 9.81 * M.FRAME_DT ** 2
    inv_pos_std = 1.0 / jnp.maximum(stats["acc_std"], 1e-6)

    sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr / max(args.warmup, 1),
        peak_value=args.lr,
        warmup_steps=max(args.warmup, 1),
        decay_steps=max(args.steps, args.warmup + 1),
        end_value=args.lr_min,
    )
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=sched, weight_decay=args.weight_decay),
    )
    if opt_state is None:
        opt_state = opt.init(params)
    else:
        opt_state = jax.tree.map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, opt_state)

    # ---- CPU NumPy trajectory pool (skipped in --eval-only)
    Pn = args.pool
    pool_keys = [k for k in first.keys() if k not in ("size", "kinds")]
    pool = None
    filled = 0

    def add_chunk(ch):
        nonlocal pool, filled
        if len(ch["pos"]) == 0:
            return
        ch = rotate_chunk_np(ch, rng)
        if pool is None:
            pool = {k: np.zeros((Pn,) + ch[k].shape[1:], ch[k].dtype) for k in pool_keys}
        k = ch["pos"].shape[0]
        if filled < Pn:
            idx = np.arange(filled, min(Pn, filled + k))
            filled = min(Pn, filled + len(idx))
        else:
            idx = rng.choice(Pn, min(k, Pn), replace=False)
        for key in pool_keys:
            pool[key][idx] = ch[key][:len(idx)]

    if not args.eval_only:
        add_chunk(first)
        while filled < Pn:
            add_chunk(load_chunk(random.choice(data_files)))
        print(f"CPU pool filled: {filled} trajectories from {len(data_files)} chunks (T={T})", flush=True)

    # ---- Validation chunks (loaded on CPU)
    vfiles = sorted(glob.glob(os.path.join(args.valid, "chunk_*.npz")))
    vchunks = [load_chunk(f) for f in vfiles]
    print(f"Validation: {sum(len(c['pos']) for c in vchunks)} clips across {len(vchunks)} chunks", flush=True)

    K = args.bptt
    P_MAX = args.push_max
    WIN = P_MAX + K + 3  # frames [t0-2 .. t0+P_MAX+K]
    use_bf16 = args.bf16
    B = args.batch

    def sample_window_np(push):
        """Sample a compact [B, WIN, ...] window on CPU so GPU transfers stay tiny (~2 MB)."""
        max_t = T - P_MAX - K - 1
        p = rng.integers(0, filled, size=B)
        if args.wind_focus > 0:
            w_mags = np.linalg.norm(pool["wind"][:filled, 0], axis=-1)
            windy = np.flatnonzero(w_mags > 1.0)
            if len(windy) > 0:
                pick_w = rng.random(B) < args.wind_focus
                p = np.where(pick_w, rng.choice(windy, size=B), p)
        ts = rng.integers(2, max_t, size=B)
        row_w = np.ones((B,), np.float32)

        if args.release_focus > 0:
            on = pool["h_vid"][p] >= 0
            rel = np.max(np.where(on & (pool["h_t1"][p] < T - P_MAX - K - 2), pool["h_t1"][p], 0), axis=1)
            near = (rel > 2) & (rng.random(B) < args.release_focus)
            t_rel = np.clip(rel + rng.integers(-4, 24, size=B), 2, max_t - 1)
            ts = np.where(near, t_rel, ts)
            row_w = np.where(near, args.release_weight, 1.0).astype(np.float32)

        # Build compact time-windowed batch with local frame indices 0..WIN-1 (start t_local = 2)
        t_start = ts - 2  # [B]
        win = {}
        for k in GRAPH_KEYS + ["sph_r", "sph_on", "cap_r", "cap_on", "kb", "mu", "h_vid"]:
            win[k] = pool[k][p].copy()
        win["h_t0"] = (pool["h_t0"][p] - t_start[:, None]).astype(np.int32)
        win["h_t1"] = (pool["h_t1"][p] - t_start[:, None]).astype(np.int32)

        win_pos = np.empty((B, WIN, M.N_MAX, 3), np.float32)
        win_sph = np.empty((B, WIN, 2, 3), np.float32)
        win_ca = np.empty((B, WIN, 2, 3), np.float32)
        win_cb = np.empty((B, WIN, 2, 3), np.float32)
        win_w = np.empty((B, WIN, 3), np.float32)
        for bi in range(B):
            s = int(t_start[bi])
            e = s + WIN
            win_pos[bi] = pool["pos"][p[bi], s:e]
            win_sph[bi] = pool["sph_c"][p[bi], s:e]
            win_ca[bi] = pool["cap_a"][p[bi], s:e]
            win_cb[bi] = pool["cap_b"][p[bi], s:e]
            # wind has length T (0..T-1); clamp last index safely
            w_idx = np.clip(np.arange(s, e), 0, T - 1)
            win_w[bi] = pool["wind"][p[bi], w_idx]

        # Inject synthetic still-on-table (zero creep) and mid-air free-fall (exact 1.00g) windows!
        if args.still_prob > 0 or args.freefall_prob > 0:
            for bi in range(B):
                u = rng.random()
                if u < args.still_prob:
                    m = win["valid"][bi]
                    rest = win["rest"][bi]
                    cx, cz = rest[m, 0].mean(), rest[m, 1].mean()
                    th = rng.uniform(0.0, 2.0 * np.pi)
                    cs, sn = np.cos(th), np.sin(th)
                    rx, rz = rest[:, 0] - cx, rest[:, 1] - cz
                    x0 = np.zeros((M.N_MAX, 3), np.float32)
                    x0[:, 0] = cs * rx + sn * rz
                    x0[:, 1] = M.OBS_OFFSET + 0.0015
                    x0[:, 2] = -sn * rx + cs * rz
                    x0[~m] = 0.0
                    win_pos[bi] = x0[None]
                    win["h_vid"][bi] = -1
                    win["h_t0"][bi] = WIN + 5
                    win["h_t1"][bi] = WIN + 5
                    win["sph_on"][bi] = 0.0
                    win["cap_on"][bi] = 0.0
                    win_w[bi] = 0.0
                    row_w[bi] = 1.5
                elif u < args.still_prob + args.freefall_prob:
                    m = win["valid"][bi]
                    rest = win["rest"][bi]
                    cx, cz = rest[m, 0].mean(), rest[m, 1].mean()
                    rx, rz = rest[:, 0] - cx, rest[:, 1] - cz
                    th = rng.uniform(0.0, 2.0 * np.pi)
                    cs, sn = np.cos(th), np.sin(th)
                    # Half vertical hanging (zero normal drag), half horizontal/tilted with exact cloth.py air drag!
                    if rng.random() < 0.6:
                        x0 = np.stack([cs * rx, 0.9 - rz, -sn * rx], -1).astype(np.float32)
                        n_vec = np.array([sn, 0.0, cs], np.float32)
                    else:
                        tilt = rng.uniform(0.0, 1.2)
                        ct, st = np.cos(tilt), np.sin(tilt)
                        x0 = np.stack([cs * rx + sn * (ct * rz), 0.9 + st * rz, -sn * rx + cs * (ct * rz)], -1).astype(np.float32)
                        n_vec = np.array([-sn * st, ct, -cs * st], np.float32)
                    y_min = x0[m, 1].min()
                    x0[:, 1] += max(0.0, 1.50 - y_min) + rng.uniform(0.0, 0.3)
                    # Exact 10-substep implicit-Euler rigid free-fall with cloth.py normal + tangential air drag & wind!
                    if rng.random() < 0.55:
                        w_mag = rng.uniform(0.5, 4.0)
                        w_ang = rng.uniform(0.0, 2.0 * np.pi)
                        w_vec = np.array([w_mag * np.cos(w_ang), 0.0, w_mag * np.sin(w_ang)], np.float32)
                    else:
                        w_vec = np.zeros(3, np.float32)
                    drag_k = 0.5 * 1.2 / 0.25  # 0.5 * AIR_DENSITY / DENSITY = 2.4
                    h_sub = M.FRAME_DT / 10.0
                    g_vec = np.array([0.0, M.GRAVITY_Y, 0.0], np.float32)
                    disp = np.zeros((WIN, 3), np.float32)
                    if rng.random() < 0.65:
                        # Released from exact rest at t_local = 2
                        p_c, v_c = np.zeros(3, np.float32), np.zeros(3, np.float32)
                        for fi in range(3, WIN):
                            for _ in range(10):
                                vrel = v_c - w_vec
                                vn = float(np.dot(vrel, n_vec))
                                vt = vrel - vn * n_vec
                                vmag = float(np.linalg.norm(vrel))
                                a_air = -drag_k * (1.2 * vn * abs(vn) * n_vec + 0.15 * vmag * vt)
                                v_c = v_c + h_sub * (g_vec + a_air)
                                p_c = p_c + h_sub * v_c
                            disp[fi] = p_c
                    else:
                        # Already moving from frame 0 with random initial velocity
                        p_c = np.zeros(3, np.float32)
                        v_c = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-1.0, 0.3), rng.uniform(-0.8, 0.8)], np.float32)
                        for fi in range(1, WIN):
                            for _ in range(10):
                                vrel = v_c - w_vec
                                vn = float(np.dot(vrel, n_vec))
                                vt = vrel - vn * n_vec
                                vmag = float(np.linalg.norm(vrel))
                                a_air = -drag_k * (1.2 * vn * abs(vn) * n_vec + 0.15 * vmag * vt)
                                v_c = v_c + h_sub * (g_vec + a_air)
                                p_c = p_c + h_sub * v_c
                            disp[fi] = p_c
                    traj = x0[None] + disp[:, None, :]
                    traj[:, ~m] = 0.0
                    win_pos[bi] = traj
                    win["h_vid"][bi] = -1
                    win["h_t0"][bi] = WIN + 5
                    win["h_t1"][bi] = WIN + 5
                    win["sph_on"][bi] = 0.0
                    win["cap_on"][bi] = 0.0
                    win_w[bi] = w_vec[None]
                    row_w[bi] = 1.5

        win["pos"] = win_pos
        win["sph_c"] = win_sph
        win["cap_a"] = win_ca
        win["cap_b"] = win_cb
        win["wind"] = win_w
        return win, row_w

    @jax.checkpoint
    def ckpt_step(params, x2, x1, x0, kin, held, o0, o1, kb, mu, wind, g):
        a = M.predict(params, stats, x2, x1, x0, kin, held, o0, kb, mu, wind, g, use_bf16=use_bf16)
        a_c = jnp.clip(a, -ACC_CLIP, ACC_CLIP)
        xn = M.integrate(stats, a_c, x1, x0, kin, held, o1)
        xn = jnp.where(g["valid"][:, None], xn, 0.0)
        return xn, a

    def single_loss_1step(params, sc, t, x2, x1, x0, grip_off, grip_on, use_grip, row_w, key):
        g = graph_of(sc)
        held = held_at(sc, t)
        free = g["valid"] & ~held
        noise = jax.random.normal(key, x0.shape) * args.noise * free[:, None]
        x0n = x0 + noise
        kin_g, _, _ = grip_kin(sc, t, x0n, grip_off, grip_on)
        kin = jnp.where(use_grip, kin_g, sc["pos"][t + 1])
        w = sc["wind"][t]
        a = M.predict(params, stats, x2, x1, x0n, kin, held, obs_at(sc, t), sc["kb"], sc["mu"], w, g, use_bf16=use_bf16)
        target_next = sc["pos"][t + 1] + (1.0 - args.noise_gamma) * noise
        a_t = (target_next - 2.0 * x0n + x1 - g_dt2 - stats["acc_mean"]) / stats["acc_std"]
        err = a - a_t
        acc_l = jnp.sum(jnp.sum(huber(err), -1) * free) / jnp.maximum(jnp.sum(free), 1.0)
        com_l = jnp.sum((jnp.sum(err * free[:, None], 0) / jnp.maximum(jnp.sum(free), 1.0)) ** 2)
        xn = M.integrate(stats, jnp.clip(a, -ACC_CLIP, ACC_CLIP), x1, x0n, kin, held, obs_at(sc, t + 1))
        xn = jnp.where(g["valid"][:, None], xn, 0.0)
        st_l = strain_penalty(xn, g)
        sp_l = self_pen_penalty(xn, g)
        tot = (acc_l + args.com_weight * com_l + args.strain_weight * st_l + args.self_weight * sp_l) * row_w
        return tot, (acc_l, st_l)

    def single_loss_bptt(params, sc, t0, x2, x1, x0, grip_off, grip_on, use_grip, row_w, key):
        g = graph_of(sc)
        held0 = held_at(sc, t0)
        free0 = g["valid"] & ~held0
        n_scale = jnp.where(use_grip, 0.0, 0.5 * args.noise)
        x0 = x0 + jax.random.normal(key, x0.shape) * n_scale * free0[:, None]

        def step_fn(carry, k_idx):
            cx2, cx1, cx0, goff, gon, ct = carry
            hk = held_at(sc, ct)
            fk = g["valid"] & ~hk
            kin_g, goff, gon = grip_kin(sc, ct, cx0, goff, gon)
            kin = jnp.where(use_grip, kin_g, sc["pos"][ct + 1])
            wk = sc["wind"][ct]
            xn, _ = ckpt_step(params, cx2, cx1, cx0, kin, hk, obs_at(sc, ct), obs_at(sc, ct + 1), sc["kb"], sc["mu"], wk, g)
            gt_next = sc["pos"][ct + 1]
            gt_cur = sc["pos"][ct]
            pos_scale = inv_pos_std / jnp.sqrt(k_idx.astype(jnp.float32) + 1.0)
            p_l = jnp.sum(jnp.sum(huber((xn - gt_next) * pos_scale), -1) * fk) / jnp.maximum(jnp.sum(fk), 1.0)
            v_l = jnp.sum(jnp.sum(huber(((xn - cx0) - (gt_next - gt_cur)) / stats["vel_std"]), -1) * fk) / jnp.maximum(jnp.sum(fk), 1.0)
            com_err = jnp.sum((xn - gt_next) * fk[:, None], 0) / jnp.maximum(jnp.sum(fk), 1.0)
            com_l = jnp.sum((com_err * pos_scale) ** 2)
            st_l = strain_penalty(xn, g)
            sp_l = self_pen_penalty(xn, g)
            step_l = p_l + args.vel_weight * v_l + args.com_weight * com_l + args.strain_weight * st_l + args.self_weight * sp_l
            pos_cm = jnp.sum(jnp.sqrt(jnp.sum((xn - gt_next) ** 2, -1) + 1e-12) * fk) / jnp.maximum(jnp.sum(fk), 1.0) * 100.0
            return (cx1, cx0, xn, goff, gon, ct + 1), (step_l, pos_cm, st_l)

        _, (step_ls, pos_cms, st_ls) = jax.lax.scan(step_fn, (x2, x1, x0, grip_off, grip_on, t0), jnp.arange(K))
        return jnp.mean(step_ls) * row_w, (jnp.mean(pos_cms), jnp.mean(st_ls))

    @jax.jit
    def push_and_train(params, ema_params, opt_state, batch, row_w, n_push, key):
        # 1. Optional no-grad pushforward from local t=2
        t_init = jnp.full((B,), 2, jnp.int32)
        x2_0, x1_0, x0_0 = batch["pos"][:, 0], batch["pos"][:, 1], batch["pos"][:, 2]
        goff_0 = jnp.zeros((B, H, 3), jnp.float32)
        gon_0 = jnp.zeros((B, H), bool)

        def push_body(_, carry):
            t, cx2, cx1, cx0, off, on = carry
            def one(sc, ti, x2i, x1i, x0i, offi, oni):
                g = graph_of(sc)
                h = held_at(sc, ti)
                kin, offi, oni = grip_kin(sc, ti, x0i, offi, oni)
                a = M.predict(params, stats, x2i, x1i, x0i, kin, h, obs_at(sc, ti), sc["kb"], sc["mu"], sc["wind"][ti], g, use_bf16=use_bf16)
                xn = M.integrate(stats, jnp.clip(a, -ACC_CLIP, ACC_CLIP), x1i, x0i, kin, h, obs_at(sc, ti + 1))
                xn = jnp.clip(jnp.nan_to_num(jnp.where(g["valid"][:, None], xn, 0.0)), -3.0, 3.0)
                return x1i, x0i, xn, offi, oni
            nx2, nx1, nx0, noff, non = jax.vmap(one)(batch, t, cx2, cx1, cx0, off, on)
            return t + 1, nx2, nx1, nx0, noff, non

        ts, x2, x1, x0, goff, gon = jax.lax.fori_loop(0, n_push, push_body, (t_init, x2_0, x1_0, x0_0, goff_0, gon_0))
        x2, x1, x0, goff, gon = jax.lax.stop_gradient((x2, x1, x0, goff, gon))
        use_grip = n_push > 0

        def loss_fn(p):
            fn = single_loss_1step if K == 1 else single_loss_bptt
            keys = jax.random.split(key, B)
            ls, (m1, m2) = jax.vmap(fn, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, None, 0, 0))(
                p, batch, ts, x2, x1, x0, goff, gon, use_grip, row_w, keys
            )
            return jnp.mean(ls), (jnp.mean(m1), jnp.mean(m2))

        (loss, (m1, m2)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        ema_params = jax.tree.map(lambda e, p: args.ema * e + (1.0 - args.ema) * p, ema_params, params)
        return params, ema_params, opt_state, loss, m1, m2

    # ---- Sub-batched validation rollout (B=4 max -> super low VRAM!)
    @jax.jit
    def rollout_subbatch(params, sc_batch):
        Tv = sc_batch["pos"].shape[1] - 1

        def rollout_one(sc):
            g = graph_of(sc)
            pos = sc["pos"]
            init = (pos[0], pos[0], pos[1], jnp.zeros((H, 3), jnp.float32), jnp.zeros((H,), bool))

            def body(carry, t):
                x2, x1, x0, goff, gon = carry
                h = held_at(sc, t)
                kin, goff, gon = grip_kin(sc, t, x0, goff, gon)
                w = sc["wind"][jnp.minimum(t, Tv - 1)]
                a = M.predict(params, stats, x2, x1, x0, kin, h, obs_at(sc, t), sc["kb"], sc["mu"], w, g, use_bf16=False)
                xn = M.integrate(stats, jnp.clip(a, -ACC_CLIP, ACC_CLIP), x1, x0, kin, h, obs_at(sc, t + 1))
                xn = jnp.where(g["valid"][:, None], xn, 0.0)
                return (x1, x0, xn, goff, gon), xn

            _, xs = jax.lax.scan(body, init, jnp.arange(1, Tv))
            return jnp.concatenate([pos[:2], xs], 0)

        return jax.vmap(rollout_one)(sc_batch)

    nx_p, ny_p = 26, 26
    n_p = nx_p * ny_p
    gt_p = {k: jnp.asarray(v) for k, v in M.graph_tables(nx_p, ny_p).items()}
    ii_p, jj_p = np.meshgrid(np.arange(nx_p), np.arange(ny_p), indexing="ij")
    none_p = jnp.zeros((M.N_MAX,), bool)
    empty_p = {
        "sph_c": jnp.zeros((2, 3), jnp.float32), "sph_v": jnp.zeros((2, 3), jnp.float32),
        "sph_r": jnp.zeros((2,), jnp.float32), "sph_on": jnp.zeros((2,), jnp.float32),
        "cap_a": jnp.zeros((2, 3), jnp.float32), "cap_b": jnp.zeros((2, 3), jnp.float32),
        "cap_va": jnp.zeros((2, 3), jnp.float32), "cap_vb": jnp.zeros((2, 3), jnp.float32),
        "cap_r": jnp.zeros((2,), jnp.float32), "cap_on": jnp.zeros((2,), jnp.float32),
    }

    @jax.jit
    def run_probes(params):
        kb, mu, w = jnp.float32(3e-6), jnp.float32(0.5), jnp.zeros((3,), jnp.float32)

        def one_acc(xyz):
            x = jnp.zeros((M.N_MAX, 3), jnp.float32).at[:n_p].set(xyz)
            a = M.predict(params, stats, x, x, x, x, none_p, empty_p, kb, mu, w, gt_p, use_bf16=False)
            return jnp.mean((g_dt2 + a * stats["acc_std"] + stats["acc_mean"])[:n_p], 0) / h2g

        xyz_hang = jnp.asarray(np.stack([np.ravel((jj_p - ny_p / 2) * M.SPACING), np.ravel(0.9 - ii_p * M.SPACING), np.ravel(0 * ii_p)], 1), jnp.float32)
        xyz_flat = jnp.asarray(np.stack([np.ravel((ii_p - nx_p / 2) * M.SPACING), np.ravel(0 * ii_p + 0.5), np.ravel((jj_p - ny_p / 2) * M.SPACING)], 1), jnp.float32)
        xyz_still = jnp.asarray(np.stack([np.ravel((ii_p - nx_p / 2) * M.SPACING), np.ravel(0 * ii_p + 0.0045), np.ravel((jj_p - ny_p / 2) * M.SPACING)], 1), jnp.float32)
        xyz_ff = jnp.asarray(np.stack([np.ravel((ii_p - nx_p / 2) * M.SPACING), np.ravel(0 * ii_p + 1.5), np.ravel((jj_p - ny_p / 2) * M.SPACING)], 1), jnp.float32)

        def step_p(carry, _):
            x2, x1, x0 = carry
            a = M.predict(params, stats, x2, x1, x0, x0, none_p, empty_p, kb, mu, w, gt_p, use_bf16=False)
            xn = M.integrate(stats, a, x1, x0, x0, none_p, empty_p)
            return (x1, x0, xn), None

        x_ff = jnp.zeros((M.N_MAX, 3), jnp.float32).at[:n_p].set(xyz_ff)
        (_, _, x_ff_end), _ = jax.lax.scan(step_p, (x_ff, x_ff, x_ff), None, length=20)
        drop_flat = (1.5 - jnp.mean(x_ff_end[:n_p, 1])) / (0.5 * 9.81 * (20 * M.FRAME_DT) ** 2)

        xyz_fv = jnp.asarray(np.stack([np.ravel((jj_p - ny_p / 2) * M.SPACING), np.ravel(1.8 - ii_p * M.SPACING), np.ravel(0 * ii_p)], 1), jnp.float32)
        x_fv = jnp.zeros((M.N_MAX, 3), jnp.float32).at[:n_p].set(xyz_fv)
        (_, _, x_fv_end), _ = jax.lax.scan(step_p, (x_fv, x_fv, x_fv), None, length=20)
        drop_vert = (jnp.mean(x_fv[:n_p, 1]) - jnp.mean(x_fv_end[:n_p, 1])) / (0.5 * 9.81 * (20 * M.FRAME_DT) ** 2)

        x_st = jnp.zeros((M.N_MAX, 3), jnp.float32).at[:n_p].set(xyz_still)
        (_, _, x_st_end), _ = jax.lax.scan(step_p, (x_st, x_st, x_st), None, length=120)
        creep_cm = jnp.mean(jnp.sqrt(jnp.sum((x_st_end[:n_p] - x_st[:n_p]) ** 2, -1) + 1e-12)) * 100.0
        return one_acc(xyz_hang), one_acc(xyz_flat), one_acc(xyz_still), drop_vert, drop_flat, creep_cm

    def evaluate(step_i, p_eval=None):
        p_eval = ema_params if p_eval is None else p_eval
        errs, strains, kinds_all = [], [], []
        for c_np in vchunks:
            Bv = len(c_np["pos"])
            if Bv == 0:
                continue
            size = tuple(int(v) for v in c_np["size"][0])
            n = size[0] * size[1]
            preds = []
            for s0 in range(0, Bv, 4):
                s1 = min(Bv, s0 + 4)
                sub = {k: jnp.asarray(v[s0:s1]) for k, v in c_np.items() if k not in ("size", "kinds")}
                preds.append(np.asarray(rollout_subbatch(p_eval, sub))[:, :, :n])
            pred = np.concatenate(preds, 0)
            gt_pos = c_np["pos"][:, :, :n]
            errs.append(np.sqrt(np.mean(np.sum((pred - gt_pos) ** 2, -1), 2)))
            ed = np.array(M.grid_edges(*size))
            rl = M.SPACING * np.linalg.norm(
                np.array(np.unravel_index(ed[:, 0], size)) - np.array(np.unravel_index(ed[:, 1], size)), axis=0
            )
            ln = np.linalg.norm(pred[:, :, ed[:, 0]] - pred[:, :, ed[:, 1]], axis=-1)
            strains.append(np.abs(ln / rl - 1).mean(-1))
            kinds_all.extend(list(c_np["kinds"]))
        errs = np.concatenate(errs)
        strains = np.concatenate(strains)
        ah, af, ast, drop_v, drop_f, creep = [np.asarray(v) for v in run_probes(p_eval)]
        print(
            f"probes step {step_i}: hang=({ah[0]:+.2f},{ah[1]:+.2f},{ah[2]:+.2f})g | "
            f"flat=({af[0]:+.2f},{af[1]:+.2f},{af[2]:+.2f})g | "
            f"still=({ast[0]:+.2f},{ast[1]:+.2f},{ast[2]:+.2f})g | "
            f"ff20_vert={float(drop_v):.3f}x ff20_flat={float(drop_f):.3f}x | creep2s={float(creep):.3f}cm",
            flush=True,
        )
        print(
            f"eval step {step_i} ({len(errs)} clips): rmse@30={errs[:, 30].mean()*100:.2f}cm "
            f"@100={errs[:, 100].mean()*100:.2f}cm @end={errs[:, -1].mean()*100:.2f}cm "
            f"worst@end={errs[:, -1].max()*100:.2f}cm |strain|@end={strains[:, -1].mean()*100:.2f}%",
            flush=True,
        )
        by_k = {}
        for k, e in zip(kinds_all, errs[:, -1]):
            by_k.setdefault(str(k), []).append(float(e) * 100.0)
        print("  by kind @end: " + "  ".join(f"{k}:{np.mean(v):.1f}cm" for k, v in sorted(by_k.items())), flush=True)
        return float(errs[:, -1].mean())

    def save_ckpt(step_i, tag=None):
        ck = {
            "cfg": cfg, "stats": stats_np,
            "params": jax.device_get(params),
            "ema": jax.device_get(ema_params),
            "opt_state": jax.device_get(opt_state),
            "step": step_i,
        }
        tmp = resume_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(ck, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, resume_path)
        if tag is not None:
            p = os.path.join(args.run, f"params_{tag}.pkl")
            ptmp = p + ".tmp"
            with open(ptmp, "wb") as f:
                pickle.dump({"cfg": cfg, "stats": stats_np, "params": ck["ema"], "step": step_i}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(ptmp, p)

    if args.eval_only:
        evaluate(start_step)
        return

    import resource
    end_step = min(args.steps, start_step + args.max_run_steps) if args.max_run_steps > 0 else args.steps
    best_rmse = evaluate(start_step) if (not args.no_inline_eval and (args.init is not None or start_step > 0)) else 1e9
    key = jax.random.PRNGKey(args.seed + start_step)
    t_log = time.time()
    loss_buf, m1_buf, m2_buf = [], [], []

    for step_i in range(start_step, end_step):
        if step_i % args.swap_every == 0 and step_i > start_step:
            add_chunk(load_chunk(random.choice(data_files)))

        key, tk = jax.random.split(key)
        push = random.randint(0, P_MAX) if P_MAX > 0 else 0
        win_np, row_w_np = sample_window_np(push)
        win_j = {k: jnp.asarray(v) for k, v in win_np.items()}
        params, ema_params, opt_state, loss, m1, m2 = push_and_train(
            params, ema_params, opt_state, win_j, jnp.asarray(row_w_np), jnp.int32(push), tk
        )
        loss_buf.append(float(loss))
        m1_buf.append(float(m1))
        m2_buf.append(float(m2))
        if args.duty_sleep > 0:
            time.sleep(args.duty_sleep)

        if (step_i + 1) % args.log_every == 0:
            dt = time.time() - t_log
            t_log = time.time()
            unit = "cm" if K > 1 else "acc"
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            print(
                f"step {step_i + 1:6d} loss {np.mean(loss_buf):.4f} {unit} {np.mean(m1_buf):.3f} "
                f"strain {np.mean(m2_buf):.3f} lr {float(sched(step_i)):.2e} {args.log_every / dt:.1f} it/s rss={rss_mb:.0f}MB",
                flush=True,
            )
            loss_buf, m1_buf, m2_buf = [], [], []

        do_eval = (step_i + 1) % args.eval_every == 0
        do_save = (step_i + 1) % args.save_every == 0
        if do_eval or do_save:
            save_ckpt(step_i + 1, tag=(f"{step_i + 1:07d}" if do_eval else None))
            if do_eval and not args.no_inline_eval:
                rmse_end = evaluate(step_i + 1)
                if rmse_end < best_rmse:
                    best_rmse = rmse_end
                    save_ckpt(step_i + 1, tag="best")
                    print(f"  -> new best rmse@end = {best_rmse*100:.2f}cm!", flush=True)

    save_ckpt(end_step, tag=("final" if end_step >= args.steps else None))
    if not args.no_inline_eval and end_step >= args.steps:
        rmse_end = evaluate(args.steps)
        if rmse_end < best_rmse:
            save_ckpt(args.steps, tag="best")


if __name__ == "__main__":
    main()
