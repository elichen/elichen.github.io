"""Physics-energy + long own-rollout fine-tuner for ClothNetV2 in JAX + Optax.

Combines v1's HOOD-style incremental-potential physics energy on long persistent own-rollouts
(20..260 frames) with v2's supervised teacher + still-table + free-fall anchors:
  * Half the batch (Bf) trains on teacher frames (+ exact still-table & free-fall anchors)
    with Huber acceleration loss + COM loss + frame physics energy.
  * Half the batch (Br) maintains persistent autoregressive rollouts (20..260 frames) across
    training clips (with extra fold/fling weight and virtual mid-hold releases) and trains on
    exact v2 frame energy (StVK membrane + Kelvin-Voigt damping + isometric bending + IPC
    obstacle & VV/VF self-contact barriers + obstacle & cloth-on-cloth friction) + free COM
    net-force residual.

Can initialize directly from exported WebGPU weights (cloth.json + cloth.bin) or a .pkl ckpt.
"""
import argparse
import glob
import json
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
import energy_v2_jax as E
import scenes as S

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
ALL_STATIC_KEYS = GRAPH_KEYS + E.ENERGY_KEYS
HUBER_DELTA = 3.0
ACC_CLIP = 50.0
_TABLES = {}


def tables(size):
    if size not in _TABLES:
        _TABLES[size] = {**M.graph_tables(*size), **E.energy_tables(*size)}
    return _TABLES[size]


def load_exported_v2_jax(model_dir):
    """Load ClothNetV2 JAX param tree, cfg, and stats directly from cloth.json + cloth.bin."""
    with open(os.path.join(model_dir, "cloth.json")) as f:
        meta = json.load(f)
    raw = np.fromfile(os.path.join(model_dir, "cloth.bin"), dtype="<f4")
    tmap = {}
    for t in meta["tensors"]:
        sz = int(np.prod(t["shape"]))
        tmap[t["name"]] = raw[t["offset"]:t["offset"] + sz].reshape(t["shape"]).copy()

    cfg = dict(meta["config"])
    nl = int(cfg["mlp_layers"])

    def load_mlp(prefix, has_ln=True):
        lyrs = [{"w": jnp.asarray(tmap[f"{prefix}.l{i}.w"]), "b": jnp.asarray(tmap[f"{prefix}.l{i}.b"])}
                for i in range(nl + 1)]
        p = {"layers": lyrs}
        if has_ln:
            p["ln"] = {"g": jnp.asarray(tmap[f"{prefix}.ln.g"]), "b": jnp.asarray(tmap[f"{prefix}.ln.b"])}
        return p

    def load_block(prefix, has_world):
        blk = {"edge": load_mlp(f"{prefix}.edge"), "node": load_mlp(f"{prefix}.node")}
        if has_world:
            blk["world"] = load_mlp(f"{prefix}.world")
        return blk

    params = {
        "enc_node": load_mlp("enc_node"),
        "enc_edge": [load_mlp(f"enc_edge{l}") for l in range(len(M.STRIDES))],
        "enc_world": load_mlp("enc_world"),
        "down": [
            [load_block(f"down{lvl}_{i}", has_world=(lvl == 0)) for i in range(cnt)]
            for lvl, cnt in enumerate(cfg["down_steps"])
        ],
        "bot": [load_block(f"bot3_{i}", has_world=False) for i in range(cfg["bot_steps"])],
        "up": [
            [load_block(f"up{lvl}_{i}", has_world=(lvl == 0)) for i in range(cnt)]
            for lvl, cnt in zip((2, 1, 0), cfg["up_steps"])
        ],
        "dec": load_mlp("dec", has_ln=False),
    }
    stats_np = {k: np.asarray(v, np.float32) for k, v in meta["stats"].items()}
    # Verify exact roundtrip
    flat = M.flatten_params(params)
    assert len(flat) == len(meta["tensors"]), (len(flat), len(meta["tensors"]))
    return cfg, stats_np, params


def export_webgpu(params, cfg, stats_np, out_dir, source="finetune_energy"):
    os.makedirs(out_dir, exist_ok=True)
    tensors, blobs, offset = [], [], 0
    for name, arr in M.flatten_params(params):
        arr = np.asarray(arr, np.float32)
        tensors.append({"name": name, "shape": list(arr.shape), "offset": offset})
        blobs.append(arr.ravel())
        offset += arr.size
    np.concatenate(blobs).astype("<f4").tofile(os.path.join(out_dir, "cloth.bin"))
    meta = {
        "version": 2,
        "config": cfg,
        "strides": list(M.STRIDES),
        "nbr_k": M.NBR_K,
        "world_k": M.WORLD_K,
        "world_r": M.WORLD_R,
        "up_k": M.UP_K,
        "down_k": M.DOWN_K,
        "d_clip": M.D_CLIP,
        "kb_log_mid": M.KB_LOG_MID,
        "kb_log_half": M.KB_LOG_HALF,
        "wind_scale": M.WIND_SCALE,
        "grip_k": M.GRIP_K,
        "grip_scale": M.GRIP_SCALE,
        "contact_d": M.CONTACT_D,
        "spacing": M.SPACING,
        "obs_offset": M.OBS_OFFSET,
        "self_thick": M.SELF_THICK,
        "self_exclude": M.SELF_EXCLUDE,
        "frame_dt": M.FRAME_DT,
        "gravity_y": M.GRAVITY_Y,
        "node_in": M.NODE_IN,
        "edge_in": M.EDGE_IN,
        "world_in": M.WORLD_IN,
        "stats": {k: [float(x) for x in np.asarray(v)] for k, v in stats_np.items()},
        "params": int(offset),
        "tensors": tensors,
        "source": source,
    }
    with open(os.path.join(out_dir, "cloth.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Exported WebGPU model: {offset:,} floats ({offset * 4 / 1e6:.2f} MB) -> {out_dir}", flush=True)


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


def graph_of(sc):
    return {k: sc[k] for k in GRAPH_KEYS}


def et_of(sc):
    return {k: sc[k] for k in E.ENERGY_KEYS}


def held_at(sc, t):
    active = (sc["h_vid"] >= 0) & (sc["h_t0"] <= t) & (t < sc["h_t1"])
    idx = jnp.where(active, sc["h_vid"], M.N_MAX)
    return jnp.zeros(M.N_MAX, bool).at[idx].set(True, mode="drop")


def obs_at_np(sc_pool, idx, t):
    tmax = sc_pool["sph_c"].shape[1] - 1
    tc = min(int(t), tmax)
    nxt = min(int(t) + 1, tmax)
    return {
        "sph_c": sc_pool["sph_c"][idx, tc],
        "sph_v": (sc_pool["sph_c"][idx, nxt] - sc_pool["sph_c"][idx, tc]) / M.FRAME_DT,
        "sph_r": sc_pool["sph_r"][idx], "sph_on": sc_pool["sph_on"][idx],
        "cap_a": sc_pool["cap_a"][idx, tc], "cap_b": sc_pool["cap_b"][idx, tc],
        "cap_va": (sc_pool["cap_a"][idx, nxt] - sc_pool["cap_a"][idx, tc]) / M.FRAME_DT,
        "cap_vb": (sc_pool["cap_b"][idx, nxt] - sc_pool["cap_b"][idx, tc]) / M.FRAME_DT,
        "cap_r": sc_pool["cap_r"][idx], "cap_on": sc_pool["cap_on"][idx],
    }


def obs_at_jnp(sc, t):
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


def grip_kin_jnp(sc, t, x0, grip_off, grip_on):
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


def huber(err, delta=HUBER_DELTA):
    a = jnp.abs(err)
    return jnp.where(a < delta, 0.5 * a * a, delta * (a - 0.5 * delta)) * 2.0


def min_jerk(t):
    t = min(1.0, max(0.0, float(t)))
    return 10.0 * t ** 3 - 15.0 * t ** 4 + 6.0 * t ** 5


def robot_fold_arc(t):
    u = min_jerk(t / 1.8)
    return np.array([0.575 * (1.0 - math.cos(math.pi * u)) * 0.5, 0.20 * math.sin(math.pi * u) + 0.02 * u, 0.0], np.float32)


def robot_fling_path(t):
    keys = [
        (1.1, np.array([0.05, 0.55, 0.0], np.float32)),
        (1.35, np.array([0.30, 0.60, 0.0], np.float32)),
        (1.9, np.array([-0.20, 0.04, 0.0], np.float32)),
        (2.1, np.array([-0.20, 0.04, 0.0], np.float32)),
    ]
    pt, pp = 0.0, np.zeros(3, np.float32)
    for kt, kp in keys:
        if t <= kt:
            s = min_jerk((t - pt) / (kt - pt))
            return pp + (kp - pp) * s
        pt, pp = kt, kp
    return pp


def make_synthetic_demo_traj(kind, T, rng, random_params=False):
    """Build a synthetic Robot fold / fling / ball / rack trajectory dict for self-supervised own-rollouts."""
    if kind == "rack":
        nx, ny = 31, 21
    elif kind == "fling":
        nx, ny = 31, 26
    else:
        nx, ny = 31, 31
    cx, cz = ((nx - 1) * M.SPACING) / 2.0, ((ny - 1) * M.SPACING) / 2.0
    height = 0.34 if kind == "ball" else (0.42 if kind == "rack" else 0.0)
    off_z = 0.06 if kind == "rack" else 0.0
    x_init = np.zeros((M.N_MAX, 3), np.float32)
    for i in range(nx):
        for j in range(ny):
            x_init[i * ny + j] = [i * M.SPACING - cx, 0.0045 + height, j * M.SPACING - cz + off_z]

    pos = np.zeros((T + 1, M.N_MAX, 3), np.float32)
    pos[:] = x_init[None]
    h_vid = np.array([[-1, -1]], np.int32)
    h_t0 = np.array([[T + 5, T + 5]], np.int32)
    h_t1 = np.array([[T + 5, T + 5]], np.int32)
    sph_c = np.zeros((1, T + 1, 2, 3), np.float32)
    sph_r = np.zeros((1, 2), np.float32)
    sph_on = np.zeros((1, 2), np.float32)
    cap_a = np.zeros((1, T + 1, 2, 3), np.float32)
    cap_b = np.zeros((1, T + 1, 2, 3), np.float32)
    cap_r = np.zeros((1, 2), np.float32)
    cap_on = np.zeros((1, 2), np.float32)

    if kind in ("fold", "fling"):
        corners = [0, ny - 1]
        rel = int(20 + round((2.2 if kind == "fold" else 2.1) * 60))
        path_fn = robot_fold_arc if kind == "fold" else robot_fling_path
        targets = [x_init[v].copy() for v in corners]
        for f in range(20, min(rel + 1, T + 1)):
            t = (f - 20) / 60.0
            d = path_fn(t)
            for k, v in enumerate(corners):
                goal = x_init[v] + d
                delta = goal - targets[k]
                l = float(np.linalg.norm(delta))
                if l > 1e-9:
                    targets[k] = targets[k] + delta * (min(l, 0.03) / l)
                targets[k][1] = max(targets[k][1], 0.0045)
                pos[f, v] = targets[k]
        if rel + 1 <= T:
            for v in corners:
                pos[rel + 1:, v] = pos[rel, v]
        h_vid = np.array([[corners[0], corners[1]]], np.int32)
        h_t0 = np.array([[20, 20]], np.int32)
        h_t1 = np.array([[rel, rel]], np.int32)
    elif kind == "ball":
        sph_c[0, :, 0] = np.array([0.0, 0.11, 0.0], np.float32)
        sph_r[0, 0], sph_on[0, 0] = 0.11, 1.0
    elif kind == "rack":
        cap_a[0, :, 0] = np.array([-0.42, 0.30, 0.0], np.float32)
        cap_b[0, :, 0] = np.array([0.42, 0.30, 0.0], np.float32)
        cap_r[0, 0], cap_on[0, 0] = 0.014, 1.0

    out = {
        "pos": pos[None],
        "h_vid": h_vid, "h_t0": h_t0, "h_t1": h_t1,
        "sph_c": sph_c, "sph_r": sph_r, "sph_on": sph_on,
        "cap_a": cap_a, "cap_b": cap_b, "cap_r": cap_r, "cap_on": cap_on,
        "wind": np.zeros((1, T, 3), np.float32),
        "kb": np.array([float(np.exp(rng.uniform(np.log(3e-7), np.log(3e-5)))) if random_params else 3e-6], np.float32),
        "mu": np.array([float(rng.uniform(0.2, 0.8)) if random_params else 0.5], np.float32),
    }
    for k, v in tables((nx, ny)).items():
        out[k] = v[None].copy()
    if random_params:
        out = rotate_chunk_np(out, rng)
    return {k: v[0] for k, v in out.items()}


def make_random_scene_traj(T, rng):
    """Build a fresh self-supervised own-rollout trajectory from scenes.random_scene (no solver needed)."""
    kind = str(rng.choice(
        ["fold", "fling", "lift_release", "place", "ball_drape", "rack_drape", "pin_wind", "drag_crumple"],
        p=[0.30, 0.16, 0.10, 0.10, 0.10, 0.10, 0.06, 0.08],
    ))
    size = S.pick_size(rng)
    nx, ny = size
    n = nx * ny
    _, sc, _ = S.random_scene(rng, T, size=size, kind=kind)
    x_init = np.zeros((M.N_MAX, 3), np.float32)
    x_init[:n] = sc["x0"]
    pos = np.broadcast_to(x_init[None], (T + 1, M.N_MAX, 3)).copy()
    for k in range(len(sc["h_vid"])):
        v = int(sc["h_vid"][k])
        if v >= 0:
            p_track = x_init[v][None] + sc["h_disp"][:, k]
            p_track[:, 1] = np.maximum(p_track[:, 1], M.OBS_OFFSET + 0.0015)
            pos[:, v] = p_track
    out = {
        **tables(size),
        "pos": pos,
        "h_vid": sc["h_vid"], "h_t0": sc["h_t0"], "h_t1": sc["h_t1"],
        "sph_c": sc["sph_c"], "sph_r": sc["sph_r"], "sph_on": sc["sph_on"],
        "cap_a": sc["cap_a"], "cap_b": sc["cap_b"], "cap_r": sc["cap_r"], "cap_on": sc["cap_on"],
        "wind": sc["wind"], "kb": sc["kb"], "mu": sc["mu"],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", default=None, help="dir with cloth.json + cloth.bin")
    ap.add_argument("--anchor-model", default=None, help="optional frozen anchor model dir for distillation (defaults to --init-model)")
    ap.add_argument("--init-ckpt", default=None, help="checkpoint .pkl")
    ap.add_argument("--data", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--replays", default=None, help="optional replays dir to monitor clip_0_1_fold")
    ap.add_argument("--run", required=True)
    ap.add_argument("--export-dir", default=None, help="auto-export best model to WebGPU dir")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=8, help="total batch size (half teacher, half own-rollout)")
    ap.add_argument("--rollout-frac", type=float, default=0.5)
    ap.add_argument("--rollout-len", type=int, nargs=2, default=(40, 260))
    ap.add_argument("--demo-rollout-frac", type=float, default=0.25, help="share of own-rollouts using synthetic Robot fold/fling")
    ap.add_argument("--rand-rollout-frac", type=float, default=0.55, help="share of own-rollouts using fresh scenes.random_scene")
    ap.add_argument("--release-frac", type=float, default=0.12)
    ap.add_argument("--rest-frac", type=float, default=0.08)
    ap.add_argument("--pool", type=int, default=96)
    ap.add_argument("--swap-every", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--noise", type=float, default=3e-4)
    ap.add_argument("--noise-gamma", type=float, default=0.1)
    ap.add_argument("--energy-weight", type=float, default=0.03)
    ap.add_argument("--rollout-energy-weight", type=float, default=0.12)
    ap.add_argument("--distill-weight", type=float, default=0.4)
    ap.add_argument("--energy-cap", type=float, default=100.0)
    ap.add_argument("--com-weight", type=float, default=1.0)
    ap.add_argument("--free-com-weight", type=float, default=0.0)
    ap.add_argument("--release-focus", type=float, default=0.15)
    ap.add_argument("--release-weight", type=float, default=2.0)
    ap.add_argument("--still-prob", type=float, default=0.12)
    ap.add_argument("--freefall-prob", type=float, default=0.10)
    ap.add_argument("--ema", type=float, default=0.9985)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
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
    if os.path.exists(resume_path):
        with open(resume_path, "rb") as f:
            ck = pickle.load(f)
        cfg, stats_np = ck["cfg"], ck["stats"]
        params = jax.tree.map(jnp.asarray, ck["params"])
        ema_params = jax.tree.map(jnp.asarray, ck.get("ema", ck["params"]))
        opt_state = ck["opt_state"]
        start_step = int(ck["step"])
        print(f"Resumed {resume_path} at step {start_step}", flush=True)
    elif args.init_ckpt:
        with open(args.init_ckpt, "rb") as f:
            ck = pickle.load(f)
        cfg, stats_np = ck["cfg"], ck["stats"]
        src = ck.get("ema") or ck["params"]
        params = jax.tree.map(jnp.asarray, src)
        ema_params = jax.tree.map(jnp.asarray, src)
        print(f"Loaded checkpoint {args.init_ckpt}", flush=True)
    elif args.init_model:
        cfg, stats_np, params = load_exported_v2_jax(args.init_model)
        ema_params = jax.tree.map(jnp.array, params)
        print(f"Loaded exported WebGPU model from {args.init_model}", flush=True)
    else:
        raise SystemExit("Must pass --init-model or --init-ckpt")

    # Frozen anchor weights for physics-constrained distillation (prevents forgetting 576-clip V2 dynamics!)
    if args.anchor_model:
        _, _, orig_params = load_exported_v2_jax(args.anchor_model)
        print(f"Loaded frozen distillation anchor from {args.anchor_model}", flush=True)
    else:
        orig_params = jax.tree.map(jnp.array, ema_params)
        if args.init_model and os.path.exists(resume_path):
            _, _, orig_params = load_exported_v2_jax(args.init_model)

    stats = {k: jnp.asarray(v, jnp.float32) for k, v in stats_np.items()}
    g_dt2 = jnp.array([0.0, M.G_DT2_Y, 0.0], jnp.float32)
    h2g = 9.81 * M.FRAME_DT ** 2
    acc_scale = float(np.mean(stats_np["acc_std"]))
    use_bf16 = args.bf16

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

    # ---- CPU trajectory pool
    Pn = args.pool
    pool_keys = [k for k in first.keys() if k not in ("size", "kinds")]
    pool = None
    pool_kinds = np.array(["unknown"] * Pn, dtype=object)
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
        pool_kinds[idx] = ch["kinds"][:len(idx)]

    add_chunk(first)
    while filled < Pn:
        add_chunk(load_chunk(random.choice(data_files)))
    print(f"CPU pool filled: {filled} trajectories from {len(data_files)} chunks (T={T})", flush=True)

    vfiles = sorted(glob.glob(os.path.join(args.valid, "chunk_*.npz")))
    vchunks = [load_chunk(f) for f in vfiles]
    print(f"Validation: {sum(len(c['pos']) for c in vchunks)} clips across {len(vchunks)} chunks", flush=True)

    # ---- Batch split: Bf teacher + Br persistent own-rollouts
    B = args.batch
    Br = int(round(B * args.rollout_frac))
    Bf = B - Br
    print(f"Batch B={B} ({Bf} teacher + {Br} persistent own-rollouts, len={args.rollout_len}, "
          f"ew={args.energy_weight}/{args.rollout_energy_weight}, cap={args.energy_cap})", flush=True)

    # Persistent rollout state on CPU (indexed 0..Br-1), each slot holds its own scene dict + (x2, x1, x0)
    ro_slots = [None] * Br

    def reset_rollout_slot(bi):
        u_ro = rng.random()
        if u_ro < args.demo_rollout_frac:
            dkind = str(rng.choice(["fold", "fling", "rack", "ball"], p=[0.45, 0.20, 0.20, 0.15]))
            sc = make_synthetic_demo_traj(dkind, T, rng, random_params=True)
            t0 = 20 if dkind in ("fold", "fling") else 2
            age_max = min(T - 2 - t0, int(rng.integers(140, 240)))
            drop = False
            x2 = sc["pos"][t0].copy()
            x1 = sc["pos"][t0].copy()
            x0 = sc["pos"][t0].copy()
        elif u_ro < args.demo_rollout_frac + args.rand_rollout_frac:
            sc = make_random_scene_traj(T, rng)
            t0 = 2
            age_max = min(T - 2 - t0, int(rng.integers(140, 260)))
            drop = False
            x2 = sc["pos"][0].copy()
            x1 = sc["pos"][0].copy()
            x0 = sc["pos"][0].copy()
        else:
            # Bias slightly toward fold/fling/drag_crumple so rich self-contact & tension get extra practice
            fold_idx = np.flatnonzero(np.isin(pool_kinds[:filled], ["fold", "fling", "drag_crumple", "place"]))
            if len(fold_idx) > 0 and rng.random() < 0.55:
                pi = int(rng.choice(fold_idx))
            else:
                pi = int(rng.integers(0, filled))
            sc = {k: pool[k][pi] for k in pool_keys}
            lo, hi = args.rollout_len
            age_max = int(rng.integers(lo, hi + 1))
            t0 = int(rng.integers(2, max(3, T - 2 - age_max)))
            # Virtual mid-hold release
            on = sc["h_vid"] >= 0
            h_lo = int(np.min(np.where(on, sc["h_t0"], T)))
            h_hi = int(np.max(np.where(on, sc["h_t1"], 0)))
            drop = bool((rng.random() < args.release_frac) and (h_lo < min(h_hi, T - 10)))
            if drop:
                t0 = int(rng.integers(max(2, h_lo), max(max(2, h_lo) + 1, min(h_hi, T - 10))))
                age_max = min(int(rng.integers(10, 45)), T - 2 - t0)
            x2 = sc["pos"][t0 - 2].copy()
            x1 = sc["pos"][t0 - 1].copy()
            x0 = sc["pos"][t0].copy()
            if rng.random() < args.rest_frac:
                x2 = x0.copy()
                x1 = x0.copy()
        ro_slots[bi] = {
            "sc": sc, "t": t0, "age": 0, "max_age": max(1, age_max),
            "drop": drop, "x2": x2, "x1": x1, "x0": x0,
            "grip_off": np.zeros((H, 3), np.float32),
            "grip_on": np.zeros((H,), bool),
        }

    for bi in range(Br):
        reset_rollout_slot(bi)

    def make_empty_obs_np():
        return {
            "sph_c": np.zeros((2, 3), np.float32), "sph_v": np.zeros((2, 3), np.float32),
            "sph_r": np.zeros((2,), np.float32), "sph_on": np.zeros((2,), np.float32),
            "cap_a": np.zeros((2, 3), np.float32), "cap_b": np.zeros((2, 3), np.float32),
            "cap_va": np.zeros((2, 3), np.float32), "cap_vb": np.zeros((2, 3), np.float32),
            "cap_r": np.zeros((2,), np.float32), "cap_on": np.zeros((2,), np.float32),
        }

    def sample_batch_np():
        """Build a compact single-step [B, ...] dict for Bf teacher rows + Br own-rollout rows."""
        rows = []
        # ---- Bf teacher rows
        for _ in range(Bf):
            u = rng.random()
            if u < args.still_prob:
                pi = int(rng.integers(0, filled))
                sc = {k: pool[k][pi] for k in ALL_STATIC_KEYS}
                m = sc["valid"]
                rest = sc["rest"]
                cx, cz = rest[m, 0].mean(), rest[m, 1].mean()
                th = rng.uniform(0.0, 2.0 * np.pi)
                cs, sn = math.cos(th), math.sin(th)
                rx, rz = rest[:, 0] - cx, rest[:, 1] - cz
                x0 = np.zeros((M.N_MAX, 3), np.float32)
                x0[:, 0] = cs * rx + sn * rz
                x0[:, 1] = M.OBS_OFFSET + float(rng.uniform(0.0, 0.0025))
                x0[:, 2] = -sn * rx + cs * rz
                x0[~m] = 0.0
                row = {
                    **sc,
                    "x2": x0, "x1": x0, "x0": x0, "gt_next": x0, "kin_next": x0,
                    "held": np.zeros(M.N_MAX, bool),
                    "obs0": make_empty_obs_np(), "obs1": make_empty_obs_np(),
                    "kb": np.float32(pool["kb"][pi]), "mu": np.float32(pool["mu"][pi]),
                    "wind": np.zeros(3, np.float32),
                    "sup": True, "row_w": np.float32(3.0), "e_w": np.float32(0.0),
                }
                rows.append(row)
                continue
            if u < args.still_prob + args.freefall_prob:
                pi = int(rng.integers(0, filled))
                sc = {k: pool[k][pi] for k in ALL_STATIC_KEYS}
                m = sc["valid"]
                rest = sc["rest"]
                cx, cz = rest[m, 0].mean(), rest[m, 1].mean()
                rx, rz = rest[:, 0] - cx, rest[:, 1] - cz
                th = rng.uniform(0.0, 2.0 * np.pi)
                cs, sn = math.cos(th), math.sin(th)
                if rng.random() < 0.6:
                    x_base = np.stack([cs * rx, 1.5 - rz, -sn * rx], -1).astype(np.float32)
                    n_vec = np.array([sn, 0.0, cs], np.float32)
                else:
                    tilt = rng.uniform(0.0, 1.2)
                    ct, st = math.cos(tilt), math.sin(tilt)
                    x_base = np.stack([cs * rx + sn * (ct * rz), 1.5 + st * rz, -sn * rx + cs * (ct * rz)], -1).astype(np.float32)
                    n_vec = np.array([-sn * st, ct, -cs * st], np.float32)
                x_base[:, 1] += max(0.0, 1.4 - x_base[m, 1].min())
                w_vec = np.zeros(3, np.float32)
                if rng.random() < 0.5:
                    wm = rng.uniform(0.5, 4.0)
                    wa = rng.uniform(0.0, 2.0 * np.pi)
                    w_vec = np.array([wm * math.cos(wa), 0.0, wm * math.sin(wa)], np.float32)
                drag_k = 0.5 * 1.2 / 0.25
                h_sub = M.FRAME_DT / 10.0
                g_vec = np.array([0.0, M.GRAVITY_Y, 0.0], np.float32)
                p_c = np.zeros(3, np.float32)
                v_c = np.zeros(3, np.float32) if rng.random() < 0.6 else np.array(
                    [rng.uniform(-0.8, 0.8), rng.uniform(-1.0, 0.3), rng.uniform(-0.8, 0.8)], np.float32
                )
                disps = [p_c.copy()]
                for _fi in range(3):
                    for _s in range(10):
                        vrel = v_c - w_vec
                        vn = float(np.dot(vrel, n_vec))
                        vt = vrel - vn * n_vec
                        vmag = float(np.linalg.norm(vrel))
                        a_air = -drag_k * (1.2 * vn * abs(vn) * n_vec + 0.15 * vmag * vt)
                        v_c = v_c + h_sub * (g_vec + a_air)
                        p_c = p_c + h_sub * v_c
                    disps.append(p_c.copy())
                xs = [np.where(m[:, None], x_base + d[None], 0.0).astype(np.float32) for d in disps]
                row = {
                    **sc,
                    "x2": xs[0], "x1": xs[1], "x0": xs[2], "gt_next": xs[3], "kin_next": xs[3],
                    "held": np.zeros(M.N_MAX, bool),
                    "obs0": make_empty_obs_np(), "obs1": make_empty_obs_np(),
                    "kb": np.float32(pool["kb"][pi]), "mu": np.float32(pool["mu"][pi]),
                    "wind": w_vec,
                    "sup": True, "row_w": np.float32(3.0), "e_w": np.float32(0.0),
                }
                rows.append(row)
                continue

            pi = int(rng.integers(0, filled))
            t = int(rng.integers(2, T - 1))
            rw = 1.0
            if args.release_focus > 0 and rng.random() < args.release_focus:
                on = pool["h_vid"][pi] >= 0
                rel = int(np.max(np.where(on & (pool["h_t1"][pi] < T - 2), pool["h_t1"][pi], 0)))
                if rel > 2:
                    t = int(np.clip(rel + rng.integers(-4, 24), 2, T - 2))
                    rw = args.release_weight
            held = np.zeros(M.N_MAX, bool)
            hv = pool["h_vid"][pi]
            for k in range(H):
                if hv[k] >= 0 and pool["h_t0"][pi, k] <= t < pool["h_t1"][pi, k]:
                    held[hv[k]] = True
            row = {
                **{k: pool[k][pi] for k in ALL_STATIC_KEYS},
                "x2": pool["pos"][pi, t - 2], "x1": pool["pos"][pi, t - 1], "x0": pool["pos"][pi, t],
                "gt_next": pool["pos"][pi, t + 1], "kin_next": pool["pos"][pi, t + 1],
                "held": held,
                "obs0": obs_at_np(pool, pi, t), "obs1": obs_at_np(pool, pi, t + 1),
                "kb": np.float32(pool["kb"][pi]), "mu": np.float32(pool["mu"][pi]),
                "wind": pool["wind"][pi, min(t, T - 1)],
                "sup": True, "row_w": np.float32(rw), "e_w": np.float32(args.energy_weight),
            }
            rows.append(row)

        # ---- Br persistent own-rollout rows
        for bi in range(Br):
            sl = ro_slots[bi]
            sc = sl["sc"]
            t = sl["t"]
            held = np.zeros(M.N_MAX, bool)
            kin = sl["x0"].copy()
            if not sl["drop"]:
                hv = sc["h_vid"]
                for k in range(H):
                    if hv[k] >= 0 and sc["h_t0"][k] <= t < sc["h_t1"][k]:
                        v = int(hv[k])
                        if not sl["grip_on"][k]:
                            sl["grip_off"][k] = sl["x0"][v] - sc["pos"][t, v]
                            sl["grip_on"][k] = True
                        held[v] = True
                        kin[v] = sc["pos"][t + 1, v] + sl["grip_off"][k]
            tmax = sc["sph_c"].shape[0] - 1
            tc0, tc1 = min(t, tmax), min(t + 1, tmax)
            tc2 = min(t + 2, tmax)
            obs0 = {
                "sph_c": sc["sph_c"][tc0], "sph_v": (sc["sph_c"][tc1] - sc["sph_c"][tc0]) / M.FRAME_DT,
                "sph_r": sc["sph_r"], "sph_on": sc["sph_on"],
                "cap_a": sc["cap_a"][tc0], "cap_b": sc["cap_b"][tc0],
                "cap_va": (sc["cap_a"][tc1] - sc["cap_a"][tc0]) / M.FRAME_DT,
                "cap_vb": (sc["cap_b"][tc1] - sc["cap_b"][tc0]) / M.FRAME_DT,
                "cap_r": sc["cap_r"], "cap_on": sc["cap_on"],
            }
            obs1 = {
                "sph_c": sc["sph_c"][tc1], "sph_v": (sc["sph_c"][tc2] - sc["sph_c"][tc1]) / M.FRAME_DT,
                "sph_r": sc["sph_r"], "sph_on": sc["sph_on"],
                "cap_a": sc["cap_a"][tc1], "cap_b": sc["cap_b"][tc1],
                "cap_va": (sc["cap_a"][tc2] - sc["cap_a"][tc1]) / M.FRAME_DT,
                "cap_vb": (sc["cap_b"][tc2] - sc["cap_b"][tc1]) / M.FRAME_DT,
                "cap_r": sc["cap_r"], "cap_on": sc["cap_on"],
            }
            row = {
                **{k: sc[k] for k in ALL_STATIC_KEYS},
                "x2": sl["x2"], "x1": sl["x1"], "x0": sl["x0"],
                "gt_next": kin, "kin_next": kin,
                "held": held, "obs0": obs0, "obs1": obs1,
                "kb": np.float32(sc["kb"]), "mu": np.float32(sc["mu"]),
                "wind": sc["wind"][min(t, T - 1)],
                "sup": False, "row_w": np.float32(1.0), "e_w": np.float32(args.rollout_energy_weight),
            }
            rows.append(row)

        def stack_tree(lst):
            if isinstance(lst[0], dict):
                return {k: stack_tree([d[k] for d in lst]) for k in lst[0]}
            return np.stack(lst, axis=0)

        return stack_tree(rows)

    def single_row_loss(params, row, key):
        g = graph_of(row)
        et = et_of(row)
        held = row["held"]
        free = g["valid"] & ~held
        sup = row["sup"]

        noise = jax.random.normal(key, row["x0"].shape) * args.noise * (free & sup)[:, None].astype(jnp.float32)
        x0 = row["x0"] + noise
        x1 = row["x1"]
        x2 = row["x2"]
        kin = row["kin_next"]

        a = M.predict(params, stats, x2, x1, x0, kin, held, row["obs0"], row["kb"], row["mu"], row["wind"], g, use_bf16=use_bf16)
        a_c = jnp.clip(a, -ACC_CLIP, ACC_CLIP)

        # Supervised loss (only active on sup=True rows)
        target_next = row["gt_next"] + (1.0 - args.noise_gamma) * noise
        a_t = (target_next - 2.0 * x0 + x1 - g_dt2 - stats["acc_mean"]) / stats["acc_std"]
        err = a - a_t
        sup_l = jnp.sum(jnp.sum(huber(err), -1) * free) / jnp.maximum(jnp.sum(free), 1.0)
        com_l = jnp.sum((jnp.sum(err * free[:, None], 0) / jnp.maximum(jnp.sum(free), 1.0)) ** 2)
        sup_tot = jnp.where(sup, (sup_l + args.com_weight * com_l) * row["row_w"], 0.0)

        # Physics-constrained distillation anchor on own-rollout rows:
        # Preserve original V2 dynamics on clean vertices, obstacle contacts (rack/ball), & cloth COM,
        # while letting internal energy override stretched/oscillating/penetrating vertices!
        a_orig = jax.lax.stop_gradient(
            M.predict(orig_params, stats, x2, x1, x0, kin, held, row["obs0"], row["kb"], row["mu"], row["wind"], g, use_bf16=use_bf16)
        )
        dx0 = x0[g["nbr0"]] - x0[:, None]
        du0 = g["rest"][g["nbr0"]] - g["rest"][:, None]
        est0 = jnp.abs(jnp.sqrt(jnp.sum(dx0 * dx0, -1) + 1e-12) / jnp.sqrt(jnp.sum(du0 * du0, -1) + 1e-12) - 1.0)
        st_v = jnp.max(jnp.where(g["mask0"], est0, 0.0), axis=-1)
        d_obs0, _, _ = M.obstacle_sdf(x0, row["obs0"])
        near_obs = jnp.min(d_obs0[:, 1:], axis=1) < 0.02
        v_w = jnp.where(free & near_obs, 2.5, jnp.where(free & (st_v < 0.025), 1.0, 0.0))
        d_err = a - a_orig
        distill_v = jnp.sum(jnp.sum(huber(d_err), -1) * v_w) / jnp.maximum(jnp.sum(free), 1.0)
        distill_com = jnp.sum((jnp.sum(d_err * free[:, None], 0) / jnp.maximum(jnp.sum(free), 1.0)) ** 2)
        distill_tot = jnp.where(~sup, args.distill_weight * (distill_v + 1.5 * distill_com), 0.0)

        # Internal + self-contact + tangential obstacle friction energy (ZERO vertical floating bias!)
        y = jnp.where(held[:, None], kin, 2.0 * x0 - x1 + g_dt2 + a_c * stats["acc_std"] + stats["acc_mean"])
        y = jnp.where(g["valid"][:, None], y, 0.0)
        terms = E.internal_energy(y, x0, free, row["obs0"], row["kb"], row["mu"], et, g)
        es = E.energy_scale(free, et, acc_scale)
        e_raw = sum(terms.values()) / es
        cap = args.energy_cap
        e_cap = jnp.where(e_raw < cap, e_raw, cap * (1.0 + jnp.log(jnp.maximum(e_raw, cap) / cap)))

        tot = sup_tot + distill_tot + row["e_w"] * e_cap

        # Next state for advancing persistent own-rollout rows
        x_next = M.integrate(stats, a_c, x1, x0, kin, held, row["obs1"])
        x_next = jnp.where(g["valid"][:, None], x_next, 0.0)
        aux = (
            jnp.where(sup, sup_l, distill_v),
            e_cap,
            terms["membrane"] / es,
            terms["self"] / es,
            terms["bending"] / es,
            x_next,
        )
        return tot, aux

    @jax.jit
    def train_step(params, ema_params, opt_state, batch, key):
        def loss_fn(p):
            keys = jax.random.split(key, B)
            ls, aux = jax.vmap(single_row_loss, in_axes=(None, 0, 0))(p, batch, keys)
            return jnp.mean(ls), aux

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        ema_params = jax.tree.map(lambda e, p: args.ema * e + (1.0 - args.ema) * p, ema_params, params)
        return params, ema_params, opt_state, loss, aux

    # ---- Validation & probes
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
                kin, goff, gon = grip_kin_jnp(sc, t, x0, goff, gon)
                w = sc["wind"][jnp.minimum(t, Tv - 1)]
                a = M.predict(params, stats, x2, x1, x0, kin, h, obs_at_jnp(sc, t), sc["kb"], sc["mu"], w, g, use_bf16=False)
                xn = M.integrate(stats, jnp.clip(a, -ACC_CLIP, ACC_CLIP), x1, x0, kin, h, obs_at_jnp(sc, t + 1))
                xn = jnp.where(g["valid"][:, None], xn, 0.0)
                return (x1, x0, xn, goff, gon), xn
            _, xs = jax.lax.scan(body, init, jnp.arange(1, Tv))
            return jnp.concatenate([pos[:2], xs], 0)
        return jax.vmap(rollout_one)(sc_batch)

    # Fixed Robot fold & Robot fling evaluation trajectories
    demo_fold_sc = make_synthetic_demo_traj("fold", 240, np.random.default_rng(0), random_params=False)
    demo_fling_sc = make_synthetic_demo_traj("fling", 240, np.random.default_rng(1), random_params=False)

    # Load ALL replay clips in --replays for exact held-out demo evaluation!
    replay_clips = []
    if args.replays and os.path.exists(os.path.join(args.replays, "index.json")):
        with open(os.path.join(args.replays, "index.json")) as f:
            r_idx = json.load(f)
        for item in r_idx:
            rname = item["name"]
            jp = os.path.join(args.replays, f"{rname}.json")
            bp = os.path.join(args.replays, f"{rname}.bin")
            if not (os.path.exists(jp) and os.path.exists(bp)):
                continue
            with open(jp) as f:
                cm = json.load(f)
            q = np.fromfile(bp, dtype="<i2")
            rnx, rny = cm["size"]
            rn = rnx * rny
            rpos = np.empty(len(q), np.float32)
            for k in range(3):
                rpos[k::3] = cm["lo"][k] + ((q[k::3].astype(np.float32) + 32768.0) / 65535.0) * cm["span"][k]
            rpos = rpos.reshape(cm["frames"], rn, 3)
            rpos_pad = np.zeros((cm["frames"], M.N_MAX, 3), np.float32)
            rpos_pad[:, :rn] = rpos
            h_vid = np.full((H,), -1, np.int32)
            h_t0 = np.full((H,), cm["frames"] + 1, np.int32)
            h_t1 = np.full((H,), cm["frames"] + 1, np.int32)
            for k, gr in enumerate(cm["grips"][:H]):
                h_vid[k], h_t0[k], h_t1[k] = gr["vertex"], gr["t0"], gr["t1"]
            Tr = cm["frames"] - 1
            sph_c = np.zeros((Tr + 1, 2, 3), np.float32)
            sph_r = np.zeros((2,), np.float32)
            sph_on = np.zeros((2,), np.float32)
            for k, sp in enumerate(cm.get("spheres", [])[:2]):
                arr = np.asarray(sp["c"], np.float32)
                sph_c[:, k] = arr[:Tr + 1] if len(arr) > Tr else np.pad(arr, ((0, Tr + 1 - len(arr)), (0, 0)), mode="edge")
                sph_r[k], sph_on[k] = float(sp["r"]), 1.0
            cap_a = np.zeros((Tr + 1, 2, 3), np.float32)
            cap_b = np.zeros((Tr + 1, 2, 3), np.float32)
            cap_r = np.zeros((2,), np.float32)
            cap_on = np.zeros((2,), np.float32)
            for k, cp in enumerate(cm.get("capsules", [])[:2]):
                aa, bb = np.asarray(cp["a"], np.float32), np.asarray(cp["b"], np.float32)
                cap_a[:, k] = aa[:Tr + 1] if len(aa) > Tr else np.pad(aa, ((0, Tr + 1 - len(aa)), (0, 0)), mode="edge")
                cap_b[:, k] = bb[:Tr + 1] if len(bb) > Tr else np.pad(bb, ((0, Tr + 1 - len(bb)), (0, 0)), mode="edge")
                cap_r[k], cap_on[k] = float(cp["r"]), 1.0
            replay_clips.append({
                "name": rname, "kind": item["kind"], "size": (rnx, rny),
                "sc": {
                    **tables((rnx, rny)),
                    "pos": rpos_pad, "h_vid": h_vid, "h_t0": h_t0, "h_t1": h_t1,
                    "sph_c": sph_c, "sph_r": sph_r, "sph_on": sph_on,
                    "cap_a": cap_a, "cap_b": cap_b, "cap_r": cap_r, "cap_on": cap_on,
                    "wind": np.asarray(cm["wind"], np.float32), "kb": np.float32(cm["kb"]), "mu": np.float32(cm["mu"]),
                },
            })

    # Physics probes (exact mirror of train_v2_jax.py)
    nx_p, ny_p = 26, 26
    n_p = nx_p * ny_p
    gt_p = {k: jnp.asarray(v) for k, v in M.graph_tables(nx_p, ny_p).items()}
    ii_p, jj_p = np.meshgrid(np.arange(nx_p), np.arange(ny_p), indexing="ij")
    none_p = jnp.zeros((M.N_MAX,), bool)
    empty_p = {k: jnp.asarray(v) for k, v in make_empty_obs_np().items()}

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

    def strain_stats(pred, size):
        ed = np.array(M.grid_edges(*size))
        rl = M.SPACING * np.linalg.norm(
            np.array(np.unravel_index(ed[:, 0], size)) - np.array(np.unravel_index(ed[:, 1], size)), axis=0
        )
        ln = np.linalg.norm(pred[..., ed[:, 0], :] - pred[..., ed[:, 1], :], axis=-1)
        st = np.abs(ln / rl - 1.0) * 100.0
        return st

    def evaluate(step_i, p_eval=None):
        p_eval = ema_params if p_eval is None else p_eval
        errs, st_end, st_pmax, kinds_all = [], [], [], []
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
            st = strain_stats(pred, size)  # [Bv, T, E]
            st_end.append(st[:, -1].mean(-1))
            st_pmax.append(st.max((1, 2)))
            kinds_all.extend(list(c_np["kinds"]))
        errs = np.concatenate(errs)
        st_end = np.concatenate(st_end)
        st_pmax = np.concatenate(st_pmax)

        # Demo fold & fling probes
        def eval_demo(sc, size):
            n = size[0] * size[1]
            sub = {k: jnp.asarray(v)[None] for k, v in sc.items()}
            pred = np.asarray(rollout_subbatch(p_eval, sub))[0, :, :n]
            st = strain_stats(pred, size)
            return st.mean(-1).max(), st.max(), st[-1].mean(), st[-1].max()

        fm_pk, fx_pk, fm_end, fx_end = eval_demo(demo_fold_sc, (31, 31))
        flm_pk, flx_pk, flm_end, flx_end = eval_demo(demo_fling_sc, (31, 26))

        replay_parts = []
        replay_err_sum = 0.0
        replay_pmax_sum = 0.0
        for rc in replay_clips:
            size = rc["size"]
            n = size[0] * size[1]
            sub = {k: jnp.asarray(v)[None] for k, v in rc["sc"].items()}
            pred = np.asarray(rollout_subbatch(p_eval, sub))[0, :, :n]
            gt_p_r = rc["sc"]["pos"][:, :n]
            md = float(np.linalg.norm(pred[-1] - gt_p_r[-1], axis=-1).mean() * 100.0)
            st_r = strain_stats(pred, size)
            replay_err_sum += md
            replay_pmax_sum += float(st_r.max())
            extra = ""
            if rc["kind"] == "fold":
                yb = pred[-1].reshape(31, 31, 3)[:, 2:12, 1].mean() * 1000.0
                yt = pred[-1].reshape(31, 31, 3)[:, 19:29, 1].mean() * 1000.0
                extra = f" gap={yt-yb:.1f}mm"
            replay_parts.append(f"{rc['kind']}:{md:.2f}cm(pk={st_r.max():.0f}%,end={st_r[-1].mean():.2f}%/{st_r[-1].max():.0f}%{extra})")

        ah, af, ast, drop_v, drop_f, creep = [np.asarray(v) for v in run_probes(p_eval)]
        print(
            f"probes step {step_i}: hang=({ah[0]:+.2f},{ah[1]:+.2f},{ah[2]:+.2f})g "
            f"still=({ast[0]:+.2f},{ast[1]:+.2f},{ast[2]:+.2f})g "
            f"ff_v={float(drop_v):.3f}x ff_f={float(drop_f):.3f}x creep2s={float(creep):.3f}cm",
            flush=True,
        )
        print(
            f"eval step {step_i} ({len(errs)} clips): rmse@30={errs[:,30].mean()*100:.2f}cm "
            f"@100={errs[:,100].mean()*100:.2f}cm @end={errs[:,-1].mean()*100:.2f}cm "
            f"|strain|@end={st_end.mean():.2f}% peakMaxSt={st_pmax.mean():.1f}% (worst {st_pmax.max():.1f}%)",
            flush=True,
        )
        print(
            f"  demo RobotFold: peakMean={fm_pk:.2f}% peakMax={fx_pk:.1f}% end={fm_end:.2f}%/{fx_end:.1f}% | "
            f"RobotFling: peakMean={flm_pk:.2f}% peakMax={flx_pk:.1f}% end={flm_end:.2f}%/{flx_end:.1f}%",
            flush=True,
        )
        if replay_parts:
            print("  replays: " + "  ".join(replay_parts), flush=True)
        by_k = {}
        for k, e in zip(kinds_all, errs[:, -1]):
            by_k.setdefault(str(k), []).append(float(e) * 100.0)
        print("  by kind @end: " + "  ".join(f"{k}:{np.mean(v):.1f}cm" for k, v in sorted(by_k.items())), flush=True)
        replay_mean_err = replay_err_sum / max(len(replay_clips), 1)
        replay_mean_pk = replay_pmax_sum / max(len(replay_clips), 1)
        score = (
            6.0 * replay_mean_err
            + 0.12 * replay_mean_pk
            + 0.12 * float(fx_pk)
            + 0.02 * float(flx_pk)
            + 0.15 * float(errs[:, -1].mean() * 100.0)
            + 25.0 * max(0.0, float(creep) - 0.25)
            + 40.0 * max(0.0, 0.90 - float(drop_v))
        )
        return score, replay_mean_err, float(fx_pk)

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

    best_score, _, _ = evaluate(start_step)
    key = jax.random.PRNGKey(args.seed + start_step)
    t_log = time.time()
    buf_loss, buf_sup, buf_ef, buf_er, buf_mem, buf_self, buf_age = [], [], [], [], [], [], []

    for step_i in range(start_step, args.steps):
        if step_i % args.swap_every == 0 and step_i > start_step:
            add_chunk(load_chunk(random.choice(data_files)))

        batch_np = sample_batch_np()
        batch_j = jax.tree.map(jnp.asarray, batch_np)
        key, tk = jax.random.split(key)
        params, ema_params, opt_state, loss, aux = train_step(params, ema_params, opt_state, batch_j, tk)
        sup_v, e_v, mem_v, self_v, bend_v, x_next_all = aux
        x_next_ro = np.asarray(x_next_all[Bf:])

        # Advance persistent own-rollout slots
        for bi in range(Br):
            sl = ro_slots[bi]
            xn = x_next_ro[bi]
            bad = (not np.isfinite(xn).all()) or (np.abs(xn).max() > 3.0)
            sl["x2"], sl["x1"], sl["x0"] = sl["x1"], sl["x0"], np.clip(np.nan_to_num(xn), -3.0, 3.0)
            sl["t"] += 1
            sl["age"] += 1
            if bad or sl["age"] >= sl["max_age"] or sl["t"] >= T - 1:
                reset_rollout_slot(bi)

        sup_np = np.asarray(sup_v)
        e_np = np.asarray(e_v)
        buf_loss.append(float(loss))
        buf_sup.append(float(sup_np[:Bf].mean()) if Bf > 0 else 0.0)
        buf_ef.append(float(e_np[:Bf].mean()) if Bf > 0 else 0.0)
        buf_er.append(float(e_np[Bf:].mean()) if Br > 0 else 0.0)
        buf_mem.append(float(np.asarray(mem_v)[Bf:].mean()) if Br > 0 else 0.0)
        buf_self.append(float(np.asarray(self_v)[Bf:].mean()) if Br > 0 else 0.0)
        buf_age.append(float(np.mean([sl["age"] for sl in ro_slots])) if Br > 0 else 0.0)

        if (step_i + 1) % args.log_every == 0:
            dt = time.time() - t_log
            t_log = time.time()
            print(
                f"step {step_i+1:6d} loss {np.mean(buf_loss):.3f} sup {np.mean(buf_sup):.3f} "
                f"e_sup {np.mean(buf_ef):.2f} e_ro {np.mean(buf_er):.2f} "
                f"(mem {np.mean(buf_mem):.1f} self {np.mean(buf_self):.2f}) age {np.mean(buf_age):.0f} "
                f"lr {float(sched(step_i)):.2e} {args.log_every / dt:.1f} it/s",
                flush=True,
            )
            buf_loss, buf_sup, buf_ef, buf_er, buf_mem, buf_self, buf_age = [], [], [], [], [], [], []

        do_eval = (step_i + 1) % args.eval_every == 0
        do_save = (step_i + 1) % args.save_every == 0
        if do_eval or do_save:
            save_ckpt(step_i + 1, tag=(f"{step_i+1:07d}" if do_eval else None))
            if do_eval:
                score, rmse_cm, fx_pk = evaluate(step_i + 1)
                if score < best_score:
                    best_score = score
                    save_ckpt(step_i + 1, tag="best")
                    print(f"  -> NEW BEST score={best_score:.2f} (rmse={rmse_cm:.2f}cm, foldPeakMax={fx_pk:.1f}%)", flush=True)
                    if args.export_dir:
                        export_webgpu(jax.device_get(ema_params), cfg, stats_np, args.export_dir, source=f"energy_ft_{step_i+1}")

    save_ckpt(args.steps, tag="final")
    score, rmse_cm, fx_pk = evaluate(args.steps)
    if score < best_score:
        save_ckpt(args.steps, tag="best")
        if args.export_dir:
            export_webgpu(jax.device_get(ema_params), cfg, stats_np, args.export_dir, source=f"energy_ft_{args.steps}")


if __name__ == "__main__":
    main()
