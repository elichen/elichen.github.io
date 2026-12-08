"""Export trained JAX ClothNetV2 checkpoint to WebGPU files (cloth.json, cloth.bin) + golden.json."""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import jax
import jax.numpy as jnp

import mgn_v2_jax as M
from train_v2_jax import load_chunk, held_at, obs_at, graph_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid", default=None)
    ap.add_argument("--golden-traj", type=int, default=0)
    ap.add_argument("--golden-frame", type=int, default=120)
    args = ap.parse_args()

    with open(args.ckpt, "rb") as f:
        ck = pickle.load(f)
    cfg, stats_np = ck["cfg"], ck["stats"]
    params_np = ck.get("ema") or ck["params"]
    params = jax.tree.map(jnp.asarray, params_np)
    os.makedirs(args.out, exist_ok=True)

    tensors, blobs, offset = [], [], 0
    for name, arr in M.flatten_params(params):
        arr = np.asarray(arr, np.float32)
        tensors.append({"name": name, "shape": list(arr.shape), "offset": offset})
        blobs.append(arr.ravel())
        offset += arr.size
    np.concatenate(blobs).astype("<f4").tofile(os.path.join(args.out, "cloth.bin"))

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
        "source": os.path.basename(args.ckpt),
    }
    with open(os.path.join(args.out, "cloth.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"exported v2 model: {offset:,} floats ({offset * 4 / 1e6:.2f} MB) -> {args.out}")

    if args.valid:
        vfiles = sorted(glob.glob(os.path.join(args.valid, "chunk_*.npz")))
        ch = load_chunk(vfiles[0])
        b = min(args.golden_traj, len(ch["pos"]) - 1)
        t = args.golden_frame
        size = [int(v) for v in ch["size"][b]]
        n = size[0] * size[1]
        sc = {k: jnp.asarray(v[b]) for k, v in ch.items() if k not in ("size", "kinds")}
        g = graph_of(sc)
        st = {k: jnp.asarray(v, jnp.float32) for k, v in stats_np.items()}
        held = held_at(sc, t)
        o0, o1 = obs_at(sc, t), obs_at(sc, t + 1)
        x2, x1, x0, kin = sc["pos"][t - 2], sc["pos"][t - 1], sc["pos"][t], sc["pos"][t + 1]
        w = sc["wind"][t]
        a = M.predict(params, st, x2, x1, x0, kin, held, o0, sc["kb"], sc["mu"], w, g, use_bf16=False)
        nxt = M.integrate(st, a, x1, x0, kin, held, o1)
        _, wm = M.world_neighbors(x0, g["rest"], g["valid"])
        golden = {
            "version": 2, "size": size, "n": n,
            "x2": np.asarray(x2[:n]).ravel().tolist(),
            "x1": np.asarray(x1[:n]).ravel().tolist(),
            "x0": np.asarray(x0[:n]).ravel().tolist(),
            "kin": np.asarray(kin[:n]).ravel().tolist(),
            "held": np.asarray(held[:n]).astype(int).tolist(),
            "obs": {k: np.asarray(v).tolist() for k, v in o0.items()},
            "obs_next": {k: np.asarray(v).tolist() for k, v in o1.items()},
            "kb": float(sc["kb"]), "mu": float(sc["mu"]), "wind": np.asarray(w).tolist(),
            "acc_norm": np.asarray(a[:n]).ravel().tolist(),
            "next": np.asarray(nxt[:n]).ravel().tolist(),
            "world_edges": int(np.asarray(wm[:n]).sum()),
        }
        with open(os.path.join(args.out, "golden.json"), "w") as f:
            json.dump(golden, f)
        print(f"golden: {size}, {n} verts, {int(np.asarray(held[:n]).sum())} held, {golden['world_edges']} world edges")


if __name__ == "__main__":
    main()
