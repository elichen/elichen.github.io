"""Export trained ClothNetV2 checkpoint to WebGPU model files (cloth.json, cloth.bin) + golden parity test.

python export_v2.py runs/s3/ckpt_best.pt --out ../model --valid data/valid
python export_v2.py --random --out ../model --valid data/valid
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

import mgn_v2 as M
from train_v2 import load_chunk, held_at, obs_at, graph_of, to_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid", default=None)
    ap.add_argument("--golden-traj", type=int, default=0)
    ap.add_argument("--golden-frame", type=int, default=120)
    args = ap.parse_args()

    if args.random:
        torch.manual_seed(1)
        cfg = dict(M.DEFAULT_V_CFG)
        model = M.ClothNetV2(cfg)
        stats = {
            "vel_mean": np.zeros(3, np.float32), "vel_std": np.full(3, 0.005, np.float32),
            "acc_mean": np.zeros(3, np.float32), "acc_std": np.full(3, 0.002, np.float32),
        }
        source = "random_v2"
    else:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg, stats = ck["cfg"], ck["stats"]
        model = M.ClothNetV2(cfg)
        state = ck.get("ema") or ck["model"]
        model.load_state_dict(state)
        source = os.path.basename(args.ckpt)
    model.eval()
    os.makedirs(args.out, exist_ok=True)

    tensors, blobs, offset = [], [], 0
    for name, arr in M.flatten_state(model):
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
        "stats": {k: [float(x) for x in np.asarray(v)] for k, v in stats.items()},
        "params": int(offset),
        "tensors": tensors,
        "source": source,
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
        sc = to_torch({k: v[b:b + 1] for k, v in ch.items() if k not in ("size", "kinds")}, "cpu")
        g = graph_of(sc)
        st = {k: torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in stats.items()}
        tt = torch.tensor([t], dtype=torch.long)
        held = held_at(sc, tt)
        o0, o1 = obs_at(sc, tt), obs_at(sc, tt + 1)
        x2, x1, x0, kin = sc["pos"][:, t - 2], sc["pos"][:, t - 1], sc["pos"][:, t], sc["pos"][:, t + 1]
        w = sc["wind"][:, t]
        with torch.no_grad():
            a = model.predict(st, x2, x1, x0, kin, held, o0, sc["kb"], sc["mu"], w, g)
            nxt = M.integrate(st, a, x1, x0, kin, held, o1)
            _, wm = M.world_neighbors(x0, g["rest"], g["valid"])
        golden = {
            "version": 2,
            "size": size, "n": n,
            "x2": x2[0, :n].numpy().ravel().tolist(),
            "x1": x1[0, :n].numpy().ravel().tolist(),
            "x0": x0[0, :n].numpy().ravel().tolist(),
            "kin": kin[0, :n].numpy().ravel().tolist(),
            "held": held[0, :n].int().numpy().tolist(),
            "obs": {k: v[0].numpy().tolist() for k, v in o0.items()},
            "obs_next": {k: v[0].numpy().tolist() for k, v in o1.items()},
            "kb": float(sc["kb"][0]), "mu": float(sc["mu"][0]), "wind": w[0].numpy().tolist(),
            "acc_norm": a[0, :n].numpy().ravel().tolist(),
            "next": nxt[0, :n].numpy().ravel().tolist(),
            "world_edges": int(wm[0, :n].sum()),
        }
        with open(os.path.join(args.out, "golden.json"), "w") as f:
            json.dump(golden, f)
        print(f"golden: {size}, {n} verts, {int(held[0, :n].sum())} held, {golden['world_edges']} world edges")


if __name__ == "__main__":
    main()
