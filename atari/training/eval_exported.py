"""Evaluate an exported TF.js snapshot (policy.json + policy.bin) directly on ALE.

Decodes the exact int8/f16/f32 tensors identically to atari/policy.js so we verify
zero quantization loss on 100 held-out games before shipping weights to the web app.
"""
import argparse
import json
import os
import numpy as np
import torch

from model import ImpalaC51Net
from eval_ale import evaluate_policy


def load_exported_model(snap_dir: str, device: torch.device) -> ImpalaC51Net:
    meta = json.load(open(os.path.join(snap_dir, "policy.json")))
    buf = open(os.path.join(snap_dir, "policy.bin"), "rb").read()

    decoded = {}
    for t in meta["tensors"]:
        shape = t["shape"]
        n = int(np.prod(shape))
        dt = t["dtype"]
        off = t["offset"]
        if dt == "f32":
            arr = np.frombuffer(buf, dtype=np.float32, count=n, offset=off).reshape(shape).copy()
        elif dt == "f16":
            arr = np.frombuffer(buf, dtype=np.float16, count=n, offset=off).astype(np.float32).reshape(shape).copy()
        elif dt == "i8":
            q = np.frombuffer(buf, dtype=np.int8, count=n, offset=off).reshape(shape).astype(np.float32)
            cols = shape[1]
            scale = np.frombuffer(buf, dtype=np.float32, count=cols, offset=t["scaleOffset"])
            arr = (q * scale[None, :]).copy()
        else:
            raise ValueError(f"Unknown dtype: {dt}")
        decoded[t["name"]] = arr

    support = np.array(
        meta["supportValues"] if "supportValues" in meta
        else np.linspace(-meta["vmax"], meta["vmax"], meta["numAtoms"]),
        dtype=np.float32,
    )
    c0 = decoded["stage0/conv0/kernel"].shape[3]
    width_scale = c0 // 16
    hidden_dim = decoded["projection/kernel"].shape[1]

    net = ImpalaC51Net(
        num_actions=meta["numActions"],
        support_values=support,
        width_scale=width_scale,
        hidden_dim=hidden_dim,
        use_spectral_norm=False,
    ).to(device).eval()

    with torch.no_grad():
        for s in range(3):
            stage = getattr(net, f"stage{s}")
            for c in range(5):
                conv = getattr(stage, f"conv{c}")
                # TF.js [kH, kW, I, O] -> PyTorch [O, I, kH, kW]
                w_pt = np.transpose(decoded[f"stage{s}/conv{c}/kernel"], (3, 2, 0, 1)).copy()
                conv.weight.copy_(torch.from_numpy(w_pt).to(device))
                conv.bias.copy_(torch.from_numpy(decoded[f"stage{s}/conv{c}/bias"]).to(device))
        for name in ("projection", "advantage", "value"):
            layer = getattr(net, name)
            layer.weight.copy_(torch.from_numpy(decoded[f"{name}/kernel"].T.copy()).to(device))
            layer.bias.copy_(torch.from_numpy(decoded[f"{name}/bias"]).to(device))
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snap_dir")
    p.add_argument("game")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=9000)
    args = p.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    net = load_exported_model(args.snap_dir, device)
    res = evaluate_policy(net, args.game, num_games=args.games, seed=args.seed, epsilon=0.001, device=device)
    lo95 = res["mean"] - res["ci95"]
    print(f"[EXPORTED {args.game} {os.path.basename(args.snap_dir)}] "
          f"mean={res['mean']:.1f} ± {res['ci95']:.1f} (lo95={lo95:.1f}, med={res['median']:.0f}, "
          f"min={res['min']:.0f}, max={res['max']:.0f}, n={res['games']}, seed={args.seed})")


if __name__ == "__main__":
    main()
