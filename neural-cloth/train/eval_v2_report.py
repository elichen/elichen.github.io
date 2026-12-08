"""Evaluate exported ClothNetV2 model on validation chunks + physics probes + side-by-side GIFs."""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mgn_v2 as M
from train_v2 import load_chunk, held_at, obs_at, graph_of, to_torch, new_grip, grip_kin, SCENE_KEYS
from render3d import render_pair


def load_exported_v2(model_dir, device="cpu"):
    with open(os.path.join(model_dir, "cloth.json")) as f:
        meta = json.load(f)
    raw = np.fromfile(os.path.join(model_dir, "cloth.bin"), dtype="<f4")
    tmap = {}
    for t in meta["tensors"]:
        sz = int(np.prod(t["shape"]))
        tmap[t["name"]] = raw[t["offset"]:t["offset"] + sz].reshape(t["shape"])

    model = M.ClothNetV2(meta["config"]).to(device)

    def load_mlp(prefix, mlp):
        for i, lin in enumerate(mlp.layers):
            lin.weight.data.copy_(torch.tensor(tmap[f"{prefix}.l{i}.w"].T, dtype=torch.float32))
            lin.bias.data.copy_(torch.tensor(tmap[f"{prefix}.l{i}.b"], dtype=torch.float32))
        if mlp.ln is not None:
            mlp.ln.weight.data.copy_(torch.tensor(tmap[f"{prefix}.ln.g"], dtype=torch.float32))
            mlp.ln.bias.data.copy_(torch.tensor(tmap[f"{prefix}.ln.b"], dtype=torch.float32))

    def load_edge(prefix, emlp):
        emlp.l0.weight.data.copy_(torch.tensor(tmap[f"{prefix}.l0.w"].T, dtype=torch.float32))
        emlp.l0.bias.data.copy_(torch.tensor(tmap[f"{prefix}.l0.b"], dtype=torch.float32))
        for i, lin in enumerate(emlp.tail.layers, start=1):
            lin.weight.data.copy_(torch.tensor(tmap[f"{prefix}.l{i}.w"].T, dtype=torch.float32))
            lin.bias.data.copy_(torch.tensor(tmap[f"{prefix}.l{i}.b"], dtype=torch.float32))
        if emlp.tail.ln is not None:
            emlp.tail.ln.weight.data.copy_(torch.tensor(tmap[f"{prefix}.ln.g"], dtype=torch.float32))
            emlp.tail.ln.bias.data.copy_(torch.tensor(tmap[f"{prefix}.ln.b"], dtype=torch.float32))

    def load_block(prefix, blk):
        load_edge(f"{prefix}.edge", blk.edge)
        if blk.has_world:
            load_edge(f"{prefix}.world", blk.world)
        load_mlp(f"{prefix}.node", blk.node)

    load_mlp("enc_node", model.enc_node)
    for l, m in enumerate(model.enc_edge):
        load_mlp(f"enc_edge{l}", m)
    load_mlp("enc_world", model.enc_world)
    for lvl, blks in enumerate(model.down_blocks):
        for i, blk in enumerate(blks):
            load_block(f"down{lvl}_{i}", blk)
    for i, blk in enumerate(model.bot_blocks):
        load_block(f"bot3_{i}", blk)
    for lvl, blks in zip((2, 1, 0), model.up_blocks):
        for i, blk in enumerate(blks):
            load_block(f"up{lvl}_{i}", blk)
    load_mlp("dec", model.dec)
    model.eval()
    stats = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in meta["stats"].items()}
    return meta, model, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--gifs", default=None)
    args = ap.parse_args()
    meta, model, stats = load_exported_v2(args.model, "cpu")
    vfiles = sorted(glob.glob(os.path.join(args.valid, "chunk_*.npz")))
    if args.gifs:
        os.makedirs(args.gifs, exist_ok=True)
    errs, strains, kinds = [], [], []
    with torch.no_grad():
        for ci, vf in enumerate(vfiles):
            c_np = load_chunk(vf)
            size = tuple(int(v) for v in c_np["size"][0])
            n = size[0] * size[1]
            sc = to_torch(c_np, "cpu")
            g = graph_of(sc)
            Bv, Tv = sc["pos"].shape[0], sc["pos"].shape[1] - 1
            x2, x1, x0 = sc["pos"][:, 0], sc["pos"][:, 0], sc["pos"][:, 1]
            out = [sc["pos"][:, 0], sc["pos"][:, 1]]
            grip = new_grip(sc)
            for t in range(1, Tv):
                tt = torch.full((Bv,), t)
                held = held_at(sc, tt)
                nxt = grip_kin(sc, tt, x0, grip)
                a = model.predict(stats, x2, x1, x0, nxt, held, obs_at(sc, tt), sc["kb"], sc["mu"], sc["wind"][:, min(t, Tv - 1)], g)
                x = M.integrate(stats, a.clamp(-50, 50), x1, x0, nxt, held, obs_at(sc, tt + 1))
                x = torch.where(g["valid"][..., None], x, torch.zeros_like(x))
                out.append(x)
                x2, x1, x0 = x1, x0, x
            pred = torch.stack(out, 1)[:, :, :n].numpy()
            gt = c_np["pos"][:, :, :n]
            errs.append(np.sqrt(np.mean(np.sum((pred - gt) ** 2, -1), 2)))
            ed = np.array(M.grid_edges(*size))
            rl = M.SPACING * np.linalg.norm(
                np.array(np.unravel_index(ed[:, 0], size)) - np.array(np.unravel_index(ed[:, 1], size)), axis=0
            )
            ln = np.linalg.norm(pred[:, :, ed[:, 0]] - pred[:, :, ed[:, 1]], axis=-1)
            strains.append(np.abs(ln / rl - 1).mean(-1))
            kinds.extend(list(c_np["kinds"]))
            if args.gifs and ci == 0:
                for b in range(min(4, Bv)):
                    render_pair(os.path.join(args.gifs, f"val_{ci}_{b}_{c_np['kinds'][b]}.gif"),
                                gt[b], pred[b], M.grid_tris(*size), {k: c_np[k][b] for k in SCENE_KEYS})
    errs = np.concatenate(errs)
    strains = np.concatenate(strains)
    print(f"Exported v2 ({len(errs)} clips): rmse@30={errs[:,30].mean()*100:.2f}cm @100={errs[:,100].mean()*100:.2f}cm "
          f"@end={errs[:,-1].mean()*100:.2f}cm |strain|@end={strains[:,-1].mean()*100:.2f}%")


if __name__ == "__main__":
    main()
