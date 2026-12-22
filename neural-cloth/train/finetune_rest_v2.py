"""Teach ClothNetV2 to lie still, without losing how it moves.

The physics-energy fine-tune (finetune_energy_v2_jax.py) lowered stretch, but its energy has no gravity and
its still-table examples are exactly flat, so nothing brings a slightly raised edge down again: an untouched
towel curled up 5 cm in 5 s. This run continues from those weights on the network's own long rollouts:

  * untouched towels: relax to the flat sheet, which is the exact rest state
  * towels at rest on the table: follow the weights from before the energy fine-tune, which lie still
  * everything else: follow the shipped weights
  * all: a penalty on edges stretched or squeezed more than 3% in the next frame

python finetune_rest_v2.py --ship model_ship --rest model_base --out out --minutes 40 --steps 4000 --batch 12 --scenes 400

The page's weights are the plain average of steps 1000 and 3694 of that run (40 minutes on a T4).
"""
import argparse
import functools
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import cloth as C
import mgn_v2 as M
import scenes as S

C.grid_mesh = functools.lru_cache(None)(C.grid_mesh)
FRAMES = 300
OBS = ("sph_c", "sph_r", "sph_on", "cap_a", "cap_b", "cap_r", "cap_on")


def load_export(d):
    meta = json.load(open(f"{d}/cloth.json"))
    w = np.fromfile(f"{d}/cloth.bin", "<f4")
    model = M.ClothNetV2(meta["config"])
    names = [n for n, _ in M.flatten_state(model)]
    params = []

    def mlp(m):
        for lin in m.layers:
            params.extend([lin.weight, lin.bias])
        if m.ln is not None:
            params.extend([m.ln.weight, m.ln.bias])

    def edge(m):
        params.extend([m.l0.weight, m.l0.bias])
        mlp(m.tail)

    def block(b):
        edge(b.edge)
        if b.has_world:
            edge(b.world)
        mlp(b.node)

    mlp(model.enc_node)
    for m in model.enc_edge:
        mlp(m)
    mlp(model.enc_world)
    for blks in [*model.down_blocks, [*model.bot_blocks], *model.up_blocks]:
        for b in blks:
            block(b)
    mlp(model.dec)
    assert [t["name"] for t in meta["tensors"]] == names and len(params) == len(names)
    for t, p in zip(meta["tensors"], params):
        a = torch.tensor(w[t["offset"]:t["offset"] + p.numel()].reshape(t["shape"]))
        p.data = (a.T if t["name"].endswith(".w") else a).clone().contiguous()
    return model, meta


def export(model, meta, out, source):
    os.makedirs(out, exist_ok=True)
    np.concatenate([np.asarray(a, np.float32).ravel() for _, a in M.flatten_state(model)]).astype("<f4").tofile(f"{out}/cloth.bin.tmp")
    os.replace(f"{out}/cloth.bin.tmp", f"{out}/cloth.bin")
    json.dump({**meta, "source": source}, open(f"{out}/cloth.json", "w"), indent=1)


def make_scene(rng):
    """One rollout: x0, grips, obstacles, material, and whether the flat sheet is its rest state."""
    u = rng.random()
    if u < 0.55:
        mesh, sc, kind = S.random_scene(rng, FRAMES)
        rest = mesh["rest"]
        size = tuple(int(round(v / M.SPACING)) + 1 for v in rest.max(0))
        still, length = False, 420
    else:
        size = S.pick_size(rng)
        rest = C.grid_mesh(*size)["rest"]
        a = rng.uniform(0, 2 * np.pi)
        r = rest - rest.mean(0)
        x = np.stack([math.cos(a) * r[:, 0] + math.sin(a) * r[:, 1], np.full(len(r), rng.uniform(0.003, 0.0055)),
                      -math.sin(a) * r[:, 0] + math.cos(a) * r[:, 1]], 1)
        _, base, _ = S.random_scene(rng, FRAMES, (16, 16), "lift_release")
        sc = {k: np.zeros_like(v) for k, v in base.items()}
        sc.update(x0=x.astype(np.float32), kb=base["kb"], mu=base["mu"], h_vid=-np.ones(2, np.int32),
                  h_t0=np.full(2, 9999, np.int32), h_t1=np.full(2, 9999, np.int32))
        still, length = u >= 0.75, 420
        if not still:   # a small tug, then let go
            sc["h_vid"][0], sc["h_t0"][0] = rng.integers(len(r)), 5
            n = int(rng.integers(4, 30))
            sc["h_t1"][0] = 5 + n
            d = rng.normal(size=3) * 0.03
            d[1] = rng.uniform(0.0, 0.12)
            s = np.clip((np.arange(FRAMES + 1) - 5) / n, 0, 1)
            sc["h_disp"][:, 0] = s[:, None] * d
    n = len(sc["x0"])
    x0 = np.zeros((M.N_MAX, 3), np.float32)
    x0[:n] = sc["x0"]
    flat = x0.copy()
    flat[:n, 1] = 0.0045
    return size, dict(sc, x0=x0, flat=flat, still=np.float32(still), length=np.int32(length))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ship", required=True)
    ap.add_argument("--rest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--scenes", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--strain", type=float, default=30.0)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model, meta = load_export(args.ship)
    ship, _ = load_export(args.ship)
    rest, _ = load_export(args.rest)
    ema, _ = load_export(args.ship)
    for m in (model, ship, rest, ema):
        m.to(dev)
    for m in (ship, rest, ema):
        m.requires_grad_(False)
    st = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in meta["stats"].items()}
    g_dt2 = torch.tensor([0.0, M.G_DT2_Y, 0.0], device=dev)

    t0 = time.time()
    made = [make_scene(rng) for _ in range(args.scenes)]
    sizes = sorted({s for s, _ in made})
    tabs = [M.graph_tables(*s) for s in sizes]
    G = {k: torch.tensor(np.stack([t[k] for t in tabs]), device=dev) for k in tabs[0]}
    size_id = torch.tensor([sizes.index(s) for s, _ in made], device=dev)
    P = {k: torch.tensor(np.stack([sc[k] for _, sc in made]), device=dev) for k in made[0][1]}
    P["h_vid"] = P["h_vid"].long()
    print(f"{len(made)} scenes in {time.time() - t0:.0f}s, sizes {sizes}", flush=True)

    B = args.batch
    ar = torch.arange(B, device=dev)
    pick = lambda k: torch.randint(len(made), (k,), device=dev)
    slot = pick(B)
    x2 = P["x0"][slot].clone(); x1 = x2.clone(); x0 = x2.clone()
    t = torch.zeros(B, dtype=torch.long, device=dev)
    off = torch.zeros(B, 2, 3, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    lr_at = lambda k: args.lr * min(1, (k + 1) / 200) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, k / args.steps))))

    def obs_at(tt):
        a, b = tt.clamp(max=FRAMES), (tt + 1).clamp(max=FRAMES)
        o = {k: (P[k][slot, a] if k in ("sph_c", "cap_a", "cap_b") else P[k][slot]) for k in OBS}
        for k, v in (("sph_c", "sph_v"), ("cap_a", "cap_va"), ("cap_b", "cap_vb")):
            o[v] = (P[k][slot, b] - P[k][slot, a]) / M.FRAME_DT
        return o

    log = {}
    start = time.time()
    for step in range(args.steps):
        done = (t >= P["length"][slot]) | ~torch.isfinite(x0).all(-1).all(-1) | (x0.abs().amax((1, 2)) > 3)
        fresh = pick(B)
        slot = torch.where(done, fresh, slot)
        t = torch.where(done, torch.zeros_like(t), t)
        d3 = done[:, None, None]
        s0 = P["x0"][slot]
        x2, x1, x0 = (torch.where(d3, s0, x) for x in (x2, x1, x0))

        g = {k: v[size_id[slot]] for k, v in G.items()}
        hv, ht0, ht1 = P["h_vid"][slot], P["h_t0"][slot], P["h_t1"][slot]
        tc, tn = t.clamp(max=FRAMES), (t + 1).clamp(max=FRAMES)
        on = (hv >= 0) & (ht0 <= t[:, None]) & (t[:, None] < ht1)
        at = x0[ar[:, None], hv.clamp(min=0)]
        disp = P["h_disp"][slot]
        off = torch.where((on & (ht0 == t[:, None]))[..., None], at - disp[ar, tc], off)
        held = torch.zeros(B, M.N_MAX + 1, dtype=torch.bool, device=dev)
        held.scatter_(1, torch.where(on, hv, M.N_MAX), True)
        held = held[:, :-1]
        kin = torch.cat([x0, x0[:, :1]], 1)
        kin.scatter_(1, torch.where(on, hv, M.N_MAX)[..., None].expand(-1, -1, 3), off + disp[ar, tn])
        kin = kin[:, :-1]
        valid = g["valid"]
        free = (valid & ~held).float()
        nf = free.sum(1).clamp(min=1)
        wind = P["wind"][slot, tc.clamp(max=FRAMES - 1)]
        o0, o1 = obs_at(t), obs_at(t + 1)
        inp = (st, x2, x1, x0, kin, held, o0, P["kb"][slot], P["mu"][slot], wind, g)

        with torch.no_grad(), amp:
            a_ship, a_rest = ship.predict(*inp).float(), rest.predict(*inp).float()
        with torch.no_grad():
            v = x0 - x1
            speed = (v.norm(dim=-1) * free).sum(1) / nf * 60
            top = (x0[..., 1] * free).amax(1)
            bare = (o0["sph_on"].sum(1) + o0["cap_on"].sum(1) + wind.abs().sum(1)) == 0
            # 1 for a towel lying loose on the bare table, 0 for one that is held or moving
            calm = torch.sigmoid((0.12 - speed) / 0.03) * torch.sigmoid((0.09 - top) / 0.015) * (~on.any(1)) * bare
            target = a_ship + calm[:, None, None] * (a_rest - a_ship)
            flat = P["flat"][slot]
            back = x0 + 0.85 * v - 0.03 * (x0 - flat)
            a_flat = (back - 2 * x0 + x1 - g_dt2 - st["acc_mean"]) / st["acc_std"]
            still = P["still"][slot] > 0
            target = torch.where(still[:, None, None], a_flat, target)
            calm = torch.where(still, torch.ones_like(calm), calm)

        with amp:
            a = model.predict(*inp)
        a = a.float()
        err = (a - target) * free[..., None]
        near = torch.sqrt((err * err).sum(-1) + 0.02 ** 2) - 0.02      # small errors matter at rest: they add up
        far = F.huber_loss(err, torch.zeros_like(err), delta=3.0, reduction="none").sum(-1)
        fit = (calm[:, None] * near * 2 + (1 - calm[:, None]) * far).sum(1) / nf
        com = ((err.sum(1) / nf[:, None]) ** 2).sum(-1)
        y = torch.where(held[..., None], kin, 2 * x0 - x1 + g_dt2 + a * st["acc_std"] + st["acc_mean"])
        yp = M.pad(y)
        dy = M.bgather(yp, g["nbr0"]) - y[:, :, None]
        du = M.bgather(M.pad(g["rest"]), g["nbr0"]) - g["rest"][:, :, None]
        e = (torch.sqrt((dy * dy).sum(-1) + 1e-12) / torch.sqrt((du * du).sum(-1) + 1e-12) - 1).abs()
        e = torch.where(g["mask0"].bool() & valid[..., None], e, torch.zeros_like(e))
        over = F.relu(e - 0.03).clamp(max=1.0)
        strain = (over ** 2).sum((1, 2)) / (valid.sum(1) * 6)
        loss = (fit + 1.5 * com).mean() + args.strain * strain.mean()

        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        with torch.no_grad():
            dk = min(args.ema, (step + 1) / (step + 10))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - dk)
            xn = M.integrate(st, a.detach().clamp(-50, 50), x1, x0, kin, held, o1)
            xn = torch.where(valid[..., None], xn, torch.zeros_like(xn))
            x2, x1, x0 = x1, x0, xn
            t = t + 1
            late = still & (t > 200)
            for k, val in (("loss", loss), ("fit", fit.mean()), ("strain", strain.mean()), ("calm", calm.mean()), ("skipped", (~torch.isfinite(gn)).float())):
                log.setdefault(k, []).append(val.detach())
            if late.any():
                log.setdefault("still_top_cm", []).append(top[late].mean() * 100)
        if step % 100 == 99:
            print(f"step {step + 1} " + " ".join(f"{k} {torch.stack(v).mean():.4f}" for k, v in log.items())
                  + f" {(time.time() - start) / (step + 1):.3f}s/it", flush=True)
            log = {}
        last = step == args.steps - 1 or time.time() - start > args.minutes * 60
        if step % 1000 == 999 or last:
            export(ema, meta, f"{args.out}/{step + 1}", f"rest_ft_{step + 1}")
        if last:
            break
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
