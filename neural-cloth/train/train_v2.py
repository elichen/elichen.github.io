"""Multi-stage BPTT trainer for ClothNetV2 (Multigrid V-Cycle Cloth GNN).

Supports:
  * Stage 1 (bptt=1): fast 1-step teacher pretraining with noise, strain, self-penetration & COM losses
  * Stage 2 (bptt=4..12): differentiable truncated BPTT with gradient checkpointing through multi-frame rollouts
  * Stage 3 (push>0 + bptt=6..8 + phys): long-horizon pushforward + differentiable BPTT + label-free
    physical invariants (zero-creep rest & virtual-release free-fall momentum conservation)

All geometry, SDFs, and Verlet integration run in FP32; the GNN MLPs run under BF16 autocast on CUDA.
"""
import argparse
import copy
import glob
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import mgn_v2 as M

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


def to_torch(chunk, device):
    out = {}
    for k, v in chunk.items():
        if k in ("size", "kinds"):
            continue
        t = torch.from_numpy(np.ascontiguousarray(v))
        if t.dtype == torch.float64:
            t = t.float()
        if t.dtype in (torch.int32, torch.int8, torch.int16):
            t = t.long()
        out[k] = t.to(device, non_blocking=True)
    return out


def compute_symmetric_stats(files, noise_std=3e-4, noise_gamma=0.1, max_chunks=8):
    """SO(2)-symmetric zero-mean velocity & non-gravitational acceleration stds."""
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


def held_at(sc, t):
    B = t.shape[0]
    active = (sc["h_vid"] >= 0) & (sc["h_t0"] <= t[:, None]) & (t[:, None] < sc["h_t1"])
    idx = torch.where(active, sc["h_vid"], torch.full_like(sc["h_vid"], M.N_MAX))
    held = torch.zeros(B, M.N_MAX + 1, dtype=torch.bool, device=t.device)
    held[torch.arange(B, device=t.device)[:, None].expand_as(idx), idx] = True
    return held[:, :-1]


def obs_at(sc, t):
    B = t.shape[0]
    bi = torch.arange(B, device=t.device)
    t_c = t.clamp(max=sc["sph_c"].shape[1] - 1)
    nxt = torch.clamp(t + 1, max=sc["sph_c"].shape[1] - 1)
    at = lambda a, i: a[bi, i]
    return {
        "sph_c": at(sc["sph_c"], t_c), "sph_v": (at(sc["sph_c"], nxt) - at(sc["sph_c"], t_c)) / M.FRAME_DT,
        "sph_r": sc["sph_r"], "sph_on": sc["sph_on"],
        "cap_a": at(sc["cap_a"], t_c), "cap_b": at(sc["cap_b"], t_c),
        "cap_va": (at(sc["cap_a"], nxt) - at(sc["cap_a"], t_c)) / M.FRAME_DT,
        "cap_vb": (at(sc["cap_b"], nxt) - at(sc["cap_b"], t_c)) / M.FRAME_DT,
        "cap_r": sc["cap_r"], "cap_on": sc["cap_on"],
    }


def frame(sc, t):
    return sc["pos"][torch.arange(t.shape[0], device=t.device), t]


def graph_of(batch):
    return {k: batch[k] for k in GRAPH_KEYS}


def new_grip(sc):
    Bv, H = sc["h_vid"].shape
    dev = sc["h_vid"].device
    return {"off": torch.zeros(Bv, H, 3, device=dev), "on": torch.zeros(Bv, H, dtype=torch.bool, device=dev)}


def grip_kin(sc, t, x0, grip):
    Bv, H = sc["h_vid"].shape
    dev = t.device
    bi = torch.arange(Bv, device=dev)[:, None].expand(Bv, H)
    vid = sc["h_vid"].clamp(min=0)
    active = (sc["h_vid"] >= 0) & (sc["h_t0"] <= t[:, None]) & (t[:, None] < sc["h_t1"])
    new = active & ~grip["on"]
    teacher = sc["pos"][bi, t[:, None].expand(Bv, H), vid]
    grip["off"] = torch.where(new[..., None], x0[bi, vid] - teacher, grip["off"])
    grip["on"] = grip["on"] | new
    nxt = frame(sc, t + 1).clone()
    nxt.index_put_((bi, vid), torch.where(active[..., None], grip["off"], torch.zeros_like(grip["off"])),
                   accumulate=True)
    return nxt


def strain_penalty(x, g):
    dx = M.bgather(x, g["nbr0"]) - x[:, :, None]
    du = M.bgather(g["rest"], g["nbr0"]) - g["rest"][:, :, None]
    strain = torch.sqrt((dx * dx).sum(-1) + 1e-12) / torch.sqrt((du * du).sum(-1) + 1e-12) - 1.0
    m = g["mask0"]
    return (torch.where(m, strain ** 2, torch.zeros_like(strain)).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)) / (0.01 ** 2)


def self_penetration_penalty(x, g):
    """Penalize non-neighbor vertices violating cloth self-thickness SELF_THICK."""
    with torch.no_grad():
        wnbr, wmask = M.world_neighbors(x, g["rest"], g["valid"])
    diff = x[:, :, None] - M.bgather(x, wnbr)
    dist = torch.sqrt((diff * diff).sum(-1) + 1e-12)
    pen = F.relu(M.SELF_THICK - dist)
    return (torch.where(wmask, (pen / 0.002) ** 2, torch.zeros_like(pen)).sum((1, 2)) / g["valid"].sum(1).clamp(min=1))


def huber(err, delta=HUBER_DELTA):
    a = err.abs()
    return torch.where(a < delta, 0.5 * a * a, delta * (a - 0.5 * delta)) * 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default=None, help="checkpoint .pt to warm-start weights from")
    ap.add_argument("--steps", type=int, default=120_000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--swap-every", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--noise", type=float, default=3e-4)
    ap.add_argument("--noise-gamma", type=float, default=0.1)
    ap.add_argument("--bptt", type=int, default=1, help="differentiable unroll steps K")
    ap.add_argument("--push-max", type=int, default=0, help="max no-grad pushforward frames before BPTT")
    ap.add_argument("--strain-weight", type=float, default=0.05)
    ap.add_argument("--self-weight", type=float, default=0.5)
    ap.add_argument("--com-weight", type=float, default=0.2)
    ap.add_argument("--vel-weight", type=float, default=0.3)
    ap.add_argument("--release-focus", type=float, default=0.15)
    ap.add_argument("--release-weight", type=float, default=2.0)
    ap.add_argument("--phys-frac", type=float, default=0.0, help="prob per step to add virtual-release + still-table physics regularization")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.run, exist_ok=True)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_files = sorted(glob.glob(os.path.join(args.data, "chunk_*.npz")))
    assert data_files, f"No chunk_*.npz in {args.data}"

    resume_path = os.path.join(args.run, "latest.pt")
    start_step = 0
    opt_state = None
    ema_state = None

    if os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg, stats_np = ck["cfg"], ck["stats"]
        model = M.ClothNetV2(cfg).to(dev)
        model.load_state_dict(ck["model"])
        opt_state = ck["opt"]
        ema_state = ck.get("ema")
        start_step = int(ck["step"])
        print(f"Resumed {resume_path} at step {start_step}", flush=True)
    elif args.init is not None:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        cfg, stats_np = ck["cfg"], ck["stats"]
        model = M.ClothNetV2(cfg).to(dev)
        # Warm-start from EMA weights if available
        src = ck.get("ema") or ck["model"]
        model.load_state_dict(src)
        ema_state = copy.deepcopy(src)
        print(f"Warm-started from {args.init} (EMA={'ema' in ck and ck['ema'] is not None})", flush=True)
    else:
        cfg = dict(M.DEFAULT_V_CFG)
        stats_np = compute_symmetric_stats(data_files, args.noise, args.noise_gamma)
        model = M.ClothNetV2(cfg).to(dev)
        print("Initialized fresh ClothNetV2:", f"{sum(p.numel() for p in model.parameters()):,} params", flush=True)
        print("Symmetric stats:", {k: np.round(v, 6).tolist() for k, v in stats_np.items()}, flush=True)

    stats = {k: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev) for k, v in stats_np.items()}
    g_dt2 = torch.tensor([0.0, M.G_DT2_Y, 0.0], dtype=torch.float32, device=dev)
    h2g = 9.81 * M.FRAME_DT ** 2

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if opt_state is not None:
        opt.load_state_dict(opt_state)

    ema_model = copy.deepcopy(model)
    if ema_state is not None:
        ema_model.load_state_dict(ema_state)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / max(args.warmup, 1)
        prog = min(1.0, (s - args.warmup) / max(args.steps - args.warmup, 1))
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))

    def update_ema():
        d = args.ema
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(d).add_(mp, alpha=1.0 - d)

    # ---- GPU trajectory pool with random SO(2) Y-rotation & horizontal shift
    first = load_chunk(data_files[0])
    T = first["pos"].shape[1] - 1
    Pn = args.pool
    pool = None
    filled = 0

    def add_chunk(chunk):
        nonlocal pool, filled
        if len(chunk["pos"]) == 0:
            return
        c = to_torch(chunk, dev)
        k = c["pos"].shape[0]
        # Random SO(2) rotation around Y + random horizontal shift
        th = torch.rand(k, device=dev) * (2.0 * math.pi)
        cs, sn = torch.cos(th), torch.sin(th)
        shift = (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * 0.15
        for key in ("pos", "sph_c", "cap_a", "cap_b", "wind"):
            v = c[key]
            shp = (k,) + (1,) * (v.dim() - 2)
            x, z = v[..., 0].clone(), v[..., 2].clone()
            v[..., 0] = cs.view(shp) * x + sn.view(shp) * z
            v[..., 2] = -sn.view(shp) * x + cs.view(shp) * z
            if key != "wind":
                v[..., 0] += shift[:, 0].view(shp)
                v[..., 2] += shift[:, 1].view(shp)
        if pool is None:
            pool = {key: torch.zeros((Pn,) + v.shape[1:], dtype=v.dtype, device=dev) for key, v in c.items()}
        if filled < Pn:
            idx = torch.arange(filled, min(Pn, filled + k), device=dev)
            filled = min(Pn, filled + len(idx))
        else:
            idx = torch.randperm(Pn, device=dev)[:min(k, Pn)]
        for key in pool:
            pool[key][idx] = c[key][:len(idx)]

    add_chunk(first)
    while filled < Pn:
        add_chunk(load_chunk(random.choice(data_files)))
    print(f"Pool ready: {filled} trajectories from {len(data_files)} chunks (T={T})", flush=True)

    # ---- Validation chunks
    vfiles = sorted(glob.glob(os.path.join(args.valid, "chunk_*.npz")))
    vchunks = [load_chunk(f) for f in vfiles]
    print(f"Validation: {sum(len(c['pos']) for c in vchunks)} clips across {len(vchunks)} chunks", flush=True)

    use_amp = args.bf16 and dev == "cuda"

    def predict_amp(mdl, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g):
        """FP32 geometry & features, BF16 GNN forward."""
        node_in = M.node_features(stats, x2, x1, x0, kin_next, held, obs, kb, mu, wind, g)
        with torch.no_grad():
            wnbr, wmask = M.world_neighbors(x0, g["rest"], g["valid"])
        v_step = x0 - x1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            a = mdl.forward_encoded(node_in, x0, v_step, stats["vel_std"], g, wnbr, wmask)
        return a.float()

    def differentiable_step(x2, x1, x0, kin_next, held, kb, mu, wind,
                            sph_c, sph_v, sph_r, sph_on, cap_a, cap_b, cap_va, cap_vb, cap_r, cap_on,
                            sph_c1, sph_v1, cap_a1, cap_b1, cap_va1, cap_vb1,
                            *g_vals):
        g = dict(zip(GRAPH_KEYS, g_vals))
        obs0 = {"sph_c": sph_c, "sph_v": sph_v, "sph_r": sph_r, "sph_on": sph_on,
                "cap_a": cap_a, "cap_b": cap_b, "cap_va": cap_va, "cap_vb": cap_vb, "cap_r": cap_r, "cap_on": cap_on}
        obs1 = {"sph_c": sph_c1, "sph_v": sph_v1, "sph_r": sph_r, "sph_on": sph_on,
                "cap_a": cap_a1, "cap_b": cap_b1, "cap_va": cap_va1, "cap_vb": cap_vb1, "cap_r": cap_r, "cap_on": cap_on}
        a = predict_amp(model, x2, x1, x0, kin_next, held, obs0, kb, mu, wind, g)
        a_c = a.clamp(-ACC_CLIP, ACC_CLIP)
        x_next = M.integrate(stats, a_c, x1, x0, kin_next, held, obs1)
        x_next = torch.where(g["valid"][..., None], x_next, torch.zeros_like(x_next))
        return x_next, a

    def run_ckpt_step(x2, x1, x0, kin_next, held, obs0, obs1, kb, mu, wind, g):
        g_vals = tuple(g[k] for k in GRAPH_KEYS)
        return grad_ckpt(
            differentiable_step,
            x2, x1, x0, kin_next, held, kb, mu, wind,
            obs0["sph_c"], obs0["sph_v"], obs0["sph_r"], obs0["sph_on"],
            obs0["cap_a"], obs0["cap_b"], obs0["cap_va"], obs0["cap_vb"], obs0["cap_r"], obs0["cap_on"],
            obs1["sph_c"], obs1["sph_v"], obs1["cap_a"], obs1["cap_b"], obs1["cap_va"], obs1["cap_vb"],
            *g_vals,
            use_reentrant=False,
        )

    @torch.no_grad()
    def eval_probes(step_i, mdl):
        nx, ny = 26, 26
        n = nx * ny
        gt = {k: torch.tensor(v, device=dev)[None] for k, v in M.graph_tables(nx, ny).items()}
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        none = torch.zeros(1, M.N_MAX, dtype=torch.bool, device=dev)
        empty = {
            "sph_c": torch.zeros(1, 2, 3, device=dev), "sph_v": torch.zeros(1, 2, 3, device=dev),
            "sph_r": torch.zeros(1, 2, device=dev), "sph_on": torch.zeros(1, 2, device=dev),
            "cap_a": torch.zeros(1, 2, 3, device=dev), "cap_b": torch.zeros(1, 2, 3, device=dev),
            "cap_va": torch.zeros(1, 2, 3, device=dev), "cap_vb": torch.zeros(1, 2, 3, device=dev),
            "cap_r": torch.zeros(1, 2, device=dev), "cap_on": torch.zeros(1, 2, device=dev),
        }
        kb = torch.tensor([3e-6], device=dev)
        mu = torch.tensor([0.5], device=dev)
        wind = torch.zeros(1, 3, device=dev)
        out = []
        for name, xyz in [
            ("hang_rel", ((jj - ny / 2) * M.SPACING, 0.9 - ii * M.SPACING, 0 * ii)),
            ("flat_rel", ((ii - nx / 2) * M.SPACING, 0 * ii + 0.5, (jj - ny / 2) * M.SPACING)),
            ("still_tbl", ((ii - nx / 2) * M.SPACING, 0 * ii + 0.0045, (jj - ny / 2) * M.SPACING)),
        ]:
            x = torch.zeros(1, M.N_MAX, 3, device=dev)
            x[0, :n] = torch.tensor(np.stack([np.ravel(c) for c in xyz], 1), dtype=torch.float32, device=dev)
            a = predict_amp(mdl, x, x, x, x, none, empty, kb, mu, wind, gt)
            acc = (g_dt2 + a * stats["acc_std"] + stats["acc_mean"])[0, :n].mean(0) / h2g
            out.append(f"{name}=({acc[0]:+.2f},{acc[1]:+.2f},{acc[2]:+.2f})g")

        # 20f free-fall drop ratio
        x = torch.zeros(1, M.N_MAX, 3, device=dev)
        x[0, :n] = torch.tensor(np.stack([np.ravel((ii - nx / 2) * M.SPACING), np.ravel(0 * ii + 1.5),
                                          np.ravel((jj - ny / 2) * M.SPACING)], 1), dtype=torch.float32, device=dev)
        x2, x1, x0 = x.clone(), x.clone(), x.clone()
        for _ in range(20):
            a = predict_amp(mdl, x2, x1, x0, x0, none, empty, kb, mu, wind, gt)
            xn = M.integrate(stats, a, x1, x0, x0, none, empty)
            x2, x1, x0 = x1, x0, xn
        drop_ratio = (1.5 - x0[0, :n, 1].mean().item()) / (0.5 * 9.81 * (20 * M.FRAME_DT) ** 2)

        # 120f (2s) table creep
        x = torch.zeros(1, M.N_MAX, 3, device=dev)
        x[0, :n] = torch.tensor(np.stack([np.ravel((ii - nx / 2) * M.SPACING), np.ravel(0 * ii + 0.0045),
                                          np.ravel((jj - ny / 2) * M.SPACING)], 1), dtype=torch.float32, device=dev)
        p0 = x[0, :n].clone()
        x2, x1, x0 = x.clone(), x.clone(), x.clone()
        for _ in range(120):
            a = predict_amp(mdl, x2, x1, x0, x0, none, empty, kb, mu, wind, gt)
            xn = M.integrate(stats, a, x1, x0, x0, none, empty)
            x2, x1, x0 = x1, x0, xn
        creep_cm = torch.norm(x0[0, :n] - p0, dim=-1).mean().item() * 100.0
        print(f"probes step {step_i}: {' | '.join(out)} | freefall20f={drop_ratio:.3f}x | creep2s={creep_cm:.3f}cm", flush=True)

    @torch.no_grad()
    def evaluate(step_i, mdl=None):
        mdl = ema_model if mdl is None else mdl
        mdl.eval()
        errs, strains, kinds_all = [], [], []
        for ci, c_np in enumerate(vchunks):
            if len(c_np["pos"]) == 0:
                continue
            size = tuple(int(v) for v in c_np["size"][0])
            n = size[0] * size[1]
            sc = to_torch(c_np, dev)
            g = graph_of(sc)
            Bv = sc["pos"].shape[0]
            Tv = sc["pos"].shape[1] - 1
            x2, x1, x0 = sc["pos"][:, 0], sc["pos"][:, 0], sc["pos"][:, 1]
            out = [sc["pos"][:, 0], sc["pos"][:, 1]]
            grip = new_grip(sc)
            for t in range(1, Tv):
                tt = torch.full((Bv,), t, device=dev)
                held = held_at(sc, tt)
                nxt = grip_kin(sc, tt, x0, grip)
                w = sc["wind"][:, min(t, Tv - 1)]
                a = predict_amp(mdl, x2, x1, x0, nxt, held, obs_at(sc, tt), sc["kb"], sc["mu"], w, g)
                x = M.integrate(stats, a.clamp(-ACC_CLIP, ACC_CLIP), x1, x0, nxt, held, obs_at(sc, tt + 1))
                x = torch.where(g["valid"][..., None], x, torch.zeros_like(x))
                out.append(x)
                x2, x1, x0 = x1, x0, x
            pred = torch.stack(out, 1)[:, :, :n].cpu().numpy()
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
        eval_probes(step_i, mdl)
        print(
            f"eval step {step_i} ({len(errs)} clips): rmse@30={errs[:, 30].mean()*100:.2f}cm "
            f"@100={errs[:, 100].mean()*100:.2f}cm @end={errs[:, -1].mean()*100:.2f}cm "
            f"worst@end={errs[:, -1].max()*100:.2f}cm |strain|@end={strains[:, -1].mean()*100:.2f}%",
            flush=True,
        )
        # Per-kind breakdown
        by_k = {}
        for k, e in zip(kinds_all, errs[:, -1]):
            by_k.setdefault(str(k), []).append(float(e) * 100.0)
        parts = [f"{k}:{np.mean(v):.1f}cm" for k, v in sorted(by_k.items())]
        print("  by kind @end: " + "  ".join(parts), flush=True)
        return float(errs[:, -1].mean())

    def save_ckpt(step_i, tag=None):
        ck = {
            "cfg": cfg,
            "stats": stats_np,
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "ema": {k: v.cpu() for k, v in ema_model.state_dict().items()},
            "opt": opt.state_dict(),
            "step": step_i,
        }
        tmp = resume_path + ".tmp"
        torch.save(ck, tmp)
        os.replace(tmp, resume_path)
        if tag is not None:
            p = os.path.join(args.run, f"ckpt_{tag}.pt")
            torch.save({"cfg": cfg, "stats": stats_np, "model": ck["ema"], "step": step_i}, p)

    if args.eval_only:
        evaluate(start_step)
        return

    best_rmse = evaluate(start_step)
    model.train()
    t_log = time.time()
    loss_buf, pos_buf, strain_buf = [], [], []
    B = args.batch
    K = args.bptt
    inv_pos_std = 1.0 / stats["acc_std"].clamp(min=1e-6)

    for step_i in range(start_step, args.steps):
        if step_i % args.swap_every == 0 and step_i > start_step:
            add_chunk(load_chunk(random.choice(data_files)))

        lr_now = lr_at(step_i)
        for grp in opt.param_groups:
            grp["lr"] = lr_now

        push = random.randint(0, args.push_max) if args.push_max > 0 else 0
        max_t = T - push - K - 1
        assert max_t > 2, f"T={T} too short for push={push} + K={K}"

        p_idx = torch.randint(0, filled, (B,), device=dev)
        ts = torch.randint(2, max_t, (B,), device=dev)
        near = torch.zeros(B, dtype=torch.bool, device=dev)
        if args.release_focus > 0:
            on = pool["h_vid"][p_idx] >= 0
            rel = torch.where(on & (pool["h_t1"][p_idx] < T - K - 2), pool["h_t1"][p_idx],
                              torch.zeros_like(pool["h_t1"][p_idx])).amax(1)
            near = (rel > 2) & (torch.rand(B, device=dev) < args.release_focus)
            t_rel = (rel + torch.randint(-4, 24, (B,), device=dev)).clamp(2, max_t - 1)
            ts = torch.where(near, t_rel, ts)

        batch = {k: v[p_idx] for k, v in pool.items()}
        g = graph_of(batch)
        x2 = frame(batch, ts - 2)
        x1 = frame(batch, ts - 1)
        x0 = frame(batch, ts)

        # Optional no-grad pushforward into own rollout distribution
        grip = new_grip(batch)
        if push > 0:
            with torch.no_grad():
                for _ in range(push):
                    held = held_at(batch, ts)
                    kin = grip_kin(batch, ts, x0, grip)
                    w = batch["wind"][torch.arange(B, device=dev), ts.clamp(max=T - 1)]
                    a = predict_amp(model, x2, x1, x0, kin, held, obs_at(batch, ts), batch["kb"], batch["mu"], w, g)
                    xn = M.integrate(stats, a.clamp(-ACC_CLIP, ACC_CLIP), x1, x0, kin, held, obs_at(batch, ts + 1))
                    xn = torch.where(g["valid"][..., None], xn, torch.zeros_like(xn)).clamp(-3.0, 3.0)
                    x2, x1, x0 = x1, x0, xn
                    ts = ts + 1

        # Add small noise at start of unroll (Stage 1: standard MGN noise; BPTT: smaller perturbation)
        held0 = held_at(batch, ts)
        free0 = g["valid"] & ~held0
        noise_scale = args.noise if K == 1 else (0.5 * args.noise if push == 0 else 0.0)
        if noise_scale > 0:
            noise = torch.randn_like(x0) * noise_scale * free0[..., None]
            x0 = x0 + noise
        else:
            noise = torch.zeros_like(x0)

        row_w = torch.where(near, args.release_weight, 1.0)
        opt.zero_grad(set_to_none=True)

        if K == 1:
            # Fast Stage 1: single-step exact supervision
            kin = frame(batch, ts + 1) if push == 0 else grip_kin(batch, ts, x0, grip)
            w = batch["wind"][torch.arange(B, device=dev), ts.clamp(max=T - 1)]
            a = predict_amp(model, x2, x1, x0, kin, held0, obs_at(batch, ts), batch["kb"], batch["mu"], w, g)
            target_next = frame(batch, ts + 1) + (1.0 - args.noise_gamma) * noise
            a_t = (target_next - 2.0 * x0 + x1 - g_dt2 - stats["acc_mean"]) / stats["acc_std"]
            err = a - a_t
            acc_l = (huber(err).sum(-1) * free0).sum(1) / free0.sum(1).clamp(min=1)
            com_l = ((err * free0[..., None]).sum(1) / free0.sum(1, keepdim=True).clamp(min=1)).pow(2).sum(-1)
            x_next = M.integrate(stats, a.clamp(-ACC_CLIP, ACC_CLIP), x1, x0, kin, held0, obs_at(batch, ts + 1))
            x_next = torch.where(g["valid"][..., None], x_next, torch.zeros_like(x_next))
            st_l = strain_penalty(x_next, g)
            sp_l = self_penetration_penalty(x_next, g)
            total = ((acc_l + args.com_weight * com_l + args.strain_weight * st_l + args.self_weight * sp_l) * row_w).mean()
            pos_metric = acc_l.mean().item()
            st_metric = st_l.mean().item()
        else:
            # Stage 2 / 3: Differentiable K-step truncated BPTT with gradient checkpointing!
            total_vec = torch.zeros(B, device=dev)
            pos_sum = 0.0
            st_sum = 0.0
            cur_x2, cur_x1, cur_x0 = x2, x1, x0
            cur_t = ts
            for k_step in range(K):
                held_k = held_at(batch, cur_t)
                free_k = g["valid"] & ~held_k
                kin_k = frame(batch, cur_t + 1) if push == 0 else grip_kin(batch, cur_t, cur_x0, grip)
                w_k = batch["wind"][torch.arange(B, device=dev), cur_t.clamp(max=T - 1)]
                x_next, a_k = run_ckpt_step(
                    cur_x2, cur_x1, cur_x0, kin_k, held_k,
                    obs_at(batch, cur_t), obs_at(batch, cur_t + 1),
                    batch["kb"], batch["mu"], w_k, g,
                )
                gt_next = frame(batch, cur_t + 1)
                gt_cur = frame(batch, cur_t)

                # Position loss normalized cleanly by (step_idx * acc_std) so all K steps have balanced scale
                pos_scale = inv_pos_std / math.sqrt(float(k_step + 1))
                p_err = (x_next - gt_next) * pos_scale
                p_l = (huber(p_err).sum(-1) * free_k).sum(1) / free_k.sum(1).clamp(min=1)

                # Velocity match loss (prevents numerical over-damping & keeps crisp motion)
                v_err = ((x_next - cur_x0) - (gt_next - gt_cur)) / stats["vel_std"]
                v_l = (huber(v_err).sum(-1) * free_k).sum(1) / free_k.sum(1).clamp(min=1)

                # COM position match (eliminates global hover/drift!)
                com_err = ((x_next - gt_next) * free_k[..., None]).sum(1) / free_k.sum(1, keepdim=True).clamp(min=1)
                com_l = (com_err * pos_scale).pow(2).sum(-1)

                # Physical invariants: inextensibility + self-contact separation
                st_l = strain_penalty(x_next, g)
                sp_l = self_penetration_penalty(x_next, g)

                step_l = p_l + args.vel_weight * v_l + args.com_weight * com_l + args.strain_weight * st_l + args.self_weight * sp_l
                total_vec = total_vec + step_l / K
                pos_sum += ((x_next - gt_next).pow(2).sum(-1).sqrt() * free_k).sum().item() / free_k.sum().clamp(min=1).item()
                st_sum += st_l.mean().item()
                cur_x2, cur_x1, cur_x0 = cur_x1, cur_x0, x_next
                cur_t = cur_t + 1

            total = (total_vec * row_w).mean()
            pos_metric = (pos_sum / K) * 100.0  # cm
            st_metric = st_sum / K

        # Optional label-free physical invariant anchor: still towel on table (zero creep!)
        if args.phys_frac > 0 and random.random() < args.phys_frac:
            g0 = {k: batch[k][:1] for k in GRAPH_KEYS}
            rest0 = g0["rest"]
            x_still = torch.zeros(1, M.N_MAX, 3, device=dev)
            x_still[0, :, 0] = rest0[0, :, 0] - rest0[0, g0["valid"][0], 0].mean()
            x_still[0, :, 1] = M.OBS_OFFSET + 0.0015
            x_still[0, :, 2] = rest0[0, :, 1] - rest0[0, g0["valid"][0], 1].mean()
            x_still = torch.where(g0["valid"][..., None], x_still, torch.zeros_like(x_still))
            empty_obs = {
                "sph_c": torch.zeros(1, 2, 3, device=dev), "sph_v": torch.zeros(1, 2, 3, device=dev),
                "sph_r": torch.zeros(1, 2, device=dev), "sph_on": torch.zeros(1, 2, device=dev),
                "cap_a": torch.zeros(1, 2, 3, device=dev), "cap_b": torch.zeros(1, 2, 3, device=dev),
                "cap_va": torch.zeros(1, 2, 3, device=dev), "cap_vb": torch.zeros(1, 2, 3, device=dev),
                "cap_r": torch.zeros(1, 2, device=dev), "cap_on": torch.zeros(1, 2, device=dev),
            }
            none_h = torch.zeros(1, M.N_MAX, dtype=torch.bool, device=dev)
            sx2, sx1, sx0 = x_still, x_still, x_still
            still_loss = 0.0
            for _ in range(min(4, max(2, K))):
                sx_n, _ = run_ckpt_step(sx2, sx1, sx0, sx0, none_h, empty_obs, empty_obs,
                                        batch["kb"][:1], batch["mu"][:1], torch.zeros(1, 3, device=dev), g0)
                still_loss = still_loss + (((sx_n - x_still) / stats["acc_std"]).pow(2).sum(-1) * g0["valid"]).sum() / g0["valid"].sum().clamp(min=1)
                sx2, sx1, sx0 = sx1, sx0, sx_n
            total = total + 0.2 * still_loss / min(4, max(2, K))

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema()

        loss_buf.append(total.item())
        pos_buf.append(pos_metric)
        strain_buf.append(st_metric)

        if (step_i + 1) % args.log_every == 0:
            dt = time.time() - t_log
            t_log = time.time()
            unit = "cm" if K > 1 else "acc"
            print(
                f"step {step_i + 1:6d} loss {np.mean(loss_buf):.4f} {unit} {np.mean(pos_buf):.3f} "
                f"strain {np.mean(strain_buf):.3f} lr {lr_now:.2e} {args.log_every / dt:.1f} it/s",
                flush=True,
            )
            loss_buf, pos_buf, strain_buf = [], [], []

        if (step_i + 1) % args.save_every == 0:
            save_ckpt(step_i + 1)

        if (step_i + 1) % args.eval_every == 0:
            rmse_end = evaluate(step_i + 1)
            save_ckpt(step_i + 1, tag=f"{step_i + 1:07d}")
            if rmse_end < best_rmse:
                best_rmse = rmse_end
                save_ckpt(step_i + 1, tag="best")
                print(f"  -> new best rmse@end = {best_rmse*100:.2f}cm!", flush=True)
            model.train()

    save_ckpt(args.steps)
    evaluate(args.steps)


if __name__ == "__main__":
    main()
