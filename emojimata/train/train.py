"""Train a moving-cell version of Growing Emoji. Targets are used for scoring only.

One 16-channel cell rides on each vehicle. The first three channels drive the
velocity servo, the fourth is life and twelve are recurrent scratch space.
See also ../cells.js, the independent browser implementation.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

C, WIDTH, K = 16, 128, 24
RADIO, SPEED, DT = 3.25, 2.6, 0.096
SURFACES = ("sphere", "torus", "heart", "cube")
SHAPES = (*SURFACES, "poop")


def length(x):
    return x.square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()


def distance(p, shape):
    """Signed surface loss in metres. No drone is assigned a destination."""
    x, y, z = p.split(1, -1)
    if shape == "sphere":
        return length(p) - 3.85
    if shape == "torus":
        return ((length(p[..., :2]) - 3.18).square() + z.square() + 1e-7).sqrt() - 1.32
    if shape == "cube":
        q = p.abs() - 2.52
        return length(q.relu()) + q.amax(-1, keepdim=True).clamp(max=0) - 0.38
    if shape == "heart":
        # Two tapered, round lobes with a common tip. Find the closest ball
        # along the line of centres, accounting for its growing radius.
        x, z = x.abs(), z + 4.80
        d2, k = 2.03**2 + 5.46**2, 2.18
        along = (2.03 * x + 5.46 * z) / d2
        perp = (x * x + y * y + z * z - d2 * along.square()).clamp_min(1e-7).sqrt()
        t = (along + k * perp / math.sqrt(d2 * (d2 - k * k))).clamp(0.0, 1.0)
        return ((x - 2.03 * t).square() + y * y + (z - 5.46 * t).square() + 1e-7).sqrt() - (
            0.19 + k * t
        )
    raise ValueError(shape)


def limit(x, max_length=1.0):
    return x * (max_length / length(x).clamp_min(max_length))


class Cells(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4 * C, WIDTH)
        self.fc2 = nn.Linear(WIDTH, C)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, state, gradient):
        obs = torch.cat((state, gradient.flatten(-2)), -1)
        return self.fc2(self.fc1(obs).relu())


def warmup(model, a, device, opt):
    """Bootstrap life and a short-range response to the life gradient.

    This initialization doesn't see a shape. The swarm runs in closed loop
    in the next stage, with gradients through every message and movement.
    """
    n = a.batch * a.count
    for it in range(a.warm):
        gradient = torch.randn((n, 3, C), device=device) * 0.045
        crowd = torch.randn((n, 3), device=device) * (torch.rand((n, 1), device=device) ** 2 * 0.6)
        gradient[:, :, 3] = crowd
        vstar = limit(-0.5 * crowd)
        state = torch.randn((n, C), device=device) * 0.05
        state = state * (torch.rand((n, 1), device=device) < 0.5)
        loss = 0.0
        for _ in range(5):
            state = state + model(state, gradient)
            loss = loss + (
                (state[:, :3] - vstar).square().sum(-1).mean()
                + 0.4 * (state[:, 3] - 1.0).square().mean()
                + 0.05 * (state[:, 4:] - 1.0).square().mean()
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it == 0 or (it + 1) % 250 == 0 or it + 1 == a.warm:
            print(f"{a.shape} warm {it + 1} local loss {loss.item() / 5:.5f}", flush=True)


def graph(p):
    """Finite-radius nearest neighbours. Edges are recomputed every tick."""
    b, n, _ = p.shape
    q = p.square().sum(2, keepdim=True)
    d2 = q + q.transpose(1, 2) - 2 * torch.bmm(p, p.transpose(1, 2))
    j = d2.detach().topk(K + 1, dim=2, largest=False).indices[:, :, 1:]
    j = j + (torch.arange(b, device=p.device) * n)[:, None, None]
    r = p.reshape(-1, 3).index_select(0, j.flatten()).reshape(b, n, K, 3) - p.unsqueeze(2)
    d2 = r.square().sum(-1)
    live_link = d2 < RADIO**2
    kernel = (-d2 / 1.45).exp() * live_link / (d2 + 0.10)
    return j, r, d2, live_link, kernel


def neighbors(s, j):
    return s.flatten(0, 1).index_select(0, j.flatten()).reshape(*j.shape, s.shape[2])


def update(model, p, s, fire=None):
    j, r, d2, link, kernel = graph(p)
    sj = neighbors(s, j)
    pre = (s[:, :, 3] > 0.1) | ((sj[..., 3] > 0.1) & link).any(-1)
    # Irregular analogue of separable Sobel: three odd directional moments
    # using the actual distance/bearing to the neighboring drone.
    b, n, _ = p.shape
    g = torch.bmm(
        (r * kernel.unsqueeze(-1)).reshape(-1, K, 3).transpose(1, 2), sj.reshape(-1, K, C)
    ).reshape(b, n, 3, C)
    far = ((-d2 / 6).exp() - math.exp(-(RADIO**2) / 6)).relu() * 0.2
    h = torch.bmm(
        (r * far.unsqueeze(-1)).reshape(-1, K, 3).transpose(1, 2), sj.reshape(-1, K, C)
    ).reshape(b, n, 3, C)
    g = torch.cat((g[..., :8], h[..., 8:]), -1)
    delta = model(s, g)
    if fire is None:
        fire = torch.rand_like(s[:, :, 3]) < 0.5
    updated = s + delta * fire.unsqueeze(-1)
    post = (updated[:, :, 3] > 0.1) | ((neighbors(updated[:, :, 3:4], j).squeeze(-1) > 0.1) & link).any(
        -1
    )
    s = updated.clamp(-4.0, 4.0) * (pre & post).unsqueeze(-1)
    return s, pre, d2, delta


def flight(p, v, acc, s, refine):
    """Differentiable surrogate for the browser's 250 Hz quadcopters."""
    cmd = limit(s[..., :3]) * SPEED
    if not refine:
        v = v + limit((cmd - v) * 4.2, 5.4) * DT
        return p + v * DT, v, acc
    # The quad must tilt before it can accelerate horizontally. Approximate
    # the response to a step in desired velocity measured in flight.js.
    demand = limit((cmd[..., :2] - v[..., :2]) * 3.65, 6.3)
    tilt = 0.26 * acc + 0.74 * demand
    horizontal = v[..., :2] + DT * (0.85 * acc + 0.15 * tilt)
    vertical = v[..., 2:] + DT * ((cmd[..., 2:] - v[..., 2:]) * 3.45).clamp(-5.0, 6.0)
    next_v = torch.cat((horizontal, vertical), -1)
    return p + 0.5 * DT * (v + next_v), next_v, tilt


@torch.no_grad()
def starts(a, device):
    """Sample other formations to train midair changes. Never used at inference."""
    # Farthest-point subsampling is just for well-spaced initial conditions.
    banks = []
    for shape in SURFACES:
        if shape == a.shape:
            continue
        q = (torch.rand((280000, 3), device=device) - 0.5) * 10
        points = q[distance(q, shape).abs().squeeze(-1) < 0.055]
        points = points[: (len(points) // 6) * 6].reshape(6, -1, 3)
        rows = torch.arange(len(points), device=device)
        cloud = []
        candidate = points[:, 0]
        closest = torch.full(points.shape[:2], float("inf"), device=device)
        for _ in range(a.count):
            cloud.append(candidate)
            closest = torch.minimum(closest, (points - candidate[:, None]).square().sum(2))
            candidate = points[rows, closest.argmax(dim=1)]
        banks.append(torch.stack(cloud, dim=1))
    return torch.cat(banks)


def fresh(a, device, bank):
    # Random points in a slightly jittered, randomly oriented launch volume.
    b, n = a.batch, a.count
    m = math.ceil((1.6 * n) ** (1 / 3))
    x = torch.arange(m, device=device, dtype=torch.float32) - 0.5 * (m - 1)
    lattice = torch.cartesian_prod(x, x, x)
    j = torch.rand((b, m**3), device=device).topk(n, dim=1).indices
    p = lattice[j] + (torch.rand((b, n, 3), device=device) - 0.5) * 0.46
    p = p * (1.0 + 0.25 * torch.rand((b, 1, 1), device=device))
    angle = torch.rand((b, 1), device=device) * math.tau
    if bank is not None:
        launch = torch.rand((b, 1, 1), device=device) < 0.55
        frame = bank[torch.randint(len(bank), (b,), device=device)]
        shuffle = torch.rand((b, n), device=device).argsort(1)
        frame = frame.gather(1, shuffle[..., None].expand(-1, -1, 3))
        p = torch.where(launch, p, frame + 0.07 * torch.randn_like(p))
        angle = torch.where(launch[:, :, 0], angle, 0.05 * (angle - math.pi))
    c, s = angle.cos(), angle.sin()
    x, y, z = p.unbind(-1)
    p = torch.stack((x * c - y * s, x * s + y * c, z), -1)
    state = torch.zeros((b, n, C), device=device)
    state[:, 0, 3:] = 1.0
    return p, torch.zeros_like(p), state, torch.zeros_like(p[..., :2])


def emoji_target(device, colored):
    from emoji_target import sculpture

    samples = torch.tensor(sculpture(), device=device)
    p, white = samples[None, :, :3].contiguous(), samples[None, :, 3]
    curl = (p[..., 2] > 3.7).float()
    # Extra weight keeps the small details from getting lost in the average.
    if colored:
        return torch.cat((p, 0.65 * white.unsqueeze(-1)), -1), 1 + 4 * white + 2.5 * curl
    return p, 1 + 2 * white + 1.5 * curl


def emoji_loss(local, state, target, colored):
    """Bidirectional Chamfer loss. Any drone may fill any part of the emoji."""
    goal, weight = target
    if colored:
        # One of the existing memory channels doubles as an LED signal.
        local = torch.cat((local, 0.65 * (state[..., 7:8] - 1)), -1)
    with torch.no_grad():
        d2 = (
            local.square().sum(-1, True)
            + goal.square().sum(-1).unsqueeze(1)
            - 2 * (local @ goal.transpose(1, 2))
        )
        j = d2.argmin(2)
        k = d2.argmin(1)
    d = length(local - goal[0, j]).squeeze(-1)
    nearest = local.gather(1, k[..., None].expand(-1, -1, local.size(-1)))
    gap = length(nearest - goal).squeeze(-1)
    # Encourage a distributed estimate of relative position in memory.
    # No position or target is added to the rule's inputs.
    estimate = (state[..., 4:7] - 1 - 0.24 * local[..., :3].detach()).square().sum(-1)
    if colored:
        error = 0.33 * d.square() + 0.5 * d + (0.36 * gap.square() + 0.38 * gap) * weight
        return d, error + 0.075 * estimate
    error = 0.45 * d.square() + 0.28 * d + (0.5 * gap.square() + 0.22 * gap) * weight
    return d, error + 0.12 * estimate


def expression(local, state, goal):
    """Sharpen the eyes and grin at the end of training."""
    # Soft occupancy of each facial light and the negative space in each eye.
    lamp = (12 * (state[..., 7] - 1.5)).sigmoid()
    face = goal[:, -22:, :3]
    delta = local.unsqueeze(2) - face.unsqueeze(1)
    ds = delta[..., 0].square() + 0.35 * delta[..., 1].square() + delta[..., 2].square()
    near = (-ds / 0.205).exp()
    count = (near * lamp.unsqueeze(-1)).sum(1)
    density = ((count - 1.13).square()).mean(-1, True)
    # Holes and the upward curved grin matter more than exact depth.
    # Undo the target centering in emoji_target.py for the line equations.
    x = (local[..., 0] + 0.02630208).abs()
    z = local[..., 2] - 0.07240439
    radius = (((x - 1.31) * 0.82 / 0.797).square() + (z - 0.31).square() + 1e-6).sqrt()
    eye = (radius - 0.82).square()
    edge = x.clamp(max=1.52)
    smile = (z + 1.98 - 0.35 * edge.square()).square() / (1 + 0.49 * edge.square()) + (
        x - edge
    ).square()
    contour = (torch.minimum(eye, smile) + 0.001).sqrt().clamp(max=0.9)
    return 3.7 * lamp * contour + 0.21 * density + 0.00085 * (lamp.sum(-1, True) - 22).square()


def rollout(model, a, p, v, s, acc, target):
    total = 0.0
    for tick in range(a.steps):
        s, pre, d2, delta = update(model, p, s)
        p, v, acc = flight(p, v, acc, s, a.refine)
        alive = (s[..., 3] > 0.1).float()
        alpha = (s[..., 3] - 1.0).square() * pre
        # Train persistence and suppress oscillation on every step.
        total = (
            total
            + (
                2 * alpha.mean()
                + 0.02 * (s[..., 4:] - 1.0).square().mean()
                + 0.003 * delta.square().mean()
            )
            / a.steps
        )
        if a.refine:
            total = total + 0.022 * delta[..., :3].square().mean() / a.steps
        if (a.steps - tick - 1) % 4 == 0:
            local = p - p.mean(1, keepdim=True)
            pressure = 0.12
            if target is not None:
                d, err = emoji_loss(local, s, target, a.refine)
                if a.expression:
                    err = err + expression(local, s, target[0])
                pressure = 0.06 if a.refine else 0.068
            else:
                d = distance(local, a.shape).squeeze(-1)
                err = 0.4 * d.square() + 0.45 * d.abs()
            density = (-d2 / 0.68).exp().sum(-1)
            close = (0.72 - (d2 + 1e-6).sqrt()).relu().square().sum(-1)
            speed = v.square().sum(-1)
            cost = (
                err
                + 0.5 * (s[..., 3] - 1).square()
                + pressure * density
                + 2.0 * close
                + 0.045 * speed
                + 0.2 * v.mean(1).square().sum(-1, keepdim=True)
            )
            if a.refine:
                motion, drift = (0.085, 1.3) if target is not None else (0.04, 0.85)
                cost = cost + motion * speed + drift * v.mean(1).square().sum(-1, keepdim=True)
            total = total + cost.mean() * (4.0 / a.steps)
    metrics = torch.stack(
        (total.detach(), d.abs().mean(), alive.mean(), d2.amin(-1).sqrt().mean(), speed.mean().sqrt())
    )
    return total, (p, v, s, acc), metrics.detach()


def perturb(a, bank, p, v, s, acc):
    """Truncated BPTT pool. Restart some worlds, erase and kick a patch in others."""
    b = a.batch
    start = fresh(a, p.device, bank)
    rnd = torch.rand((b, 1, 1), device=p.device)
    restart, damage = (0.068, 0.18) if a.refine and a.shape == "poop" else (0.10, 0.24)
    if a.expression:
        restart, damage = 0.042, 0.145
    fresh_world = rnd < restart
    patch = (rnd >= restart) & (rnd < damage)
    center = p[torch.arange(b, device=p.device), torch.randint(a.count, (b,), device=p.device)][:, None]
    hit = (length(p - center) < (1.0 + torch.rand_like(rnd) * 2.7)) & patch
    v = v + hit * torch.randn_like(center) * 1.5
    s = s * ~hit
    return tuple(torch.where(fresh_world, new, old) for new, old in zip(start, (p, v, s, acc)))


def export(model, a, it, log):
    directory = Path(a.out)
    directory.mkdir(parents=True, exist_ok=True)
    header = {
        "shape": a.shape,
        "steps": it,
        "warm": a.warm,
        "seed": a.seed,
        "width": WIDTH,
        "channels": C,
        "neighbors": K,
        "range": RADIO,
        "refine": a.refine,
        "expression": a.expression,
        "lr": a.lr,
        "speed": SPEED,
        "dt": DT,
        "count": a.count,
        "unroll": a.steps,
        "batch": a.batch,
    }
    blob = b"".join(t.detach().cpu().numpy().astype("<f4").tobytes() for t in model.parameters())
    base = directory / a.shape
    base.with_suffix(".json").write_text(json.dumps(header, indent=2) + "\n")
    base.with_suffix(".tmp").write_bytes(blob)
    os.replace(base.with_suffix(".tmp"), base.with_suffix(".bin"))
    base.with_suffix(".log").write_text("\n".join(log) + "\n")
    torch.save(model.state_dict(), base.with_suffix(".pt"))


def train(a):
    t0 = time.perf_counter()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
    model = Cells().to(device)
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=device, weights_only=True))
    print("Training", a, device, torch.__version__, flush=True)
    log = []
    warmup(model, a, device, torch.optim.Adam(model.parameters(), lr=0.003))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    bank = starts(a, device) if a.refine else None
    pool = fresh(a, device, bank)
    target = emoji_target(device, a.refine) if a.shape == "poop" else None
    export(model, a, 0, log)

    def train_step():
        opt.zero_grad(set_to_none=True)
        loss, result, metrics = rollout(model, a, *pool, target)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.65)
        with torch.no_grad():
            for dest, src in zip(pool, perturb(a, bank, *result)):
                dest.copy_(src)
        return metrics

    # Capture the long, static sequence of graph kernels once on CUDA.
    graph_replay = None
    avg = torch.zeros(5, device=device)
    for it in range(1, a.iters + 1):
        if it == 5 and device == "cuda" and not a.eager:
            graph_replay = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_replay):
                metrics = train_step()
        if graph_replay:
            graph_replay.replay()
        else:
            metrics = train_step()
        opt.param_groups[0]["lr"] = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * it / a.iters)))
        opt.step()
        avg.add_(metrics)
        if it % a.print_every == 0 or it == a.iters or it == 1:
            n = 1 if it == 1 else (it % a.print_every or a.print_every) - int(it <= a.print_every)
            loss, err, live, space, speed = (avg / n).tolist()
            avg.zero_()
            msg = (
                f"{a.shape} {it} loss {loss:.5f} | MAE {err:.3f} m, live {live:.3f}, "
                f"nearest {space:.3f} m, rms speed {speed:.3f} m/s, {time.perf_counter() - t0:.1f} s"
            )
            print(msg, flush=True)
            log.append(msg)
            if not math.isfinite(loss):
                raise FloatingPointError(msg)
        if it % 500 == 0 or it == a.iters:
            export(model, a, it, log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=SHAPES, default="sphere")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--warm", type=int, default=450)
    parser.add_argument("--batch", type=int, default=9)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--iters", type=int, default=4600)
    parser.add_argument("--lr", type=float, default=0.00085)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--load")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--refine", action="store_true", help="Train on midair changes and attitude lag"
    )
    parser.add_argument(
        "--expression", action="store_true", help="Finish the emoji with a contour and coverage loss"
    )
    args = parser.parse_args()
    if args.expression and (args.shape != "poop" or not args.refine):
        parser.error("--expression needs --shape poop --refine")
    if args.count <= K or args.steps < 4 or args.steps % 4:
        parser.error("Use more than 24 drones and a positive multiple of four steps")
    if min(args.batch, args.iters, args.print_every) < 1 or args.warm < 0 or args.lr <= 0:
        parser.error("Use positive training settings and a nonnegative warm-up length")
    if args.shape == "poop" and args.count != 192:
        parser.error("The emoji training cloud has 192 samples")
    train(args)
