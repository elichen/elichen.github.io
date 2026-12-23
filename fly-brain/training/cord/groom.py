"""The teacher's cleaning movement (groom.json): one cycle of the front legs that takes dust off the eyes, the same for both legs, half of it
mirrored. It is ours, not a recording: 5 sweeps a second (flies: 5-7, Ravbar et al. 2021), found by search in the physics.
    python groom.py                       # score the sweep in groom.json
    python groom.py <minutes> <out.json>  # search on from it (cross-entropy method on 10 postures of 7 joints)
The score asks for dust removed (a grain goes when a foot part comes within 0.06 mm), foot travel, a smooth path and an upright body, and
punishes feet far from the head: without that the best sweeps waved the legs over the head. The very first path came from postures that put a
foot on the eye, joined by the shortest way through them.
"""
import json
import multiprocessing as mp
import sys
import time
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from env import DT, GROOM, LEGS, NU, Legs, load_model

HZ, N, KEYS = float(GROOM['hz']), len(GROOM['sweep']), 10
f = Legs(load_model())
m, d = f.m, f.d
f.speed = 0
for _ in range(int(0.6 / DT)):
    f.act(f.advice())
stand = d.qpos[f.qa].copy()[:, :7]
lo, hi = f.limits[0, :7, 0], f.limits[0, :7, 1]
eyes, hull = m.geom('walker/head_red').id, m.geom('walker/head_collision').id
mesh = m.geom_dataid[eyes]
v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
w = v @ d.geom_xmat[eyes].reshape(3, 3).T + d.geom_xpos[eyes]
v = v[np.linalg.norm(((w - d.geom_xpos[hull]) @ d.geom_xmat[hull].reshape(3, 3)) / m.geom_size[hull], axis=1) > 1]        # the outside of the eyes
dust = v[np.random.default_rng(3).permutation(len(v))[:500]]
foot = np.array([m.body(f'walker/{x}_{leg}').id for leg in LEGS[:2] for x in ('tarsus', 'tarsus2', 'tarsus3', 'tarsus4', 'claw')])


def command(sweep, t):
    """every leg's joint targets, t seconds after the lean"""
    a, p = min(1, t / 0.1), max(0, t - 0.1) * HZ % 1 * N
    u = np.ones((6, NU))
    u[2:, :7] = GROOM['hold']
    u[:2, :7] = stand[:2] * (1 - a) + a * (sweep[int(p) % N] * (1 - p % 1) + sweep[(int(p) + 1) % N] * (p % 1))
    return u


for k in range(130):        # lean back on the other four legs
    a = min(1, k * DT / 0.15)
    u = np.ones((6, NU))
    u[:2, :7], u[2:, :7] = stand[:2], stand[2:] * (1 - a) + a * GROOM['hold']
    f.act(u)
start = d.qpos.copy(), d.qvel.copy(), d.act.copy()


def wave(x):
    k = x.reshape(KEYS, 7)
    return np.clip(CubicSpline(np.arange(KEYS + 1) / KEYS, np.vstack([k, k[:1]]), bc_type='periodic')(np.arange(N) / N), lo, hi)


def run(sweep, cycles, watch):
    d.qpos[:], d.qvel[:], d.act[:] = start
    mujoco.mj_forward(m, d)
    for k in range(int((0.1 + cycles / HZ) / DT)):
        f.act(command(sweep, k * DT))
        watch(k)


def measure(sweep, cycles=3):
    near, low, stray, path = np.full(len(dust), 1.0), [1.0], [], []

    def watch(k):
        low[0] = min(low[0], f.up())
        x, R = d.xpos[foot], d.xmat[f.root].reshape(3, 3)
        if k % 2 == 0:
            g, s = dust @ d.geom_xmat[eyes].reshape(3, 3).T + d.geom_xpos[eyes], x.reshape(2, 5, 3)
            points = np.concatenate([s.reshape(-1, 3), ((s[:, 1:] + s[:, :-1]) / 2).reshape(-1, 3)])
            near[:] = np.minimum(near, np.linalg.norm(g[:, None] - points[None], axis=2).min(1))
        if k * DT > 0.1 + 1 / HZ:
            c = (x - d.geom_xpos[hull]) @ R
            c[:, 1] *= np.repeat([1, -1], 5)
            out = [c[:, 2] - 0.036, c[:, 1] - 0.055, -c[:, 1], c[:, 0] - 0.055, -0.085 - c[:, 2]]
            stray.append(sum(np.maximum(0, o) for o in out).mean())
            path.append((x[[3, 8]] - d.xpos[f.root]) @ R[:, 2])
    run(sweep, cycles, watch)
    return dict(cleaned=(near < 0.006).mean(), near=np.exp(-(near / 0.009) ** 2).mean(), travel=np.ptp(path, axis=0).mean(), upright=low[0], stray=np.mean(stray))


def score(x):
    k, r = x.reshape(KEYS, 7), measure(wave(x))
    rough = ((np.roll(k, -1, 0) - 2 * k + np.roll(k, 1, 0)) ** 2).mean()
    return r['cleaned'] + r['near'] + 10 * min(r['travel'], 0.06) - 0.25 * rough - 3 * max(0, 0.97 - r['upright']) - 60 * r['stray']


def record(sweep, cycles=8):
    """the joints that the legs really reach, by phase: the teacher follows these"""
    total, count = np.zeros((N, 2, 7)), np.zeros(N)

    def watch(k):
        if k * DT > 0.1 + 2 / HZ:
            i = int(round(((k * DT - 0.1) * HZ + DT * HZ) % 1 * N)) % N
            total[i] += d.qpos[f.qa[:2, :7]]
            count[i] += 1
    run(sweep, cycles, watch)
    return (total / count[:, None, None]).mean(1)


if __name__ == '__main__':
    show = lambda s: {k: round(float(x), 3) for k, x in measure(s, 6).items()}
    print('groom.json:', show(GROOM['sweep']))
    if len(sys.argv) > 2:
        mu = np.array([GROOM['sweep'][int(i * N / KEYS)] for i in range(KEYS)]).ravel()
        sd, rng, end, best = np.full(mu.size, 0.15), np.random.default_rng(1), time.time() + 60 * float(sys.argv[1]), (-9, mu)
        with mp.get_context('fork').Pool(mp.cpu_count() - 3) as pool:
            while time.time() < end:
                x = np.clip(mu + sd * rng.standard_normal((66, mu.size)), np.tile(lo, KEYS), np.tile(hi, KEYS))
                x[0] = mu
                r = np.array(pool.map(score, x, chunksize=3))
                top = np.argsort(-r)[:12]
                best = max(best, (r[top[0]], x[top[0]].copy()), key=lambda b: b[0])
                mu, sd = 0.4 * mu + 0.6 * x[top].mean(0), np.maximum(0.03, 0.5 * sd + 0.5 * x[top].std(0))
        s = wave(best[1])
        print('found:', show(s))
        json.dump(dict(hz=HZ, hold=GROOM['hold'].tolist(), sweep=s.round(4).tolist(), joints=record(s).round(4).tolist()), open(sys.argv[2], 'w'))
