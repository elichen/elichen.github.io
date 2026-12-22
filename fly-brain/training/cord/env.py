"""Many flies in parallel processes. Each step: leg commands in; what the legs feel and what the teacher would do out.

The cord gets no position, no heading and no balance sense: only its own legs' joints and loads (FEEL per leg) and the command.
"""
import multiprocessing as mp
import numpy as np
from teacher import Fly, Policy, load_model, DT
import mujoco

LEGS = ['T1_left', 'T1_right', 'T2_left', 'T2_right', 'T3_left', 'T3_right']
JOINTS = ['coxa_abduct', 'coxa_twist', 'coxa', 'femur_twist', 'femur', 'tibia', 'tarsus']   # and the claw's adhesion: 8 outputs per leg
FEEL = JOINTS + ['tibia speed', 'load', 'touch']                                             # rad, 20 rad/s, dyn (the fly weighs 0.97), dyn
NF, NU = len(FEEL), 8
ANCHOR = 0.05        # per step: the teacher's path follows the body, so its advice is about how fast and which way, never about where


class Legs(Fly):
    def __init__(self, m):
        super().__init__(m, Policy())
        names = self.meta['action']
        self.out = np.array([[names.index(f'{j}_{l}') for j in JOINTS] + [names.index(f'adhere_claw_{l}')] for l in LEGS])
        k = [[self.meta['joints'].index(f'walker/{j}_{l}') for j in JOINTS] for l in LEGS]
        self.qa, self.va = self.jq[np.array(k)], self.jv[np.array(k)[:, 5]]
        self.limits = np.stack([self.lo[self.out], self.hi[self.out]], -1)

    def feel(self):
        load = np.linalg.norm(self.buf[self.sens['force']].reshape(6, 3), axis=1)
        x = np.concatenate([self.d.qpos[self.qa], self.d.qvel[self.va][:, None] / 20, load[:, None], self.buf[self.sens['touch']][:, None]], 1)
        return np.clip(x, -4, 4)

    def advice(self):
        e = np.array([*self.d.qpos[self.f:self.f + 2], self.heading()]) - self.ref
        e[2] = np.arctan2(np.sin(e[2]), np.cos(e[2]))
        self.ref += ANCHOR * e
        return self.teach()[self.out]

    def act(self, u):
        c = np.zeros(59)
        c[self.out] = np.clip(u, self.limits[..., 0], self.limits[..., 1])
        self.step(c)


def shared(shape):
    return np.frombuffer(mp.RawArray('f', int(np.prod(shape))), dtype=np.float32).reshape(shape)


def worker(k, idx, arr, pipe, seed, opt):
    rng = np.random.default_rng([seed, k])
    m = load_model()
    flies = [Legs(m) for _ in idx]
    life = np.zeros(len(idx), int)
    U, F, T, C, D, X = (arr[n] for n in ('u', 'feel', 'teach', 'cmd', 'done', 'info'))

    def command(f):
        if opt.get('fixed') is not None:
            return
        f.speed = 0.0 if rng.random() < 0.15 else rng.uniform(0.5, 3)
        f.yaw = 0.0 if f.speed == 0 or rng.random() < 0.3 else rng.uniform(-1, 1) * min(4, 2 * f.speed)

    def begin(j):
        f = flies[j]
        f.reset(0.05, rng)
        f.d.qpos[f.f + 2] += 0.01
        if opt.get('rough') and rng.random() < opt['rough']:      # as after a landing or a fall: dropped, tilted, legs anywhere
            q, ax = f.d.qpos, rng.normal(size=3) * [1, 1, 0]
            t = rng.uniform(0, 0.6)
            q[f.jq] += rng.normal(0, 0.3, len(f.jq)) * np.array(['T1' in n or 'T2' in n or 'T3' in n for n in f.meta['joints']])
            q[f.f + 2] += rng.uniform(0, 0.05)
            q[f.f + 3:f.f + 7] = np.r_[np.cos(t / 2), np.sin(t / 2) * ax / np.linalg.norm(ax)]
            f.d.qvel[:3] = rng.normal(0, 2, 3)
            mujoco.mj_forward(f.m, f.d)
        life[j] = rng.integers(300, 1500)
        if opt.get('fixed') is not None:
            f.speed, f.yaw = opt['fixed'][idx[j]]
        command(f)

    def write(j, done):
        i, f = idx[j], flies[j]
        T[i], F[i] = f.advice(), f.feel()
        C[i], D[i] = (f.speed, f.yaw), done
        X[i] = (*f.d.qpos[f.f:f.f + 3], f.heading(), f.up())
    for j in range(len(idx)):
        begin(j)
        write(j, 1)
    pipe.send(0)
    while True:
        msg = pipe.recv()
        if msg is None:
            return
        if msg == 'reset':
            for j in range(len(idx)):
                begin(j)
                write(j, 1)
            pipe.send(0)
            continue
        for j, i in enumerate(idx):
            f = flies[j]
            f.act(U[i])
            life[j] -= 1
            if opt.get('fixed') is None:
                if rng.random() < 1 / 400:
                    command(f)
                if opt.get('push') and rng.random() < 1 / 300:
                    f.d.qvel[:3] += rng.normal(0, opt['push'], 3) * [1, 1, 0.3]
            fell = f.up() < 0.6 or not np.isfinite(f.d.qpos).all() or f.d.qpos[f.f + 2] < 0.04
            if opt.get('fixed') is None and (fell or life[j] <= 0):
                begin(j)
                write(j, 2 if fell else 1)
            else:
                write(j, 2 if fell else 0)
        pipe.send(0)


class Flies:
    """u [n, 6, 8] in; feel [n, 6, 10], teach [n, 6, 8], cmd [n, 2] (cm/s, rad/s), done [n] (1 = new start, 2 = fell), info [n, 5] (x, y, z, heading, up) out."""
    def __init__(self, n, workers, seed=0, **opt):
        self.n = n
        self.arr = {'u': shared((n, 6, NU)), 'feel': shared((n, 6, NF)), 'teach': shared((n, 6, NU)), 'cmd': shared((n, 2)), 'done': shared((n,)), 'info': shared((n, 5))}
        self.pipes, self.procs = [], []
        ctx = mp.get_context('fork')
        for k, idx in enumerate(np.array_split(np.arange(n), workers)):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(k, idx, self.arr, b, seed, opt), daemon=True)
            p.start()
            self.pipes.append(a)
            self.procs.append(p)
        for p in self.pipes:
            p.recv()

    def step(self, u):
        self.arr['u'][:] = u
        for p in self.pipes:
            p.send(1)
        for p in self.pipes:
            p.recv()

    def close(self):
        for p in self.pipes:
            p.send(None)


def moments():
    """How each coxa joint moves the foot (thorax frame: forward, out, up) from the teacher's mean walking pose: [3 segments, 3 joints, 3]."""
    f = Legs(load_model())
    u = np.zeros((6, 8))
    acc = []
    for k in range(600):
        u += (1 - np.exp(-0.2)) * (f.advice() - u)
        f.act(u)
        if k > 100:
            acc.append(f.d.qpos[f.qa].copy())
    q = np.mean(acc, 0)
    q = (q[::2] + q[1::2]) / 2                 # the two sides' mean
    f.reset()
    f.d.qpos[f.qa[::2]] = q
    J = np.zeros((3, 3, 3))
    for s in range(3):
        site = mujoco.mj_name2id(f.m, mujoco.mjtObj.mjOBJ_SITE, f'walker/claw_T{s + 1}_left')
        for j in range(3):
            v = []
            for h in (-0.01, 0.01):
                f.d.qpos[f.qa[2 * s, j]] = q[s, j] + h
                mujoco.mj_forward(f.m, f.d)
                v.append((f.d.site_xpos[site] - f.d.xpos[f.root]) @ f.d.xmat[f.root].reshape(3, 3))
            f.d.qpos[f.qa[2 * s, j]] = q[s, j]
            J[s, j] = (v[1] - v[0]) / 0.02
    return J, q
