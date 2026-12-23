"""Many flies in parallel processes. Each step: leg commands in; what the legs feel and what the teacher would do out.

The cord gets no position, no heading and no balance sense: only its own legs' joints and loads (FEEL per leg) and the command.
"""
import json
import multiprocessing as mp
import os
import numpy as np
from teacher import Fly, Policy, load_model, DT
from recorded import Steps, Walk
import mujoco

LEGS = ['T1_left', 'T1_right', 'T2_left', 'T2_right', 'T3_left', 'T3_right']
JOINTS = ['coxa_abduct', 'coxa_twist', 'coxa', 'femur_twist', 'femur', 'tibia', 'tarsus']   # and the claw's adhesion: 8 outputs per leg
FEEL = JOINTS + ['tibia speed', 'load', 'touch']                                             # rad, 20 rad/s, dyn (the fly weighs 0.97), dyn
NF, NU = len(FEEL), 8
# Grooming: the firing (Hz) of the eight grooming neurons, in the cord's order, when the right eye's bristles fire at 0 to 60 Hz: measured in the page's
# brain model. The cord gets these eight rates / 60, low-passed with 50 ms as on the page. From about 25 Hz of touch the teacher sweeps the front legs.
TOUCH = [0, 10, 20, 30, 40, 50, 60]
RATES = np.array([[0] * 7, [0, 0, 0, 0, 0, 6, 14], [0] * 7, [0, 0, 1, 20, 34, 45, 53], [0, 0, 0, 0, 9, 20, 27], [0, 0, 11, 40, 57, 68, 77], [0] * 7, [0, 0, 8, 34, 55, 67, 77]]) / 60
NC = 2 + len(RATES)
GROOM = {k: np.array(v) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'groom.json'))).items()}      # groom.py
LEVEL, KEEP = float(os.environ.get('LEVEL', 1)), float(os.environ.get('KEEP', 1))       # posture: share of the body's tilt and sag that the standing legs push back; how much a wrong speed or turn changes what is asked of the step
STEADY = float(os.environ.get('STEADY', 0.9))        # the recorded step is for a fly on its feet: more tilted than this, flybody's policy says what to do
ANCHOR = 0.05        # per step: the teacher's path follows the body, so its advice is about how fast and which way, never about where


class Legs(Fly):
    def __init__(self, m):
        super().__init__(m, Policy())
        names = self.meta['action']
        self.out = np.array([[names.index(f'{j}_{l}') for j in JOINTS] + [names.index(f'adhere_claw_{l}')] for l in LEGS])
        k = [[self.meta['joints'].index(f'walker/{j}_{l}') for j in JOINTS] for l in LEGS]
        self.qa, self.va = self.jq[np.array(k)], self.jv[np.array(k)[:, 5]]
        self.touch, self.rates, self.since = 0.0, np.zeros(len(RATES)), 0
        self.recorded, self.walks = None, 0        # recorded.Walk: then real flies' steps are the teacher of the walk (targets.py)
        self.phase, self.stand = 0.0, None
        self.feet = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f'walker/claw_{l}') for l in LEGS])
        self.claws, self.dofs, self.going = self.feet[:2], self.jv[np.array(k)], np.zeros(2)
        self.root_v = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'walker/')]
        self.limits = np.stack([self.lo[self.out], self.hi[self.out]], -1)

    def feel(self):
        load = np.linalg.norm(self.buf[self.sens['force']].reshape(6, 3), axis=1)
        x = np.concatenate([self.d.qpos[self.qa], self.d.qvel[self.va][:, None] / 20, load[:, None], self.buf[self.sens['touch']][:, None]], 1)
        return np.clip(x, -4, 4)

    def smell_dust(self, rng=None):
        """one step of the grooming neurons' filtered rates"""
        want = np.array([np.interp(self.touch, TOUCH, r) for r in RATES])
        if rng is not None:             # single spikes, as in the brain model, and dust that is felt less and less (dust.js)
            want = (rng.random(len(want)) < want * 60 * DT) / (60 * DT)
            self.touch *= np.exp(-DT / 12)
        self.rates += (1 - np.exp(-DT / 0.05)) * (want - self.rates)
        return self.rates

    def groom(self):
        """The sweep: hind and middle legs lean the body back, the front legs go round their cycle. The phase follows the legs: it is pulled to the
        nearest point of the recorded cycle, so the teacher waits for legs that are late."""
        G, q = GROOM, self.d.qpos[self.qa]
        n = len(G['sweep'])
        if self.since == 0:
            self.stand = q.copy()
            self.phase = 0.0
        t = self.since * DT
        self.since += 1
        u = np.ones((6, NU))
        a, b = min(1, t / 0.15), np.clip((t - 0.1) / 0.12, 0, 1)
        u[2:, :7] = self.stand[2:] * (1 - a) + G['hold'] * a
        if b >= 1:
            near = (np.floor(self.phase * n).astype(int) + np.arange(-8, 9)) % n
            e = ((G['joints'][near][:, None] - q[None, :2]) ** 2).sum((1, 2)) + 0.002 * np.arange(-8, 9) ** 2
            self.phase = (self.phase + 0.08 * (np.argmin(e) - 8) / n + DT * float(G['hz'])) % 1
        i, w = int(self.phase * n) % n, self.phase * n % 1
        s = G['sweep'][i] * (1 - w) + G['sweep'][(i + 1) % n] * w
        u[:2, :7] = self.stand[:2] * (1 - b) + s * b
        u[:2, 7] = float(b == 0)
        return u

    def advice(self):
        if self.touch >= 25:
            self.set_ref_here()
            return self.groom()
        self.since = 0
        e = np.array([*self.d.qpos[self.f:self.f + 2], self.heading()]) - self.ref
        e[2] = np.arctan2(np.sin(e[2]), np.cos(e[2]))
        self.ref += ANCHOR * e
        policy = self.teach()[self.out]
        if self.recorded is None or self.speed == 0 or self.up() < STEADY:
            self.walks = 0
            return policy
        q = self.d.qpos[self.qa]
        h, v = self.heading(), self.d.qvel[self.root_v:self.root_v + 6]
        now = np.array([v[0] * np.cos(h) + v[1] * np.sin(h), v[5]])
        if self.walks == 0:
            self.recorded.begin(self.speed, self.yaw, q)
            self.going[:] = self.speed, self.yaw
        self.walks += 1
        self.going += (1 - np.exp(-DT / 0.15)) * (now - self.going)
        ask = np.array([self.speed, self.yaw]) * (1 + KEEP) - KEEP * self.going
        u = self.recorded.advice(max(0.3, ask[0]), ask[1], q)
        if LEVEL:
            u[:, :7] += self.level() * u[:, 7:]
        return u

    def level(self):
        """The posture reflex: [6, 7] joint changes that would put a tilted or sagging body back over its standing feet, at the height and pitch of the recordings"""
        d, W = self.d, self.recorded
        R, h, a = d.xmat[self.root].reshape(3, 3), self.heading(), W.pitch
        to = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        x = d.site_xpos[self.feet] - d.xpos[self.root]
        lift = np.array([0, 0, W.height - d.qpos[self.f + 2]])
        want = np.clip(LEVEL * ((x - lift) @ to - x @ R), -0.03, 0.03)
        out, J = np.zeros((6, 7)), np.zeros((3, self.m.nv))
        for k in range(6):
            mujoco.mj_jacSite(self.m, d, J, None, self.feet[k])
            A = R.T @ J[:, self.dofs[k]]
            out[k] = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(3), want[k])
        return np.clip(out, -0.6, 0.6)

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
    if opt.get('recorded'):
        steps = Steps(opt['recorded'])
        for f in flies:
            f.recorded = Walk(steps)
    life = np.zeros(len(idx), int)
    U, F, T, C, D, X = (arr[n] for n in ('u', 'feel', 'teach', 'cmd', 'done', 'info'))

    def command(f):
        if opt.get('fixed') is not None:
            return
        f.touch = rng.uniform(27, 60) if rng.random() < 0.3 else rng.uniform(0, 20) if rng.random() < 0.3 else 0.0
        f.speed = 0.0 if rng.random() < (0.7 if f.touch else 0.15) else rng.uniform(0.5, 3)
        f.yaw = 0.0 if f.speed == 0 or rng.random() < 0.3 else rng.uniform(-1, 1) * min(4, 2 * f.speed)

    def begin(j):
        f = flies[j]
        f.reset(0.05, rng)
        f.rates[:], f.since, f.walks = 0, 0, 0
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
            f.speed, f.yaw, f.touch = opt['fixed'][idx[j]]
        command(f)

    def write(j, done):
        i, f = idx[j], flies[j]
        T[i], F[i] = f.advice(), f.feel()
        C[i], D[i] = (f.speed, f.yaw, *f.smell_dust(None if opt.get('fixed') is not None else rng)), done
        R = f.d.xmat[f.root].reshape(3, 3)
        X[i] = (*f.d.qpos[f.f:f.f + 3], f.heading(), f.up(), *(((f.d.site_xpos[f.claws] - f.d.xpos[f.root]) @ R)[:, 2]))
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
    """u [n, 6, 8] in; feel [n, 6, 10], teach [n, 6, 8], cmd [n, 10] (cm/s, rad/s, the grooming neurons' rates / 60 Hz), done [n] (1 = new start, 2 = fell), info [n, 7] (x, y, z, heading, up, height of the front claws) out."""
    def __init__(self, n, workers, seed=0, **opt):
        self.n = n
        self.arr = {'u': shared((n, 6, NU)), 'feel': shared((n, 6, NF)), 'teach': shared((n, 6, NU)), 'cmd': shared((n, NC)), 'done': shared((n,)), 'info': shared((n, 7))}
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
