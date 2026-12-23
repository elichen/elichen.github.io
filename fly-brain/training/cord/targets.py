"""The recorded step (steps.py) gives the angles of the legs. The muscles need targets a little beyond them, or the legs lag and slip. This learns those targets:
play the step, measure how far each joint is off at each point of the step, move the target by that much, again (iterative learning).

    python targets.py steps.json walk.npz [workers]       # ~3 min: every speed and turn that the cord is trained on

No policy, no path, no balance: the body walks because the legs do what the legs of real flies do. A left turn is a right turn in the mirror.
"""
import json
import multiprocessing as mp
import sys
import time
import numpy as np
from recorded import Steps, Walk
from steps import MIRROR
from teacher import load_model, DT, MUSCLE

ROUNDS, LEAD, SECONDS = 40, float(sys.argv[4]) if len(sys.argv) > 4 else 12, 1.5          # LEAD: a leg answers this many ms after its target, most of it the muscle


def one(a):
    from env import Legs
    path, v, w = a
    S = Steps(path)
    f, T, N, L = Legs(load_model()), Walk(S, 0, 0), S.n, np.arange(6)

    def run(du, seed):
        f.reset(0.02, np.random.default_rng(seed))
        T.phase, T.key = 0.25 * seed, None
        E, C, X, up, m = np.zeros((6, N, 7)), np.zeros((6, N)), [], 1, None
        for k in range(int(SECONDS / DT)):
            T.look(v, w)
            x = T.points(T.phase - T.lag)
            i, c = np.floor(x).astype(int) % N, x % 1
            u = np.ones((6, 8))
            u[:, :7] = T.pose(T.phase) + min(1, k * DT / 0.1) * (du[L, i] * (1 - c[:, None]) + du[L, (i + 1) % N] * c[:, None])
            u[:, 7] = (T.phase - T.lag) % 1 > T.share
            want = T.pose(T.phase)
            m = u if m is None else MUSCLE * m + (1 - MUSCLE) * u
            f.act(m)
            T.phase = (T.phase + DT / T.period) % 1
            up = min(up, f.up())
            X.append((*f.d.qpos[f.f:f.f + 2], f.heading()))
            if k * DT > 0.3:
                np.add.at(E, (L, i), want - f.d.qpos[f.qa])
                np.add.at(C, (L, i), 1)
        X = np.array(X)[150:]
        go = np.linalg.norm(np.diff(X[::20, :2], axis=0), axis=1).sum() / ((len(X) - 1) // 20 * 20 * DT)
        h = np.unwrap(X[:, 2])
        return E / np.maximum(C, 1)[..., None], go, (h[-1] - h[0]) / (len(X) * DT), up
    du, best = np.zeros((6, N, 7)), None
    ker = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    ker /= ker.sum()
    T.look(v, w)
    now = np.where(np.arange(N) < S.swing_points, np.arange(N) / S.swing_points * T.share, T.share + (np.arange(N) - S.swing_points) / (N - S.swing_points) * (1 - T.share))
    later = T.points(now + LEAD / 1000 / T.period)          # swing and stance have points of different length

    def lead(E):
        i, c = np.floor(later).astype(int) % N, (later % 1)[None, :, None]
        return E[:, i] * (1 - c) + E[:, (i + 1) % N] * c
    for r in range(ROUNDS):
        R = [run(du, s) for s in (1, 2)]
        E = np.mean([x[0] for x in R], 0)
        go, turn, up = np.mean([x[1] for x in R]), np.mean([x[2] for x in R]), min(x[3] for x in R)
        bad = np.abs(E).mean() * 20 + abs(go - v) / 1 + abs(turn - w) / 4 + 10 * max(0, 0.93 - up)
        if best is None or bad < best[0]:
            best = bad, du.copy(), go, turn, up, np.abs(E).mean(), r
        if w == 0:
            E = (E + E[MIRROR]) / 2
        D = lead(E)
        D = sum(c * np.roll(D, s, 1) for c, s in zip(ker, range(-4, 5)))
        du = np.clip(du + (1 if r < 10 else 0.4) * D, -1.2, 1.2)
    print(f'{v} cm/s {w:+} rad/s: went {best[2]:.2f}, turned {best[3]:+.2f}, least upright {best[4]:.2f}, joints off {best[5]:.3f} rad (round {best[6]})', flush=True)
    return v, w, best[1], best[2], best[3], best[4]


if __name__ == '__main__':
    path, out, k = sys.argv[1], sys.argv[2], int((sys.argv[3:] + ['8'])[0])
    d, S, t = json.load(open(path)), Steps(path), time.time()
    V, W = d['speeds'], d['yaws']
    todo = [(path, v, w) for v in V for w in W if 0 <= w <= max(2, 2 * v)]
    with mp.get_context('spawn').Pool(k) as p:
        R = {(v, w): r for v, w, *r in p.imap_unordered(one, todo[::-1])}
    du, went, turned, up = np.zeros((len(V), len(W), 6, S.n, 7)), *(np.full((len(V), len(W)), np.nan) for _ in range(3))
    for i, v in enumerate(V):
        for j, w in enumerate(W):
            near = min((x for x in R if x[0] == v), key=lambda x: abs(x[1] - abs(w)))
            D, g, tr, u = R[near]
            du[i, j] = D[MIRROR] if w < 0 else D
            if near[1] == abs(w):
                went[i, j], turned[i, j], up[i, j] = g, np.copysign(tr, w) if w else tr, u
    np.savez_compressed(out, du=du, went=went, turned=turned, up=up, steps=json.dumps(d))
    print(f'{len(todo)} walks, {time.time() - t:.0f} s')
