"""Does the cord make a rhythm of its own? The cord alone, no body, no feedback: a steady command in, the leg commands out.

    python numb.py <run>/last.pt cord.npz [the older cord.npz, if --init was used] [--json out.json]

With the sensors off the body cannot change what the cord does, so tools/gait.mjs with NUMB=1 shows one run of the cord on many bodies. Here the things that
can change it do: how the sensors are off (zero = every reading 0, as NUMB=1; mean = held at this cord's own mean while it walks; cut = the sensory cells are
silent; held = the sensory cells fire steadily at their mean rate while it walks), the speed, and the state the cord starts in. 4 s, measured over the last 2, so a rhythm that dies out does not count.
moves: size of the leg commands' swings (SD over time, coxa + femur + tibia, rad), as a share of the same cord's with its sensors on (mean of 1 to 3 cm/s).
rhythm: height of the second peak of the autocorrelation (1 = a perfect clock), at 2.5 to 30 Hz.
"""
import argparse
import json
import numpy as np
import torch
from env import Legs, moments
from model import Cord, rewiring
from teacher import load_model

SPEEDS, SEEDS, STEPS = [0.5, 1, 1.5, 2, 2.5, 3], 4, 2000
KEY = [2, 4, 5]        # coxa, femur, tibia


def load(ckpt, data, old=None):
    c = torch.load(ckpt, map_location='cpu', weights_only=False)       # our own file
    a = c['args']
    net = Cord(data, *moments(), rewiring(a['rewire'], old), a['seed'])
    net.load_state_dict(c['net'], strict=False)
    return net.eval(), c


def walk(net, speeds, steps=1000):
    """with the body: the leg commands and what the legs feel, [steps, speeds, ...], and the lowest uprightness"""
    m, f = load_model(), net.fixed()
    flies = [Legs(m) for _ in speeds]
    r, u = net.start(len(speeds))
    cmd = torch.zeros(len(speeds), 2 + len(net.s_groom))
    cmd[:, 0] = torch.tensor(speeds)
    U, F, low, went = [], [], np.ones(len(speeds)), np.zeros(len(speeds))
    rate = torch.zeros(net.n, len(speeds))
    for t in range(steps):
        x = np.stack([y.feel() for y in flies]).astype(np.float32)
        r, u = net.step(r, u, torch.tensor(x), cmd, f)
        for k, y in enumerate(flies):
            p = y.d.qpos[y.f:y.f + 2].copy()
            y.act(u[k].numpy())
            low[k] = min(low[k], y.up())
            went[k] += np.linalg.norm(y.d.qpos[y.f:y.f + 2] - p) if t >= 200 else 0
        U.append(u.numpy().copy())
        F.append(x)
        rate += r / (steps - 300) if t >= 300 else 0
    return np.array(U), np.array(F), low, went / (0.002 * (steps - 200)), rate


def alone(net, how, feel, rate, speeds, seeds):
    """without the body: [steps, speeds, seeds, 6, 8]"""
    B = len(speeds) * seeds
    f, (r, u) = net.fixed(), net.start(B)
    g = torch.Generator().manual_seed(1)
    start = torch.rand(net.n, seeds, generator=g) * torch.linspace(0, 1, seeds)      # the first start is the silent cord
    r = start.repeat(1, len(speeds))
    cmd = torch.zeros(B, 2 + len(net.s_groom))
    cmd[:, 0] = torch.tensor(speeds).repeat_interleave(seeds)
    x = torch.zeros(B, 6, 10) if how != 'mean' else torch.tensor(feel).repeat_interleave(seeds, 0)
    cells, hold = torch.unique(net.s_cell), rate.repeat_interleave(seeds, 1)
    U = []
    for _ in range(STEPS):
        if how in ('cut', 'held'):
            r = r.clone()
            r[cells] = hold[cells] if how == 'held' else 0
        r, u = net.step(r, u, x, cmd, f)
        U.append(u.numpy().copy())
    return np.array(U).reshape(STEPS, len(speeds), seeds, 6, 8)


def rhythm(x):
    """x [time, signals] -> how much it repeats itself, and at which rate"""
    x = x - x.mean(0)
    if (x ** 2).mean() < 1e-6:
        return 0.0, 0.0
    n = len(x)
    F = np.fft.rfft(x, 2 * n, axis=0)
    ac = np.fft.irfft((np.abs(F) ** 2).sum(1))[:n] / np.arange(n, 0, -1)
    ac = ac / ac[0]
    dip = int(np.argmax(ac < 0.5))       # past the first peak
    lo, hi = max(dip, 17), 200
    if dip == 0 or lo >= hi:
        return 0.0, 0.0
    top = [k for k in range(lo, hi) if ac[k] >= ac[k - 1] and ac[k] > ac[k + 1]]
    if not top or max(ac[j] for j in top) <= 0:
        return 0.0, 0.0
    k = next(k for k in top if ac[k] >= 0.9 * max(ac[j] for j in top))       # the period itself, not two or three of them
    return float(ac[k]), 500 / k


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--json')
    a = p.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        net, c = load(*a.files)
        U, F, low, went, rate = walk(net, SPEEDS)
        swings = lambda x: float(np.sqrt(x[..., KEY].var(0).mean()))
        out = {'files': a.files, 'it': c['it'], 'rewire': c['args']['rewire'], 'seed': c['args']['seed'], 'speeds': SPEEDS, 'went': went.tolist(), 'low': low.tolist(),
               'on': [dict(zip(('rhythm', 'hz'), rhythm(U[300:, i][..., KEY].reshape(700, -1))), sd=swings(U[300:, i])) for i in range(len(SPEEDS))]}
        print(f"{a.files[0]} it {c['it']} {'SCRAMBLED' if c['args']['rewire'] else 'real'}")
        print('  sensors on   ' + '  '.join(f"{s:g}: {w:.1f} cm/s sd {o['sd']:.2f} r {o['rhythm']:.2f} {o['hz']:.0f} Hz" for s, w, o in zip(SPEEDS, went, out['on'])))
        for how in ('zero', 'mean', 'held', 'cut'):
            X = alone(net, how, F[300:].mean(0), rate, SPEEDS, SEEDS)[1000:]
            out[how] = []
            full = np.mean([o['sd'] for o in out['on'][1:]])
            for i, s in enumerate(SPEEDS):
                R = [rhythm(X[:, i, k][..., KEY].reshape(1000, -1)) for k in range(SEEDS)]
                out[how].append({'moves': [swings(X[:, i, k]) / full for k in range(SEEDS)], 'rhythm': [r for r, _ in R], 'hz': [h for _, h in R]})
            print(f'  {how:12s} ' + '  '.join(f"{s:g}: " + '/'.join(f'{100 * v:.0f}' for v in o['moves']) + f"% r {np.mean(o['rhythm']):.2f} {np.mean(o['hz']):.0f} Hz" for s, o in zip(SPEEDS, out[how])))
    if a.json:
        json.dump(out, open(a.json, 'w'))
