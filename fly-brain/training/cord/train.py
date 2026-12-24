"""Fit the cord's unknown numbers so that its motor neurons make the legs do what flybody's walking policy would do.

    python train.py --data cord.npz --out runs/a [--iters 1200] [--rewire] [--load runs/a/last.pt]

DAgger: the cord moves the body (at first helped by the teacher, --help iterations), and at every state it gets into, the teacher says
what it would do there. The loss compares muscle-filtered commands (10 ms), so the teacher's 2 ms chatter does not count.
Gradients run back through `--T` steps of the cord (2 ms each). The body is not differentiated.
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from env import Flies, moments, DT
from model import Cord, MUSCLE_KEEP, rewiring

p = argparse.ArgumentParser()
p.add_argument('--data', default='cord.npz')
p.add_argument('--out', required=True)
p.add_argument('--minutes', type=float, default=1e9, help='stop early')
p.add_argument('--n', type=int, default=64)
p.add_argument('--T', type=int, default=64)
p.add_argument('--workers', type=int, default=os.cpu_count())
p.add_argument('--lr', type=float, default=3e-3)
p.add_argument('--help_iters', type=int, default=600)
p.add_argument('--replay', type=int, default=2)
p.add_argument('--push', type=float, default=0, help='cm/s, random shoves')
p.add_argument('--rough', type=float, default=0, help='share of starts that are dropped, tilted, legs anywhere')
p.add_argument('--recorded', help='walk.npz of targets.py: real flies walk before the cord, in place of the policy')
p.add_argument('--since', type=int, default=0, help='a run that goes on with a new teacher: help and learning rate count from this iteration')
p.add_argument('--rates', type=float, default=1e-3)
p.add_argument('--rewire', nargs='?', const='all', choices=['all', 'near'], help='controls: model.py, shuffled and shuffled_near')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--load')
p.add_argument('--init', nargs=2, help='another checkpoint and its cord.npz: cells and cell types that are also here start from its numbers')
p.add_argument('--stop', type=int, default=10 ** 9, help='end here, before the last iteration (colab.sh: then on with finer physics)')
p.add_argument('--iters', type=int, default=1200, help='the whole run; --load continues inside it')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
FIXED = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (2, 2, 0), (2, -2, 0), (1.5, 3, 0), (1.5, -3, 0), (0, 0, 35), (0, 0, 55)] * 4      # cm/s, rad/s, Hz of touch on the eye
envs = Flies(a.n, a.workers, a.seed, push=a.push, rough=a.rough, recorded=a.recorded)            # processes fork before CUDA starts
evals = Flies(len(FIXED), min(a.workers, 8), a.seed + 1, fixed=FIXED)
J, pose = moments()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(a.seed)
net = Cord(a.data, J, pose, rewiring(a.rewire, a.init and a.init[1]), a.seed).to(dev)
opt = torch.optim.Adam([{'params': [net.across, net.rest, net.force], 'lr': a.lr}, {'params': [net.gain, net.bias, net.tau, net.strength, net.tune, net.sbias], 'lr': a.lr}])
state = {'it': 0, 'var': torch.full((3, 8), 0.05, device=dev)}
if a.init and not a.load:
    c, old, new = torch.load(a.init[0], map_location=dev, weights_only=False), np.load(a.init[1]), np.load(a.data)
    at = {i: k for k, i in enumerate(old['id'])}
    pairs = np.array([(k, at[i]) for k, i in enumerate(new['id']) if i in at])
    P = dict(net.named_parameters())
    with torch.no_grad():
        for n in ('gain', 'bias', 'tau', 'strength'):
            P[n][new['group'][pairs[:, 0]]] = c['net'][n][old['group'][pairs[:, 1]]]
        P['sbias'][pairs[:, 0]] = c['net']['sbias'][pairs[:, 1]]
        for n in ('tune', 'force', 'across', 'rest'):      # sensors and motor neurons are the same cells in the same order
            assert P[n].shape == c['net'][n].shape
            P[n].copy_(c['net'][n])
if a.load:
    c = torch.load(a.load, map_location=dev, weights_only=False)      # our own file
    net.load_state_dict(c['net'], strict=False)
    if 'opt' in c:
        opt.load_state_dict(c['opt'])
        state = {'it': c['it'], 'var': c['var'].to(dev)}
print(f'{net.n} neurons, {net.W.values().numel()} connections (fixed), {sum(q.numel() for q in net.parameters())} fitted numbers, {f"REWIRED ({a.rewire})" if a.rewire else "real wiring"}, {dev}', flush=True)
gpu = lambda x: torch.as_tensor(np.array(x), device=dev)


def loss_of(U, L, mask, R):
    w = 1 / (state['var'].clamp_min(0.03 ** 2)).repeat_interleave(2, 0)
    e = (U - L) ** 2 * w
    return (e.clamp(max=25) * mask[..., None, None]).mean() + a.rates * R


def unroll(r, u, feel, cmd, done):
    """[T, B, ...] recorded inputs -> commands"""
    f = net.fixed()
    U, R = [], 0
    r0, u0 = net.start(r.shape[1])
    for t in range(feel.shape[0]):
        r, u = r * (1 - done[t]), torch.where(done[t][:, None, None] > 0, u0, u)
        r, u = net.step(r, u, feel[t], cmd[t], f)
        U.append(u)
        R = R + (r ** 2).mean()
    return torch.stack(U), R / feel.shape[0]


def update(b):
    U, R = unroll(*(b[k] for k in ('r', 'u', 'feel', 'cmd', 'done')))
    loss = loss_of(U, b['label'], b['mask'], R)
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if torch.isfinite(gn):
        opt.step()
    return float(loss.detach()), float(gn)


@torch.no_grad()
def evaluate(steps=1000):
    """The cord alone on 32 flies, 2 s: who stays up, how fast they go, how much they turn"""
    B = evals.n
    r, u = net.start(B)
    f = net.fixed()
    # new start: the workers begin again only when asked, so evaluation flies are told to with a NaN-free reset
    for q in evals.pipes:
        q.send('reset')
    for q in evals.pipes:
        q.recv()
    alive, path, turn = np.ones(B, bool), np.zeros(B), np.zeros(B)
    last = evals.arr['info'].copy()
    up_steps = np.zeros(B)
    claws = []
    for t in range(steps):
        r, u = net.step(r, u, gpu(evals.arr['feel']), gpu(evals.arr['cmd']), f)
        evals.step(u.cpu().numpy())
        X = evals.arr['info'].copy()
        alive &= evals.arr['done'] != 2
        up_steps += alive
        claws.append(X[:, 5:7])
        if t >= 200:
            path += np.hypot(X[:, 0] - last[:, 0], X[:, 1] - last[:, 1]) * alive
            dh = X[:, 3] - last[:, 3]
            turn += np.arctan2(np.sin(dh), np.cos(dh)) * alive
        last = X
    s = max(1, steps - 200) * DT
    h = np.array(claws)[200:]                     # [t, B, 2] height of the front claws: how far they go and how often
    mid = (h.max(0) + h.min(0)) / 2
    return alive, path / s, turn / s, up_steps * DT, np.ptp(h, axis=0).mean(-1), ((h[1:] > mid) & (h[:-1] <= mid)).sum(0).mean(-1) / s


r, u = net.start(a.n)
tu = u.clone()                         # the teacher's command through the same muscle filter
store, log, t0, best = [], open(os.path.join(a.out, 'log.jsonl'), 'a'), time.time(), -1
rec = c.get('rec', {}) if a.load else {}
fell, first = 0, state['it']
while (time.time() - t0) / 60 < a.minutes and state['it'] < min(a.iters, a.stop):
    it = state['it']
    beta = max(0.0, 1 - (it - a.since) / a.help_iters)
    mix = gpu(np.random.default_rng([a.seed, it]).uniform(0, 1, a.n).astype(np.float32) < beta).float()[:, None, None]      # these flies are the teacher's this time
    b = {k: [] for k in ('feel', 'cmd', 'done', 'label', 'mask')}
    b['r'], b['u'] = r.clone(), u.clone()
    tm = time.time()
    with torch.no_grad():
        f = net.fixed()
        r0, u0 = net.start(a.n)
        for t in range(a.T):
            x = {k: gpu(envs.arr[k]) for k in ('feel', 'cmd', 'done', 'teach')}
            new = (x['done'] > 0).float()
            fell += int((x['done'] == 2).sum())
            r, u, tu = r * (1 - new), torch.where(new[:, None, None] > 0, u0, u), torch.where(new[:, None, None] > 0, u0, tu)
            r, u = net.step(r, u, x['feel'], x['cmd'], f)
            tu = MUSCLE_KEEP * tu + (1 - MUSCLE_KEEP) * x['teach']
            for k, v in (('feel', x['feel']), ('cmd', x['cmd']), ('done', new), ('label', tu.clone()), ('mask', torch.ones(a.n, device=dev))):
                b[k].append(v)
            envs.step((mix * tu + (1 - mix) * u).cpu().numpy())
    sim = time.time() - tm
    for k in ('feel', 'cmd', 'done', 'label', 'mask'):
        b[k] = torch.stack(b[k])
    v = b['label'].reshape(-1, 3, 2, 8).var((0, 2))
    state['var'] = 0.98 * state['var'] + 0.02 * v if it else v
    lr = a.lr * min(1, (it + 1) / 50, (it + 1 - first) / 10) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1, (it - a.since) / (a.iters - a.since)))))
    for g in opt.param_groups:
        g['lr'] = lr
    loss, gn = update(b)
    store.append({k: v.half() if v.is_floating_point() else v for k, v in b.items()})
    if len(store) > 60:
        store.pop(int(np.random.randint(0, 30)))
    for _ in range(a.replay):
        o = store[np.random.randint(len(store))]
        update({k: v.float() for k, v in o.items()})
    state['it'] += 1
    if it % 5 == 0:
        print(f'it {it} loss {loss:.3f} grad {gn:.2f} teacher moves {beta:.2f} falls {fell} rate {float(r.mean()):.3f} sim {sim:.2f}s total {time.time() - tm:.2f}s  {(time.time() - t0) / 60:.1f} min', flush=True)
        fell = 0
    if it % 25 == 24:
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'it': it + 1, 'var': state['var'], 'rec': rec, 'args': vars(a)}, os.path.join(a.out, 'tmp.pt'))
        os.replace(os.path.join(a.out, 'tmp.pt'), os.path.join(a.out, 'last.pt'))      # never half written
    if it % 100 == 99:
        alive, sp, tr, life, reach, beat = evaluate()
        want, go = np.array(FIXED), alive & (np.array(FIXED)[:, 2] == 0)
        gr = ~(np.array(FIXED)[:, 2] == 0)
        rec = dict(it=it + 1, minutes=(time.time() - t0) / 60, loss=loss, alive=float(alive.mean()), life=float(life.mean()), speed_err=float(np.abs(sp - want[:, 0])[go].mean()) if go.any() else None, turn_err=float(np.abs(tr - want[:, 1])[go].mean()) if go.any() else None, sweep_cm=float(reach[gr].mean()), sweep_hz=float(beat[gr].mean()))
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print('EVAL', json.dumps(rec), ' '.join(f'({w[0]:g},{w[1]:g}):{alive[i::10].sum()}/4 {sp[i::10].mean():.1f} {tr[i::10].mean():+.1f}' + (f' sweeps {reach[i::10].mean():.3f} cm {beat[i::10].mean():.1f} Hz' if w[2] else '') for i, w in enumerate(FIXED[:10])), flush=True)
        c = {'net': net.state_dict(), 'opt': opt.state_dict(), 'it': it + 1, 'var': state['var'], 'rec': rec, 'args': vars(a)}
        score = rec['life'] - 0.2 * ((rec['speed_err'] or 0) + (rec['turn_err'] or 0)) - 0.1 * abs(rec['sweep_hz'] - 5)
        if score > best:
            best = score
            torch.save(c, os.path.join(a.out, 'best.pt'))
envs.close()
evals.close()
