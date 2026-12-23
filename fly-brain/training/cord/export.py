"""A trained cord -> the engine's file, and a reference run for tools/cord_parity.mjs.

    python export.py <run>/best.pt cord.npz <out dir> [the older cord.npz, if --init was used]     # writes cord.bin, cord.json (which page neuron each cell is), cord_ref.json
"""
import json
import sys
import numpy as np
import torch
from env import moments
from model import Cord, shuffled, shuffled_like

ckpt, data, out, *old = sys.argv[1:5]
c = torch.load(ckpt, map_location='cpu', weights_only=False)
J, pose = moments()
net = Cord(data, J, pose, (shuffled_like(old[0]) if old else shuffled) if c['args']['rewire'] else None, c['args']['seed'])
net.load_state_dict(c['net'], strict=False)
z = np.load(data)
with torch.no_grad():
    p = {k: v.numpy() for k, v in net.fixed().items()}
W = net.W
off, col = W.crow_indices().numpy(), W.col_indices().numpy()
row = np.repeat(np.arange(net.n), np.diff(off))
w = W.values().numpy() * p['gain'][row, 0] * p['out'][col, 0]
f, u = lambda x: np.asarray(x, np.float32).tobytes(), lambda x: np.asarray(x, np.uint32).tobytes()
rest = net.rest.detach().numpy().repeat(2, 0)
blob = b''.join([u([0x32445243, net.n, len(w), len(net.s_cell), len(net.mn), net.nm]), u(off), u(col), f(w), f(p['bias'][:, 0]), f(p['k'][:, 0]), f(net.is_walk), f(net.is_turn),
                 u(net.s_cell), u(net.s_from), f(net.tune.detach()), u(net.mn), u(net.mkey), f(p['force'][:, 0]), f(p['arms']), f(rest), u([len(net.s_groom)]), u(net.s_groom)])
open(f'{out}/cord.bin', 'wb').write(blob)
json.dump({'index': z['index'].tolist(), 'groom': z['index'][net.s_groom.numpy()].tolist(), 'eye_bristles': {s: z[f'eye_bristles_{s}'].tolist() for s in ('left', 'right')}, 'muscles': net.names, 'checkpoint': {k: v for k, v in c['rec'].items()}}, open(f'{out}/cord.json', 'w'), separators=(',', ':'))
rng = np.random.default_rng(0)
feel, cmd = rng.normal(0, 0.5, (40, 6, 10)).astype(np.float32), np.concatenate([rng.normal(1, 1, (40, 2)), rng.uniform(0, 1, (40, len(net.s_groom)))], 1).astype(np.float32)
with torch.no_grad():
    r, x = net.start(1)
    fx, U, S = net.fixed(), [], []
    for t in range(40):
        r, x = net.step(r, x, torch.tensor(feel[t:t + 1]), torch.tensor(cmd[t:t + 1]), fx)
        U.append(x.ravel().tolist())
        S.append(float(r.sum()))
json.dump({'feel': feel.tolist(), 'cmd': cmd.tolist(), 'u': U, 'rate_sum': S}, open(f'{out}/cord_ref.json', 'w'))
print(f'{len(blob) / 1e6:.1f} MB, {net.n} cells, {len(w)} connections')
