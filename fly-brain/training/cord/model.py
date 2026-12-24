"""The nerve cord: BANC's wiring, fixed, with the numbers a wiring diagram does not have.

Fixed: which neuron connects to which, how many synapses, excitatory or inhibitory, which sensor each sensory neuron is, which muscle
each motor neuron pulls, and which way that muscle pulls. Fitted, one value per cell type and segment (the two sides share them): how
strongly a cell answers its input (gain), its resting drive (bias), its time constant, the strength of its synapses. Also each
sensor's tuning to its own joint or load, and each motor neuron's force. No neuron gets anything that the wiring does not give it.

    tau dr/dt = -r + f(gain * (sum of count * sign * strength * r) / (all kept input synapses) + bias + sensor + command),  f(x) = tanh(softplus)
"""
import numpy as np
import torch
from torch import nn
from env import JOINTS, FEEL

DT = 0.002
MUSCLE_KEEP = float(np.exp(-0.2))        # muscles low-pass their motor neurons with 10 ms
COXA = {'tergopleural_promotor_muscle': (1, 0, 0), 'sternal_anterior_rotator_muscle': (1, 0, 0), 'sternal_posterior_rotator_muscle': (-1, 0, 0),
        'pleural_remotor_and_abductor_muscle': (-0.7071, 0.7071, 0), 'sternal_adductor_muscle': (0, -1, 0)}      # where the foot goes: forward, out, up (Azevedo et al. 2024)
HINGE = {'tergotrochanter_extensor_muscle': ('femur', 1), 'sternotrochanter_extensor_muscle': ('femur', 1), 'trochanter_extensor_muscle': ('femur', 1),
         'trochanter_flexor_muscle': ('femur', -1), 'accessory_trochanter_flexor_muscle': ('femur', -1), 'tibia_extensor_muscle': ('tibia', 1),
         'tibia_flexor_muscle': ('tibia', -1), 'accessory_tibia_flexor_muscle': ('tibia', -1), 'tarsus_levator_muscle': ('tarsus', 1), 'tarsus_depressor_muscle': ('tarsus', -1),
         'long_tendon_muscle': ('claw', 1)}
REDUCTOR = 'femur_reductor_muscle'       # its action is not known: it turns the femur here, in a fitted direction
SENSES = {'claw': ['tibia'], 'hook': ['tibia speed'], 'club': ['|tibia speed|'], 'hairplate': ['coxa_abduct', 'coxa_twist', 'coxa', 'femur'], 'campaniform': ['load', 'touch'], 'touch': ['touch']}


class Wire(torch.autograd.Function):
    """x [n, batch] -> W x, with W sparse and fixed"""
    @staticmethod
    def forward(ctx, x, W, Wt):
        ctx.Wt = Wt
        return W @ x

    @staticmethod
    def backward(ctx, g):
        return ctx.Wt @ g, None, None


class Cord(nn.Module):
    def __init__(self, path, J, pose, rewire=None, seed=0):
        super().__init__()
        z = np.load(path)
        self.n = n = len(z['index'])
        row, col, cnt, sign = z['row'].copy(), z['col'].copy(), z['count'].astype(np.float64), z['sign']
        if rewire is not None:
            col = rewire(z, np.random.default_rng(seed))
        w = cnt * sign[col]
        w = w / np.maximum(1, np.bincount(row, cnt, n))[row]
        i = torch.tensor(np.stack([row, col]).astype(np.int64))
        v = torch.tensor(w, dtype=torch.float32)
        torch.sparse.check_sparse_tensor_invariants.disable()
        W = torch.sparse_coo_tensor(i, v, (n, n)).coalesce()
        self.register_buffer('W', W.to_sparse_csr(), persistent=False)
        self.register_buffer('Wt', W.t().coalesce().to_sparse_csr(), persistent=False)
        g = torch.tensor(z['group'].astype(np.int64))
        self.register_buffer('g', g)
        G = int(g.max()) + 1
        rng = torch.Generator().manual_seed(seed)
        self.gain, self.bias = nn.Parameter(torch.full((G,), 1.6)), nn.Parameter(0.05 + 0.1 * torch.randn(G, generator=rng))
        self.tau, self.strength = nn.Parameter(torch.full((G,), float(np.log(0.012)))), nn.Parameter(torch.zeros(G))
        # sensors: each cell's tuning to its own leg's own quantity
        leg, sense, muscle, command, side = z['leg'], z['sense'], z['muscle'], z['command'], z['side']
        rows, cols = [], []
        for c in np.flatnonzero(sense != ''):
            for q in SENSES[str(sense[c])]:
                rows.append(c)
                cols.append(int(leg[c]) * (len(FEEL) + 1) + (len(FEEL) if q.startswith('|') else FEEL.index(q)))
        self.register_buffer('s_cell', torch.tensor(np.array(rows, np.int64)))
        self.register_buffer('s_from', torch.tensor(np.array(cols, np.int64)))
        self.tune = nn.Parameter(torch.randn(len(rows), generator=rng))
        self.sbias = nn.Parameter(0.3 * torch.randn(n, generator=rng) * torch.tensor(sense != ''))
        # commands: walking neurons follow the speed, turning neurons the turn toward their own side
        self.register_buffer('is_walk', torch.tensor((command == 'walk').astype(np.float32)))
        self.register_buffer('is_turn', torch.tensor(np.where(command == 'turn', np.where(side == 'left', 1.0, -1.0), 0.0).astype(np.float32)))
        self.register_buffer('s_groom', torch.tensor(np.flatnonzero(command == 'groom')))     # each grooming neuron gets its own firing
        # motor neurons -> muscles -> joints
        mn = np.flatnonzero(muscle != '')
        names = sorted(set(muscle[mn]))
        key = np.array([int(leg[c]) * len(names) + names.index(muscle[c]) for c in mn])
        self.names, self.nm = names, len(names)
        self.register_buffer('mn', torch.tensor(mn))
        self.register_buffer('mkey', torch.tensor(key))
        self.force = nn.Parameter(torch.full((len(mn),), -1.0))
        pull, free = torch.zeros(3, self.nm, 8), torch.zeros(3, self.nm, 8)      # free: what may be fitted across the named direction
        for a, name in enumerate(names):
            if name in COXA:
                for s in range(3):
                    d = J[s] @ np.array(COXA[name], float)
                    pull[s, a, :3] = torch.tensor(d / np.linalg.norm(d))
                free[:, a, :3] = 1
            elif name in HINGE:
                j, sg = HINGE[name]
                pull[:, a, 7 if j == 'claw' else JOINTS.index(j)] = sg
            else:
                assert name == REDUCTOR, name
                free[:, a, 3] = 1
        self.register_buffer('pull', pull)
        self.register_buffer('free', free)
        self.across = nn.Parameter(0.1 * torch.randn(3, self.nm, 8, generator=rng))
        rest = np.concatenate([pose, np.full((3, 1), 0.3)], 1)
        self.rest = nn.Parameter(torch.tensor(rest, dtype=torch.float32))

    def arms(self):
        """[6 legs, muscles, 8 joints]: a coxa muscle may also turn the coxa across its named direction, never against it"""
        f = self.across * self.free
        f = f - (f * self.pull).sum(-1, keepdim=True) * self.pull * (self.free > 0)
        a = self.pull + f
        a = a / a.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return a.repeat_interleave(2, 0)

    def fixed(self):
        """The parameters, spread over the cells; once per update"""
        g = self.g
        return dict(gain=torch.exp(self.gain[g])[:, None], bias=(self.bias[g] + self.sbias)[:, None], k=(DT / torch.exp(self.tau[g]).clamp(0.004, 0.2))[:, None],
                    out=torch.exp(self.strength[g])[:, None], arms=self.arms(), force=torch.nn.functional.softplus(self.force)[:, None])

    def drive(self, feel, cmd, p):
        """feel [B, 6, 10], cmd [B, 10] -> input per cell [n, B]"""
        B = feel.shape[0]
        x = torch.cat([feel, feel[..., 7:8].abs()], -1).reshape(B, -1).t()
        d = torch.zeros(self.n, B, device=feel.device).index_add(0, self.s_cell, self.tune[:, None] * x[self.s_from])
        speed, turn = cmd[:, 0] / 2, cmd[:, 1] / 4
        d = d.index_add(0, self.s_groom, 2 * cmd[:, 2:].t())
        return d + self.is_walk[:, None] * speed + torch.relu(self.is_turn[:, None] * turn)

    def start(self, B):
        dev = self.g.device
        return torch.zeros(self.n, B, device=dev), self.rest.detach().repeat_interleave(2, 0)[None].repeat(B, 1, 1).to(dev)

    def step(self, r, u, feel, cmd, p):
        x = p['gain'] * Wire.apply(p['out'] * r, self.W, self.Wt) + p['bias'] + self.drive(feel, cmd, p)
        r = r + p['k'] * (torch.tanh(torch.nn.functional.softplus(x, beta=5)) - r)
        B = r.shape[1]
        mus = torch.zeros(6 * self.nm, B, device=r.device).index_add(0, self.mkey, p['force'] * r[self.mn])
        raw = self.rest.repeat_interleave(2, 0)[None] + torch.einsum('lmb,lmj->blj', mus.view(6, self.nm, B), p['arms'])
        return r, MUSCLE_KEEP * u + (1 - MUSCLE_KEEP) * raw


def shuffled(z, rng):
    """Control: every connection keeps its target, its synapse count and its sign, but comes from another cell of the same kind
    (interneuron, sensor of one leg, command). In- and out-degrees and the strengths stay; who talks to whom does not."""
    kind = np.array([f'{s}|{l}|{c}' if s or c else ('m' if m else 'i') for s, l, c, m in zip(z['sense'], z['leg'], z['command'], z['muscle'])])
    kind = np.char.add(kind.astype(str), np.where(z['sign'] > 0, '+', '-'))
    col = z['col'].copy()
    for k in np.unique(kind):
        e = np.flatnonzero(kind[z['col']] == k)
        col[e] = col[e][rng.permutation(len(e))]
    return col


def shuffled_near(z, rng):
    """A narrower control: a connection's new source is also of the same segment (neuromere) and side. Every cell keeps how many synapses it gets from
    each segment, side and kind, so the legs stay as separate and as coupled as they are; which cell inside talks to whom does not."""
    near = np.array([f'{s}|{l}|{c}|{bool(m)}|{n}|{d}|{g > 0}' for s, l, c, m, n, d, g in zip(z['sense'], z['leg'], z['command'], z['muscle'], z['neuromere'], z['side'], z['sign'])])
    col = z['col'].copy()
    for k in np.unique(near):
        e = np.flatnonzero(near[z['col']] == k)
        col[e] = col[e][rng.permutation(len(e))]
    return col


def rewiring(how, old=None):
    """what a run's --rewire means (True in runs before 2026-12-24 = all)"""
    if not how:
        return None
    if how == 'near':
        assert not old
        return shuffled_near
    assert how in ('all', True), f'unknown rewire mode: {how}'
    return shuffled_like(old) if old else shuffled


def shuffled_like(old):
    """The same scramble, for a run that starts from a scrambled cord trained on another cord.npz: connections that were already there keep
    their scrambled source, and only the new ones are scrambled now."""
    def rewire(z, rng):
        o = np.load(old)
        n, at = len(z['index']), {i: k for k, i in enumerate(z['id'])}
        to = np.array([at[i] for i in o['id']])
        was = dict(zip((to[o['row']].astype(np.int64) * n + to[o['col']]).tolist(), to[shuffled(o, np.random.default_rng(0))].tolist()))
        key = (z['row'].astype(np.int64) * n + z['col']).tolist()
        kept = np.array([k in was for k in key])
        col = z['col'].copy()
        col[kept] = [was[k] for k in key if k in was]
        rest = {k: z[k] for k in ('sense', 'leg', 'command', 'muscle', 'sign')} | {'col': z['col'][~kept]}
        col[~kept] = shuffled(rest, rng)
        return col
    return rewire
