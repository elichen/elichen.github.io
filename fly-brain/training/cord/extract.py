"""The leg part of BANC's nerve cord -> cord.npz for train.py.

    python extract.py <dir with banc_888_meta.feather as meta.feather> <out dir>

Kept: the leg motor neurons, the legs' own position, movement and load sensors, the walking command neurons, and the cord's
intrinsic and ascending neurons that lie on a path from those inputs to a leg motor neuron. Connections of at least MIN synapses.
Connections, synapse counts and signs come from the page's own model (model/banc.gz: GABA, glutamate and histamine inhibit, serotonin
makes no fast synapses), names from BANC's metadata. `index` is the neuron's place in the page's model.
"""
import gzip
import json
import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN = 5
SRC, OUT = sys.argv[1:3]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
LEGS = ['T1_left', 'T1_right', 'T2_left', 'T2_right', 'T3_left', 'T3_right']
COMMANDS = {'walk': ['DNg97', 'DNg100'], 'turn': ['DNa01', 'DNa02', 'DNg13']}
SENSES = [('claw', 'claw_chordotonal'), ('hook', 'hook_chordotonal'), ('club', 'club_chordotonal'), ('hairplate', 'hair_plate'), ('campaniform', 'campaniform'), ('touch', 'taste_bristle_tactile')]

page = json.load(open(os.path.join(ROOT, 'model', 'neurons.json')))
N = page['count']


def unvarint(b, n):
    """n varints from bytes b -> values, bytes used"""
    end = np.flatnonzero(b < 128)[:n]
    start = np.concatenate([[0], end[:-1] + 1])
    v, size = np.zeros(n, np.int64), end - start + 1
    for k in range(size.max()):
        on = size > k
        v[on] |= (b[start[on] + k].astype(np.int64) & 127) << (7 * k)
    return v, end[-1] + 1


raw = gzip.open(os.path.join(ROOT, 'model', 'banc.gz')).read()
assert raw[:4] == b'FLY2'
n, E = np.frombuffer(raw, np.uint32, 2, 4)
assert n == N
off = np.frombuffer(raw, np.uint32, n + 1, 12).astype(np.int64)
b = np.frombuffer(raw, np.uint8, -1, 12 + 4 * (n + 1))
delta, used = unvarint(b, E)
zz, _ = unvarint(b[used:], E)
w = (zz >> 1) ^ -(zz & 1)
pre = np.repeat(np.arange(N), np.diff(off))
c = np.cumsum(delta)
first = off[:-1][np.diff(off) > 0]
post = c - np.repeat((c - delta)[first], np.diff(off)[np.diff(off) > 0])
cnt = np.abs(w).astype(np.float64)
sign = np.ones(N, int)
sign[pre[w < 0]] = -1
assert (np.sign(w) == sign[pre]).all() and post.max() < N
print(f'{N} neurons, {E} connections, {int(cnt.sum())} synapses')

# metadata rows of the page's neurons: same order, matched by position; cell types and sides must agree
m = pd.read_feather(f'{SRC}/meta.feather').drop_duplicates('banc_888_id')
m = m[~m.super_class.isin(['glia', 'trachea', 'not_a_neuron']) & m.position.notna()].sort_values('banc_888_id')
xyz = np.round(np.array([[float(x) for x in s.replace(',', ' ').split()] for s in m.position.astype(str)]) * [4, 4, 45] / 1000).astype(int)
have, at, i = [tuple(x) for x in xyz], [], 0
for q in map(tuple, np.array(page['pos']).reshape(-1, 3)):
    while have[i] != q:
        i += 1
    at.append(i)
    i += 1
t = m.iloc[at]
ids = t.banc_888_id.to_numpy()
text = lambda c: t[c].astype(object).where(t[c].notna(), '').map(str).to_numpy()
ctype, side, sup, sub, muscle, nmere, hemi = (text(c) for c in ('cell_type', 'side', 'super_class', 'cell_sub_class', 'peripheral_target_type', 'neuromere', 'hemilineage'))
assert (np.array(page['cell_type']['names'])[page['cell_type']['index']] == ctype).all() and (np.array(page['side']['names'])[page['side']['index']] == side).all()

ok = pre != post
total_in = np.bincount(post, cnt, N)                  # all of a neuron's input synapses
W = sp.csr_matrix((cnt * ok, (post, pre)), shape=(N, N))
W.eliminate_zeros()

leg = np.full(len(ids), -1)
for k, (a, b) in enumerate((a, b) for a in ('front', 'middle', 'hind') for b in ('left', 'right')):
    leg[(np.char.startswith(sub.astype(str), a + '_leg')) & (side == b)] = k
motor = (sup == 'motor') & (leg >= 0) & (muscle != '') & (muscle != 'leg_muscle')      # two have no named muscle
sense = np.full(len(ids), '', dtype=object)
for name, key in SENSES:
    sense[np.array([key in s for s in sub]) & (leg >= 0) & np.char.startswith(sup.astype(str), 'sensory')] = name
command = np.full(len(ids), '', dtype=object)
for name, types in COMMANDS.items():
    command[np.isin(ctype, types)] = name
command[text('seed_01') == 'descending_antennal_grooming'] = 'groom'         # BANC's own label: DNg62, DNge011, DNge012, DNge078
inter = np.isin(sup, ['ventral_nerve_cord_intrinsic', 'ascending'])
use = motor | (sense != '') | (command != '') | inter
A = W.copy()
A.data[A.data < MIN] = 0
A.eliminate_zeros()
A = sp.diags(use.astype(float)) @ A @ sp.diags(use.astype(float))
B = (A > 0).astype(np.int8).tocsr()


def reach(M, start):
    seen = start.copy()
    while True:
        new = (M @ seen.astype(np.int32) > 0) | seen
        if (new == seen).all():
            return seen
        seen = new


down, up = reach(B, (sense != '') | (command != '')), reach(B.T.tocsr(), motor)
keep = np.flatnonzero(use & ((down & up) | motor))
C = A[keep][:, keep].tocoo()
# parameters are shared by the left and right cells of one type in one segment: the two sides start and stay the same animal
group = [f'{ctype[i]}|{nmere[i]}|{leg[i] // 2}|{sense[i]}|{muscle[i]}' if ctype[i] else f'id{ids[i]}' for i in keep]
gname, gidx = np.unique(group, return_inverse=True)
os.makedirs(OUT, exist_ok=True)
bristles = {f'eye_bristles_{s}': np.flatnonzero((ctype == 'BM_InOm') & (side == s)) for s in ('left', 'right')}      # for the page: the brain's touch input, not in the cord
np.savez_compressed(f'{OUT}/cord.npz', **bristles, index=keep, id=ids[keep].astype(str), row=C.row.astype(np.int32), col=C.col.astype(np.int32), count=C.data.astype(np.float32),
                    sign=sign[keep], total_in=total_in[keep], group=gidx, leg=leg[keep], muscle=np.where(motor, muscle, '')[keep].astype(str), sense=sense[keep].astype(str),
                    command=command[keep].astype(str), side=side[keep].astype(str), neuromere=nmere[keep].astype(str), type=ctype[keep].astype(str), super=sup[keep].astype(str), hemilineage=hemi[keep].astype(str))
print(f'{len(keep)} neurons, {C.nnz} connections, {int(C.data.sum())} synapses, {len(gname)} parameter groups')
print('  motor', motor[keep].sum(), ' sensors', {n: int((sense[keep] == n).sum()) for n, _ in SENSES}, ' commands', {n: int((command[keep] == n).sum()) for n in [*COMMANDS, 'groom']}, ' interneurons', int((inter[keep]).sum()))
print('  share of a kept motor neuron\'s input synapses that the model has: median', np.round(np.median(np.bincount(C.row, C.data, len(keep))[motor[keep]] / total_in[keep][motor[keep]]), 2), ' interneurons', np.round(np.median((np.bincount(C.row, C.data, len(keep)) / np.maximum(1, total_in[keep]))[inter[keep]]), 2))
print('  motor neurons with no input here:', int((np.bincount(C.row, minlength=len(keep))[motor[keep]] == 0).sum()))
