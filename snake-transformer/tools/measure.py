"""What does the Snake Transformer use to choose its moves?

Makes data/explain.json (the lap, the food/body curves and the recorded game on the page)
and prints the numbers that the page quotes. Needs the perfect_snake checkout (its .venv has torch).

  PS=~/code/perfect_snake; PY="$PS/.venv/bin/python -W ignore tools/measure.py --repo $PS --runs <dir>"
  $PY collect --device mps --envs 40 --seed 11     # ~20 min; whole games, run in the background
  $PY collect --device cpu --envs 8 --seed 21      # more games, at the same time
  $PY lap; $PY curves; $PY pairs; $PY inputs; $PY attention       # independent, about a minute or less each
  $PY game                                         # after lap: checks the recorded game, writes tools/ref.json
  $PY pack                                         # writes data/explain.json
"""
import argparse, glob, json, os, sys, time
from collections import defaultdict
import numpy as np, torch

A = argparse.ArgumentParser(); A.add_argument('cmd'); A.add_argument('--repo', required=True); A.add_argument('--runs', required=True)
A.add_argument('--device', default='mps'); A.add_argument('--envs', type=int, default=40); A.add_argument('--seed', type=int, default=11); A.add_argument('--steps', type=int, default=17000)
A = A.parse_args(); sys.path.insert(0, os.path.expanduser(A.repo))
from transformer_snake.eval_transformer import load_policy_checkpoint
CKPT = os.path.expanduser(A.repo) + '/experiments_tx/p12m_opening_cycle_pressure_v1/cy_5m/final.pt'
N, dev = 20, A.device
EDGES = [0, 20, 60, 120, 200, 280, 360, 401]
MOVE = {-20: 0, 1: 1, 20: 2, -1: 3}  # up, right, down, left
rng = np.random.default_rng(0)


def policy(): return load_policy_checkpoint(CKPT, dev)[0].requires_grad_(False)


@torch.no_grad()
def collect():
    from transformer_snake.fast_env import FastSnakeVecEnv
    p, E, CH, K = policy(), A.envs, 1000, 4
    env = FastSnakeVecEnv(E, curriculum_prob=0.0, flip_prob=0.0, compute_flood=False, seed=A.seed); env.reset()
    for c in range(A.steps // CH):
        R = dict(b=np.zeros((CH // K, E, 400), np.int16), sf=np.zeros((CH, E), np.float32), raw=np.zeros((CH, E), np.int16), hi=np.zeros((CH, E), np.int16),
                 L=np.zeros((CH, E), np.int16), lo=np.zeros((CH, E, 3), np.float32), done=np.zeros((CH, E), np.uint8), reason=np.zeros((CH, E), np.uint8))
        for t in range(CH):
            b, sf = env.get_obs_v2()
            if t % K == 0: R['b'][t // K] = b
            R['sf'][t] = sf; R['raw'][t] = env.get_raw_heads(); R['hi'][t] = env.head_idx; R['L'][t] = env.lengths
            lo = p(torch.from_numpy(b.copy()).to(dev), torch.from_numpy(env.head_idx.astype(np.int64)).to(dev), torch.from_numpy(env.lengths.copy()).to(dev), stall_frac=torch.from_numpy(sf.copy()).to(dev))[0].cpu().numpy()
            R['lo'][t] = lo; o = env.step(lo.argmax(1).astype(np.int32)); R['done'][t] = o[5]; R['reason'][t] = o[6]
        np.savez(f'{A.runs}/{dev}{A.seed}_{c:02d}.npz', **R); print(c, R['L'][-1].mean(), flush=True)


def runs():
    names = sorted({f.rsplit('_', 1)[0] for f in glob.glob(A.runs + '/*_*.npz')})
    for n in names:
        z = [np.load(f) for f in sorted(glob.glob(n + '_*.npz'))]; yield {k: np.concatenate([a[k] for a in z]) for k in z[0].files}


def states(every=16):
    """Boards the snake met in its own games, in the network's frame (head faces up). Only those with more than one legal move."""
    out = defaultdict(list)
    for q, R in enumerate(runs()):
        T, E = R['L'].shape; ep = np.cumsum(np.vstack([np.zeros((1, E), int), R['done'][:-1]]), 0)
        for e in range(E):
            t = np.arange((e * 4) % every, T, every)
            for k, v in dict(b=R['b'][t // 4, e], h=R['hi'][t, e].astype(int), L=R['L'][t, e].astype(int), sf=R['sf'][t, e], a=R['lo'][t, e].argmax(1), g=q * 10**4 + e * 100 + ep[t, e]).items(): out[k].append(v)
    D = {k: np.concatenate(v) for k, v in out.items()}; b, h = D['b'], D['h']; r, c, i = h // N, h % N, np.arange(len(h))
    D['ok'] = np.stack([(c > 0) & (b[i, np.maximum(h - 1, 0)] <= 1), (r > 0) & (b[i, np.maximum(h - N, 0)] <= 1), (c < 19) & (b[i, np.minimum(h + 1, 399)] <= 1)], 1)
    m = D['ok'].sum(1) > 1; print('states', len(m), 'with a choice', m.sum(), 'games', len(set(D['g']))); return {k: v[m] for k, v in D.items()}


@torch.no_grad()
def move(p, b, h, L, sf, edit=None):
    out = []
    for s in range(0, len(b), 200):
        z = slice(s, s + 200); H = torch.from_numpy(h[z]).to(dev)
        x = p.build_features(torch.from_numpy(b[z]).to(dev), H, torch.from_numpy(L[z].astype(np.int16)).to(dev), stall_frac=torch.from_numpy(sf[z]).to(dev)).clone()
        if edit: edit(x)
        x = torch.nn.functional.linear(x, p.get_input_proj_weight(), p.input_proj.bias)
        for blk in p.blocks: x, _ = blk(x, rope_cos=p.rope_cos, rope_sin=p.rope_sin, rel_index=None, head_idx=H)
        x = p.final_ln(x); x = torch.cat([x[torch.arange(len(H)), H], x.mean(1)], -1)
        out.append(p.actor_fc2(torch.nn.functional.gelu(p.actor_fc1(x))).argmax(1).cpu().numpy())
    return np.concatenate(out)


def with_food(b, cell): b = b.copy(); b[b == -1] = 0; i = np.arange(len(b)); b[i, cell] = -1; return b
def other_cell(b): return np.array([rng.choice(np.flatnonzero(x == 0)) if (x == 0).any() else np.flatnonzero(x == -1)[0] for x in b])
def erase(b, L, frac):
    """Erase the tail end of the body: this share of it. The head and the cell behind it stay."""
    n = np.ceil((L - 2) * frac)[:, None]; b = b.copy(); b[(b > 0) & (b <= n)] = 0; return b
def by_len(L, v, edges=EDGES): return [round(float(np.nanmean(v[(L >= a) & (L < z)])), 3) if ((L >= a) & (L < z)).any() else None for a, z in zip(edges, edges[1:])]
def pick(L, n, edges=EDGES): return np.concatenate([rng.permutation(np.flatnonzero((L >= a) & (L < z)))[:n] for a, z in zip(edges, edges[1:])])
def save(k, v): json.dump(v, open(f'{A.runs}/{k}.json', 'w')); print(json.dumps({a: b for a, b in v.items() if a not in ('map', 'game')}, indent=1))


CURVE = [3, 10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 240, 280, 320, 360, 398]


def lap():
    """The lap: which way the snake leaves each cell, at 200-360 cells long, over all games and the board's four rotations."""
    turn = lambda F, k: np.roll(np.rot90(F, k, axes=(0, 1)), -k, axis=-1)
    M = []
    for q, R in enumerate(runs()):
        r = R['raw'].astype(int); d = r[1:] - r[:-1]; v = (R['done'][:-1] == 0) & np.isin(d, list(MOVE)); o = np.select([d == k for k in MOVE], list(MOVE.values()), 0)
        g = np.broadcast_to(np.arange(r.shape[1]) + 1000 * q, d.shape); M.append(np.stack([r[:-1][v], o[v], R['L'][:-1][v], g[v]])); 
        if q == 0 or 'game' not in locals():
            for e in range(r.shape[1]):
                end = np.flatnonzero(R['done'][:, e])
                if len(end) and R['reason'][end[0], e] == 4:
                    t = end[0] + 1; L = R['L'][:t, e].astype(int); game = dict(path=r[:t, e].tolist(), grow=np.flatnonzero(np.diff(L) > 0).tolist()); break
    cell, out, L, g = np.concatenate(M, 1)
    def build(m): F = np.zeros((N, N, 4)); np.add.at(F, (cell[m] // N, cell[m] % N, out[m]), 1); return sum(turn(F, k) for k in range(4))
    long = (L >= 200) & (L < 360); hit = np.zeros(len(L), bool); half = g % 2
    for f in (0, 1): te = half == f; hit[te] = build(long & ~te).argmax(-1).ravel()[cell[te]] == out[te]
    F = build(long); F = F / F.sum(-1, keepdims=True)
    save('lap', dict(edges=EDGES, follows_lap_of_other_games=by_len(L, hit), follow=by_len(L, hit, CURVE), same_way_share=round(float(F.max(-1).mean()), 3), game_moves=len(game['path']),
                     map=[[int(x.argmax()), round(float(x.max()), 2)] for x in F.reshape(400, 4)], game=game))


def curves():
    """The page's two tests: put the food in 8 other cells; erase 1/8 ... 8/8 of the body from the tail."""
    p, D = policy(), states(); I = pick(D['L'], 240, CURVE); b, h, L, sf, a = [D[k][I] for k in ('b', 'h', 'L', 'sf', 'a')]
    food = np.mean([move(p, with_food(b, other_cell(b)), h, L, sf) != a for _ in range(8)], 0)
    er = np.array([move(p, erase(b, L, k / 8), h, L, sf) != a for k in range(1, 9)])
    save('curves', dict(at=CURVE, food=by_len(L, food, CURVE), body=by_len(L, er.mean(0), CURVE), n=[int(((L >= x) & (L < z)).sum()) for x, z in zip(CURVE, CURVE[1:])],
                        edges=EDGES, food_wide=by_len(L, food), body_wide=by_len(L, er.mean(0)), whole_body_erased=by_len(L, er[-1])))


def pairs():
    """Two real games: same head cell, same legal moves, similar length, different moves. Swap only the food, or only the body."""
    p, D = policy(), states(); key = D['h'] * 8 + D['ok'] @ np.array([1, 2, 4]); bin_ = np.digitize(D['L'], EDGES); food = (D['b'] == -1).argmax(1); G = defaultdict(list); P = defaultdict(list)
    for i, k in enumerate(zip(key, bin_)): G[k].append(i)
    for (_, e), v in G.items():
        v = np.array(v)
        if len(set(D['a'][v])) < 2: continue
        for i in rng.permutation(v)[:12]:
            j = v[(D['a'][v] != D['a'][i]) & (D['g'][v] != D['g'][i]) & (abs(D['L'][v] - D['L'][i]) < 16) & (D['b'][i][food[v]] <= 0) & (D['b'][v, food[i]] <= 0)]
            if len(j): P[e].append((i, rng.choice(j)))
    res = []
    for e in sorted(P):
        q = np.array(P[e]); i, j = q[rng.permutation(len(q))[:500]].T; h, sf, aj = D['h'][i], D['sf'][i], D['a'][j]
        res.append(dict(length=[EDGES[e - 1], EDGES[e]], pairs=len(i), food_carries_move=round(float((move(p, with_food(D['b'][i], food[j]), h, D['L'][i], sf) == aj).mean()), 3),
                        body_carries_move=round(float((move(p, with_food(D['b'][j], food[i]), h, D['L'][j], sf) == aj).mean()), 3)))
    save('pairs', dict(rows=res))


def inputs():
    """Change one input at a time. Share of moves that change."""
    p, D = policy(), states(); I = pick(D['L'], 300); b, h, L, sf, a = [D[k][I] for k in ('b', 'h', 'L', 'sf', 'a')]
    ages = b.copy()
    for k in range(len(b)): m = np.flatnonzero((b[k] > 1) & (b[k] < L[k])); ages[k][m] = rng.permutation(ages[k][m])
    def shift(dr, dc):
        def f(x): x[..., 4] += 2 * dr / 19; x[..., 5] += 2 * dc / 19; x[..., 6] += dr / 19; x[..., 7] += dc / 19
        return f
    def length(v):
        def f(x): x[..., 3] = v / 400
        return f
    S = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    save('inputs', dict(edges=EDGES, body_ages_shuffled=by_len(L, move(p, ages, h, L, sf) != a), position_off_by_one=by_len(L, np.mean([move(p, b, h, L, sf, shift(*s)) != a for s in S], 0)),
                        stall_timer_zero=by_len(L, move(p, b, h, L, np.zeros_like(sf)) != a), length_input_3=by_len(L, move(p, b, h, L, sf, length(3)) != a), length_input_360=by_len(L, move(p, b, h, L, sf, length(360)) != a)))


@torch.no_grad()
def game():
    """Replay the recorded game and write tools/ref.json for parity.mjs."""
    p, r = policy(), json.load(open(f'{A.runs}/lap.json')); path, grow = r['game']['path'], r['game']['grow']
    rot = lambda d, x: [x, (19 - x % N) * N + x // N, 399 - x, x % N * N + 19 - x // N][d]
    T = len(path); eat = np.array(grow) + 1; B, H, L, SF, D = np.zeros((T, 400), np.int16), np.zeros(T, int), np.zeros(T, int), np.zeros(T, np.float32), np.zeros(T, int)
    first = [path[0] - k * (path[1] - path[0]) for k in (2, 1)]; full = np.array(first + path); refs = []
    for t in range(T):
        k = int(np.searchsorted(eat, t, side='right')); L[t] = 3 + k; d = D[t] = MOVE[int(full[t + 2] - full[t + 1])] if t else MOVE[path[1] - path[0]]
        food = path[eat[k]] if k < len(eat) else full[-1]; body = full[t + 3 - L[t]:t + 3]; since = t - (eat[k - 1] if k else 0); SF[t] = since / (max(80 + 4 * L[t], 800) + 1)
        B[t, rot(d, food)] = -1; B[t, rot(d, body)] = np.arange(1, L[t] + 1); H[t] = rot(d, body[-1])
        if t % 400 == 7: refs.append(dict(snake=body[::-1].tolist(), dir=int(d), food=int(food), since=int(since)))
    a = move(p, B, H, L, SF); real = np.array([MOVE[y - x] for x, y in zip(path, path[1:])]); print('replayed moves equal to the recording', ((a[:-1] + D[:-1] - 1) % 4 == real).mean())
    t = np.arange(7, T, 400); lo = p(torch.from_numpy(B[t]).to(dev), torch.from_numpy(H[t]).to(dev), torch.from_numpy(L[t].astype(np.int16)).to(dev), stall_frac=torch.from_numpy(SF[t]).to(dev))[0].cpu().numpy()
    for x, y in zip(refs, lo): x['logits'] = [round(float(v), 4) for v in y]
    json.dump(refs, open(os.path.join(os.path.dirname(__file__), 'ref.json'), 'w'), separators=(',', ':'))


@torch.no_grad()
def attention():
    """Does attention from the head show which cells matter? Change every cell of 84 boards: blocked if empty, empty if not. Effect: change in the lead of the chosen move."""
    p, D = policy(), states(); I = pick(D['L'], 12); i = torch.arange(400, device=dev); rank = lambda x: np.argsort(np.argsort(x)) ; out = defaultdict(list)
    for q in I:
        b = torch.from_numpy(D['b'][q]).to(dev); h, L, sf = int(D['h'][q]), int(D['L'][q]), float(D['sf'][q]); B = b.repeat(401, 1); B[i, i] = torch.where(b == 0, L // 2, 0).to(b.dtype); B[h, h] = b[h]
        z = torch.cat([p(x, torch.full((len(x),), h, device=dev), torch.full((len(x),), L, dtype=torch.int16, device=dev), stall_frac=torch.full((len(x),), sf, device=dev))[0] for x in B.split(201)])
        a = int(z[-1].argmax()); lead = z[:, a] - z[:, [k for k in range(3) if k != a]].max(1).values; effect = (lead - lead[-1]).abs()[:400].cpu().numpy()
        att = torch.stack(p(b[None], torch.tensor([h], device=dev), torch.tensor([L], dtype=torch.int16, device=dev), return_head_attn=True, stall_frac=torch.tensor([sf], device=dev))[3]).cpu().numpy().max((0, 1, 2))
        c = np.arange(400); near = -(abs(c // N - h // N) + abs(c % N - h % N))
        for k, v in dict(attention_peak=att, nearness=near).items(): out[k].append(np.corrcoef(rank(v), rank(effect))[0, 1])
    save('attention', {'boards': len(I), **{k: round(float(np.mean(v)), 3) for k, v in out.items()}, 'nearness_better_share': round(float(np.mean(np.array(out['nearness']) > out['attention_peak'])), 2)})


def pack():
    r = {k: json.load(open(f'{A.runs}/{k}.json')) for k in ('lap', 'curves')}; g = r['lap']['game']
    out = dict(lap=r['lap']['map'], at=CURVE, follow=r['lap']['follow'], food=r['curves']['food'],
               game=dict(start=g['path'][0], moves=''.join(str(MOVE[y - x]) for x, y in zip(g['path'], g['path'][1:])), grow=g['grow']))
    f = os.path.join(os.path.dirname(__file__), '../data/explain.json'); json.dump(out, open(f, 'w'), separators=(',', ':')); print(os.path.getsize(f), 'bytes')


t0 = time.time(); globals()[A.cmd](); print(round(time.time() - t0), 's')
