"""The average step of real walking flies, from the recordings behind flybody's walking policy (figshare 25309105, datasets_walking-imitation.zip, GPL 3).

    python steps.py <walking-dataset...16252...hdf5> steps.json [seconds of reading]

16,252 recordings of female flies, 83 minutes. A foot is in swing while it moves over the table faster than 25 mm/s. Every step of every leg, from lift-off to
lift-off, is stretched to N points (swing and stance each to their share) and averaged, for each speed and each turn. Every recording is used twice, the second
time as its mirror image, so the average fly has no side. The result: how the seven joints of each leg go round, how long a step takes, how much of it is swing,
and when each leg lifts off in the cycle of the left middle leg.
"""
import json
import sys
import time
import h5py
import numpy as np

LEGS = ['T1_left', 'T1_right', 'T2_left', 'T2_right', 'T3_left', 'T3_right']
JOINTS = ['coxa_abduct', 'coxa_twist', 'coxa', 'femur_twist', 'femur', 'tibia', 'tarsus']
MIRROR = [1, 0, 3, 2, 5, 4]
SPEEDS = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.75])          # cm/s, middles of the bins
YAWS = np.array([-6, -4, -2, 0, 2, 4, 6.0])                      # rad/s
N, SWING, FAST = 48, 16, 2.5                                    # points of a cycle, those in swing, cm/s


def rotate(q, v):
    w, x = q[:, None, :1], np.broadcast_to(q[:, None, 1:], v.shape)
    t = 2 * np.cross(x, v)
    return v + w * t + np.cross(x, t)


def swings(u, least):
    """lift-offs and touchdowns of one foot; anything shorter than `least` frames is a flicker"""
    u = u.copy()
    for val in (True, False):
        e = np.flatnonzero(np.diff(np.r_[0, (u if val else ~u).astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a < least and a > 0 and b < len(u):
                u[a:b] = not val
    d = np.diff(u.astype(int))
    return np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1


def main(path, out, seconds=1e9):
    H = h5py.File(path, 'r')
    dt = float(H['timestep_seconds'][()])
    names = lambda k: [s.decode().split('/')[-1] for s in H['id2name'][k]]
    J, S = names('qpos'), names('sites')
    qi = np.array([[J.index(f'{j}_{l}') for j in JOINTS] for l in LEGS])
    si = np.array([S.index(f'claw_{l}') for l in LEGS])
    shape = (len(SPEEDS), len(YAWS))
    q_sum, q_sq, count = np.zeros((*shape, 6, N, 7)), np.zeros((*shape, 6, N, 7)), np.zeros((*shape, 6))
    period, share = [[[] for _ in YAWS] for _ in SPEEDS], [[[] for _ in YAWS] for _ in SPEEDS]
    lag = np.zeros((*shape, 6), complex)
    pose, frames = np.zeros((*shape, 2)), np.zeros(shape)
    t0, used = time.time(), 0
    for k in H['trajectories']:
        if time.time() - t0 > seconds:
            break
        g = H['trajectories'][k]
        root, q = g['root_qpos'][()].astype(float), g['qpos'][()][:, qi].astype(float)
        foot = root[:, None, :3] + rotate(root[:, 3:7], g['root2site'][()][:, si].astype(float))
        fast = np.linalg.norm(np.diff(foot[..., :2], axis=0), axis=-1) / dt > FAST
        W, X, Y, Z = root[:, 3:7].T
        head = np.unwrap(np.arctan2(2 * (W * Z + X * Y), 1 - 2 * (Y ** 2 + Z ** 2)))
        pitch = np.arcsin(np.clip(2 * (W * Y - Z * X), -1, 1))
        step = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=-1) / dt
        E = [swings(fast[:, c], 3) for c in range(6)]
        used += 1
        for mirror in (False, True):
            legs = MIRROR if mirror else range(6)
            for c in range(6):
                off, on = E[legs[c]]
                for a, b in zip(off, off[1:]):
                    down = on[(on > a) & (on < b)]
                    if len(down) != 1 or (b - a) * dt > 0.4:
                        continue
                    v, w = step[a:b].mean(), (head[b] - head[a]) / ((b - a) * dt) * (-1 if mirror else 1)
                    i, j = int(np.argmin(abs(SPEEDS - v))), int(np.argmin(abs(YAWS - w)))
                    if v < 0.25 or v > 4.5 or abs(w) > 7:
                        continue
                    at = np.r_[np.linspace(a, down[0], SWING, endpoint=False), np.linspace(down[0], b, N - SWING, endpoint=False)]
                    y = np.stack([np.interp(at, np.arange(a, b + 1), q[a:b + 1, legs[c], m]) for m in range(7)], 1)
                    q_sum[i, j, c] += y
                    q_sq[i, j, c] += y ** 2
                    count[i, j, c] += 1
                    period[i][j].append((b - a) * dt)
                    share[i][j].append((down[0] - a) / (b - a))
                    if c == 2:              # when do the others lift off in this cycle?
                        pose[i, j] += root[a:b, 2].mean(), pitch[a:b].mean()
                        frames[i, j] += 1
                        for o in range(6):
                            for x in E[legs[o]][0]:
                                if a <= x < b:
                                    lag[i, j, o] += np.exp(2j * np.pi * (x - a) / (b - a))
    mean = q_sum / np.maximum(count, 1)[..., None, None]
    med = lambda L: [[float(np.median(x)) if len(x) else None for x in r] for r in L]
    json.dump(dict(legs=LEGS, joints=JOINTS, speeds=SPEEDS.tolist(), yaws=YAWS.tolist(), points=N, swing=SWING, steps=count.astype(int).tolist(), period=med(period), share=med(share),
                   lag=(np.angle(lag) / 2 / np.pi % 1).round(4).tolist(), lock=(abs(lag) / np.maximum(1, abs(lag[..., 2:3]))).round(3).tolist(),
                   sd=np.sqrt(np.maximum(0, q_sq / np.maximum(count, 1)[..., None, None] - mean ** 2)).mean((-2,)).round(4).tolist(),
                   height=(pose[..., 0] / np.maximum(frames, 1)).round(4).tolist(), pitch=(pose[..., 1] / np.maximum(frames, 1)).round(4).tolist(), q=mean.round(4).tolist()), open(out, 'w'))
    print(f'{used} recordings, {int(count.sum())} steps (mirror images included), {time.time() - t0:.0f} s')
    for i, v in enumerate(SPEEDS):
        print(f'{v:4} cm/s', '  '.join(f'{int(count[i, j].sum()):6d}' for j in range(len(YAWS))), f' straight: {1 / np.median(period[i][3]):.1f} steps/s, swing {np.median(share[i][3]):.2f}, lift-offs {(np.angle(lag[i, 3]) / 2 / np.pi % 1).round(2).tolist()}' if period[i][3] else '')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
