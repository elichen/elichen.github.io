"""The recorded step (steps.py) as a teacher: where each leg of a real fly would be now, at this speed and this turn.

    python recorded.py steps.json [ahead_ms] [pull]        # does the body walk when the legs only play it back? prints speed, turn, steps, height

One phase for the whole fly, and each leg its recorded lag. The phase goes on at the recorded step rate and is pulled toward where the legs are, so the teacher
waits for a body that is late. The foot holds on (adhesion) in stance. No path, no balance: legs only.
"""
import json
import sys
import numpy as np
from teacher import DT

ENOUGH = 20         # steps in a bin


class Steps:
    def __init__(self, path):
        z = np.load(path) if path.endswith('.npz') else None        # targets.py: the same steps with the learned targets
        d = json.loads(str(z['steps'])) if z else json.load(open(path))
        A = lambda k: np.array(d[k], float)
        self.v, self.w, self.n = A('speeds'), A('yaws'), d['points']
        self.swing_points = d['swing']
        ok = A('steps').min(-1) >= ENOUGH
        per, share, lag, q, h, tip = A('period'), A('share'), np.exp(2j * np.pi * A('lag')), A('q'), A('height'), A('pitch')
        I, J = np.nonzero(ok)
        self.near = np.zeros(ok.shape + (2,), int)          # a bin with too few steps takes the nearest one that has enough
        for i in range(ok.shape[0]):
            for j in range(ok.shape[1]):
                k = np.argmin(((I - i) * 1.0) ** 2 + ((J - j) * 1.5) ** 2)
                self.near[i, j] = I[k], J[k]
        a, b = self.near[..., 0], self.near[..., 1]
        self.period, self.share, self.lag, self.q, self.height, self.pitch = per[a, b], share[a, b], lag[a, b], q[a, b], h[a, b], tip[a, b]
        self.du = z['du'] if z else np.zeros_like(self.q)

    def at(self, speed, yaw):
        """period (s), share of swing, lag [6], angles and what the targets add [6, N, 7], height and pitch of the body: between the bins"""
        def put(g, x):
            x = np.clip(x, g[0], g[-1])
            i = min(len(g) - 2, int(np.searchsorted(g, x, 'right')) - 1)
            return i, (x - g[i]) / (g[i + 1] - g[i])
        (i, a), (j, b) = put(self.v, speed), put(self.w, yaw)
        mix = lambda T: (T[i, j] * (1 - a) + T[i + 1, j] * a) * (1 - b) + (T[i, j + 1] * (1 - a) + T[i + 1, j + 1] * a) * b
        return mix(self.period), mix(self.share), np.angle(mix(self.lag)) / 2 / np.pi, mix(self.q), mix(self.du), mix(self.height), mix(self.pitch)


class Walk:
    def __init__(self, steps, ahead=0.0, pull=0.05):
        self.s, self.ahead, self.pull, self.phase, self.key = steps, ahead, pull, 0.0, None

    def points(self, phase):
        """phase of a leg (0 = lift-off) -> place in the table, where swing and stance have their own shares"""
        p, S, N = phase % 1, self.s.swing_points, self.s.n
        return np.where(p < self.share, p / self.share * S, S + (p - self.share) / (1 - self.share) * (N - S))

    def pose(self, phase, q=None):
        q = self.q if q is None else q
        x = self.points(phase - self.lag)
        i, w, k = np.floor(x).astype(int) % self.s.n, x % 1, np.arange(6)
        return q[k, i] * (1 - w[:, None]) + q[k, (i + 1) % self.s.n] * w[:, None]

    def look(self, speed, yaw):
        if (speed, yaw) != self.key:
            self.key = (speed, yaw)
            self.period, self.share, self.lag, self.q, self.du, self.height, self.pitch = self.s.at(speed, yaw)

    def begin(self, speed, yaw, q):
        """a walk starts at the point of the step that is nearest to where the legs are"""
        self.look(speed, yaw)
        x = np.arange(0, 1, 0.02)
        self.phase = x[np.argmin([((self.pose(k) - q) ** 2).sum() for k in x])]

    def advice(self, speed, yaw, q):
        """[6, 8]: joint targets and adhesion; q [6, 7] = where the legs are"""
        self.look(speed, yaw)
        if self.pull:
            d = np.linspace(-0.15, 0.15, 13)
            e = np.array([((self.pose(self.phase + x) - q) ** 2).sum() for x in d]) + 2.0 * d ** 2
            self.phase += self.pull * d[np.argmin(e)]
        self.phase = (self.phase + DT / self.period) % 1
        u = np.ones((6, 8))
        ph = self.phase + self.ahead / self.period
        u[:, :7] = self.pose(ph) + self.pose(ph, self.du)
        u[:, 7] = (ph - self.lag) % 1 > self.share
        return u


if __name__ == '__main__':
    from env import Legs
    from teacher import load_model
    S, ahead, pull = Steps(sys.argv[1]), *(float(x) for x in (sys.argv[2:4] + ['8', '0.05'][len(sys.argv[2:4]):]))
    f = Legs(load_model())
    for v, w in ((1, 0), (2, 0), (3, 0), (2, 2), (2, -2)):
        f.reset(0.03, np.random.default_rng(1))
        T = Walk(S, ahead / 1000, pull)
        X, up, hold = [], 1, []
        for k in range(1000):
            f.act(T.advice(v, w, f.d.qpos[f.qa]))
            up = min(up, f.up())
            X.append((*f.d.qpos[f.f:f.f + 3], f.heading()))
            hold.append(np.abs(f.d.qpos[f.qa] - T.pose(T.phase)).mean())
        X = np.array(X)[200:]
        go = np.linalg.norm(np.diff(X[::20, :2], axis=0), axis=1).sum() / 1.6
        print(f'asked {v} cm/s {w:+} rad/s: went {go:.2f} cm/s, turned {(np.unwrap(X[:, 3])[-1] - np.unwrap(X[:, 3])[0]) / 1.6:+.2f}, least upright {up:.2f}, height {X[:, 2].mean():.3f}, joints off by {np.mean(hold):.2f} rad, {1 / T.period:.1f} steps/s asked')
