"""flybody's walking policy on the page's own body, in Python: a port of walker.js.

It is the teacher for the nerve cord (train.py): the cord never sees this network, only what it makes the body do.
    python teacher.py [--speed 2 --yaw 0]       # does it walk? prints speed, height, uprightness
"""
import argparse
import json
import os
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('FLY_ROOT', os.path.join(HERE, '..', '..'))
DT, PREVIEW, HEIGHT = 0.002, 65, 0.1278
MUSCLE = float(np.exp(-DT / 0.010))       # what is left of a muscle's command after one step (model.py MUSCLE_KEEP): the teachers' commands go through it too
CONTROL_STEPS = int(os.environ.get('PHYS_STEPS', 10))       # per control step; the page uses 10 (0.2 ms). 5 is twice as fast, for training
J, A, S, B, SE = (getattr(mujoco.mjtObj, 'mjOBJ_' + k) for k in ('JOINT', 'ACTUATOR', 'SITE', 'BODY', 'SENSOR'))


def load_model():
    d = os.path.join(ROOT, 'body', 'meshes')
    m = mujoco.MjModel.from_xml_string(open(os.path.join(ROOT, 'body', 'fly.xml')).read(), {f: open(os.path.join(d, f), 'rb').read() for f in os.listdir(d)})
    m.opt.timestep = DT / CONTROL_STEPS
    return m


class Policy:
    def __init__(self):
        w = np.fromfile(os.path.join(ROOT, 'policy', 'walk.bin'), dtype=np.float32)
        at = 0

        def take(*shape):
            nonlocal at
            n = int(np.prod(shape))
            at += n
            return w[at - n:at].reshape(shape)
        self.w0, self.b0, self.off, self.scale = take(741, 512), take(512), take(512), take(512)
        self.layers = [(take(512, 512), take(512)) for _ in range(3)]
        self.wm, self.bm = take(512, 59), take(59)

    def __call__(self, obs):
        h = obs.astype(np.float32) @ self.w0 + self.b0
        c = h - h.mean(-1, keepdims=True)
        h = np.tanh(c / np.sqrt((c * c).mean(-1, keepdims=True) + 1e-5) * self.scale + self.off)
        for w, b in self.layers:
            h = h @ w + b
            h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        return np.clip(h @ self.wm + self.bm, -1, 1)


def qmul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


class Fly:
    """One body with the teacher's senses. step(ctrl) runs one control step of 2 ms; teach() is what the policy would do now."""
    def __init__(self, m, policy=None):
        self.m, self.d, self.policy = m, mujoco.MjData(m), policy
        self.meta = M = json.load(open(os.path.join(ROOT, 'policy', 'walk.json')))
        i = lambda t, n: mujoco.mj_name2id(m, t, n)
        self.jq = np.array([m.jnt_qposadr[i(J, n)] for n in M['joints']])
        self.jv = np.array([m.jnt_dofadr[i(J, n)] for n in M['joints']])
        self.sites = np.array([i(S, n) for n in M['sites']])
        self.root = i(B, M['root'])
        self.sens = {}
        for k in ('accelerometer', 'force', 'gyro', 'touch', 'velocimeter'):
            a = [i(SE, n) for n in M[k]]
            self.sens[k] = np.concatenate([np.arange(m.sensor_adr[s], m.sensor_adr[s] + m.sensor_dim[s]) for s in a])
        self.ctrl = np.array([i(A, n if n.startswith('walker/') else 'walker/' + n) for n in M['action']])
        assert (self.ctrl >= 0).all() and (self.sites >= 0).all()
        self.f = m.jnt_qposadr[i(J, 'walker/')]
        self.act_obs = np.sort(m.actuator_actadr[self.ctrl])
        self.lo, self.hi = np.array(M['lo']), np.array(M['hi'])
        at, self.q0 = 0, m.qpos0.copy()
        for n in M['names_q']:
            k = 7 if n.endswith('/') else 1
            j = i(J, n)
            if j >= 0:
                self.q0[m.jnt_qposadr[j]:m.jnt_qposadr[j] + k] = M['qpos0'][at:at + k]
            at += k
        for j in range(m.njnt):      # wings shut
            if 'wing' in (mujoco.mj_id2name(m, J, j) or ''):
                self.q0[m.jnt_qposadr[j]] = m.qpos_spring[m.jnt_qposadr[j]]
        self.speed, self.yaw = 2.0, 0.0
        self.reset()

    def reset(self, qnoise=0.0, rng=None):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.q0
        if qnoise and rng is not None:
            self.d.qpos[self.jq] += qnoise * rng.standard_normal(len(self.jq))
        mujoco.mj_forward(self.m, self.d)
        self.ref = np.zeros(3)
        self.buf = self.d.sensordata.copy()
        self.t = 0

    def set_ref_here(self):
        q = self.d.qpos[self.f:self.f + 7]
        self.ref = np.array([q[0], q[1], self.heading()])

    def heading(self):
        q = self.d.qpos[self.f + 3:self.f + 7]
        return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    def up(self):
        q = self.d.qpos[self.f + 3:self.f + 7]
        return 1 - 2 * (q[1] ** 2 + q[2] ** 2)

    def obs(self):
        d, r = self.d, self.root
        R, P = d.xmat[r].reshape(3, 3), d.xpos[r]
        k = np.arange(PREVIEW)
        th = self.ref[2] + self.yaw * DT * k
        c = self.speed * DT * np.stack([np.cos(th), np.sin(th)], 1)
        xy = self.ref[:2] + np.concatenate([np.zeros((1, 2)), np.cumsum(c, 0)[:-1]])
        rel = np.concatenate([xy - d.qpos[self.f:self.f + 2], np.full((PREVIEW, 1), HEIGHT - d.qpos[self.f + 2])], 1) @ R
        q = d.qpos[self.f + 3:self.f + 7]
        conj = np.array([q[0], -q[1], -q[2], -q[3]])
        quats = qmul(conj[:, None], np.stack([np.cos(th / 2), 0 * th, 0 * th, np.sin(th / 2)])).T
        s = lambda n: self.buf[self.sens[n]]
        return np.concatenate([s('accelerometer'), d.act[self.act_obs], ((d.site_xpos[self.sites] - P) @ R).ravel(), s('force'), s('gyro'),
                               d.qpos[self.jq], d.qvel[self.jv], rel.ravel(), quats.ravel(), s('touch'), s('velocimeter'), R[2]])

    def teach(self):
        a = self.policy(self.obs())
        return self.lo + (a + 1) / 2 * (self.hi - self.lo)

    def step(self, ctrl):
        """ctrl: the 59 commands in the policy's order"""
        d = self.d
        d.ctrl[self.ctrl] = ctrl
        self.buf = np.zeros_like(self.buf)
        for _ in range(CONTROL_STEPS):
            mujoco.mj_step(self.m, d)
            self.buf += d.sensordata / CONTROL_STEPS
        self.ref += DT * np.array([self.speed * np.cos(self.ref[2]), self.speed * np.sin(self.ref[2]), self.yaw])
        self.t += 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--speed', type=float, default=2)
    p.add_argument('--yaw', type=float, default=0)
    a = p.parse_args()
    import time
    f = Fly(load_model(), Policy())
    f.speed, f.yaw = a.speed, a.yaw
    t0, up = time.time(), 1
    for k in range(1000):
        f.step(f.teach())
        up = min(up, f.up())
        if k % 200 == 199:
            q = f.d.qpos[f.f:f.f + 3]
            print(f't {(k + 1) * DT:.1f}s  at {q[0]:.2f} {q[1]:.2f} cm  height {q[2]:.3f}  heading {f.heading():.2f} (path {f.ref[0]:.2f} {f.ref[1]:.2f} {f.ref[2]:.2f})  least upright {up:.3f}')
    print(f'{time.time() - t0:.1f} s of computing for 2 s')
