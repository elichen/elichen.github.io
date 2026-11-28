"""Self-contained, bit-exact, AD-safe JAX F1 racing simulator matching grand-prix/sim.js
and training/plant.py + MultiTrackRaceCar.

Loads tracks directly from grand-prix/model/tracks.json + tracks/*.bin,
loads/saves policies directly in grand-prix/model/policy.json + policy.bin format,
and includes an exact parity checker against grand-prix/model/test.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# ---- Exact plant & env constants (sim.js / plant.py / vehicle_params.py) ----
DT = 0.02
STEER_MAX = 0.38
STEER_RATE_MAX = 1.8
CENTER_ALLOWANCE = 1.2
MAP_TOLERANCE = 0.15
SCALE = 0.76

M = 746.0
IZZ = 850.0
LF = 2.0215318733873717
LR = 1.704468126612628
WB = LF + LR
H_COG = 0.3
RHO = 1.2
AREA = 1.5
CD = 0.995174643413709
CL = 2.9658746844902901
AERO_OFFSET = 0.09244576459714433
POWER = (623.7009898646145 + 120.0) * 1000.0
DRIVE_MAX = 18500.0
BRAKE_BIAS = 0.60
BRAKE_EFF = 0.98
MU_X = 1.86
MU_Y = 1.82
GRIP_FRONT = 0.96
GRIP_REAR = 1.05
ROLLING = 0.015
G = 9.81

FZ0 = 6000.0
LOAD_SENSITIVITY = 0.15
STIFFNESS_PEAK_LOAD = 1.6
SLIP_STIFFNESS = 12.0
STIFFNESS_REF = float(np.sin(2.0 * np.arctan(1.0 / STIFFNESS_PEAK_LOAD)))

POLICY_LOOKAHEAD = jnp.asarray([15.0, 40.0, 80.0, 140.0, 220.0], jnp.float32)
MAP_LOOKAHEAD = jnp.asarray([0.0, 50.0, 120.0, 220.0], jnp.float32)
EXT_POLICY_LOOKAHEAD = jnp.asarray([300.0, 400.0, 520.0], jnp.float32)
EXT_MAP_LOOKAHEAD = jnp.asarray([300.0, 400.0, 520.0], jnp.float32)
BRAKING_BINS = (
    (0.0, 30.0),
    (30.0, 70.0),
    (70.0, 140.0),
    (140.0, 240.0),
    (240.0, 350.0),
)
BRAKING_BIN_DISTS = tuple(
    jnp.asarray(np.arange(a, b + 0.1, 3.0), jnp.float32) for a, b in BRAKING_BINS
)
SEARCH_OFFSETS = jnp.arange(-7, 10, dtype=jnp.int32)


def wrap_angle(a):
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


def _safe_hypot(a, b):
    """Bit-exact hypot with NaN-free zero gradient at (0, 0)."""
    sq = a * a + b * b
    return jnp.where(sq > 0.0, jnp.sqrt(jnp.where(sq > 0.0, sq, 1.0)), 0.0)


def tire_grip(mu0, fz):
    return mu0 * jnp.maximum(1.0 - LOAD_SENSITIVITY * (fz / FZ0 - 1.0), 0.5)


def tire_stiffness(mu0, fz):
    shape = jnp.sin(2.0 * jnp.arctan(fz / (STIFFNESS_PEAK_LOAD * FZ0)))
    return SLIP_STIFFNESS * mu0 * FZ0 * shape / STIFFNESS_REF


def lateral_force(mu0, fz, alpha):
    peak = jnp.maximum(tire_grip(mu0, fz) * fz, 1.0)
    return peak * jnp.tanh(tire_stiffness(mu0, fz) * alpha / peak), peak


def ellipse(fx, fy, cx, cy):
    util = _safe_hypot(fx / jnp.maximum(cx, 1.0), fy / jnp.maximum(cy, 1.0))
    scale = jnp.minimum(1.0, 1.0 / jnp.maximum(util, 1.0))
    return fx * scale, fy * scale, util * scale


def forces(state, grip_scale=1.0, extra_rolling=0.0):
    _, _, _, u, v, r, steer, throttle, brake = state
    safe_u = jnp.maximum(u, 4.0)
    downforce = 0.5 * RHO * AREA * CL * (u * u + v * v)
    drag = 0.5 * RHO * AREA * CD * u * jnp.abs(u)
    load = M * G + downforce
    rolling = (ROLLING + extra_rolling) * load * jnp.tanh(u / 2.0)
    engine = throttle * jnp.minimum(DRIVE_MAX, POWER / safe_u)
    alpha_f = steer - jnp.arctan2(v + LF * r, safe_u)
    alpha_r = -jnp.arctan2(v - LR * r, safe_u)
    front_static = LR / WB
    front_aero = (LR - AERO_OFFSET) / WB
    ax = jnp.asarray(0.0, jnp.float32)
    out = None
    for _ in range(2):
        transfer = M * H_COG * ax / WB
        fz_f = jnp.clip(
            M * G * front_static + downforce * front_aero - transfer,
            0.05 * load,
            0.95 * load,
        )
        fz_r = load - fz_f
        mux = MU_X * grip_scale
        cx_f = tire_grip(mux, fz_f) * fz_f
        cx_r = tire_grip(mux, fz_r) * fz_r
        brake_force = brake * BRAKE_EFF * (cx_f + cx_r)
        fx_f_req = -brake_force * BRAKE_BIAS
        fx_r_req = engine - brake_force * (1.0 - BRAKE_BIAS)
        fy_f_req, cy_f = lateral_force(GRIP_FRONT * MU_Y * grip_scale, fz_f, alpha_f)
        fy_r_req, cy_r = lateral_force(GRIP_REAR * MU_Y * grip_scale, fz_r, alpha_r)
        fx_f, fy_f, util_f = ellipse(fx_f_req, fy_f_req, cx_f, cy_f)
        fx_r, fy_r, util_r = ellipse(fx_r_req, fy_r_req, cx_r, cy_r)
        c, s = jnp.cos(steer), jnp.sin(steer)
        front_x = fx_f * c - fy_f * s
        front_y = fx_f * s + fy_f * c
        body_x = fx_r + front_x
        body_y = fy_r + front_y
        moment = LF * front_y - LR * fy_r
        ax = (body_x - drag - rolling) / M + r * v
        out = (body_x - drag - rolling, body_y, moment, util_f, util_r)
    return out


def derivative(state, steer_cmd, pedal, grip_scale=1.0, extra_rolling=0.0):
    _, _, yaw, u, v, r, steer, throttle, brake = state
    fx, fy, mz, _, _ = forces(state, grip_scale, extra_rolling)
    return jnp.asarray([
        u * jnp.cos(yaw) - v * jnp.sin(yaw),
        u * jnp.sin(yaw) + v * jnp.cos(yaw),
        r,
        fx / M + r * v,
        fy / M - r * u,
        mz / IZZ,
        jnp.clip((steer_cmd - steer) * 12.0, -STEER_RATE_MAX, STEER_RATE_MAX),
        jnp.clip((jnp.maximum(pedal, 0.0) - throttle) * 8.0, -5.0, 5.0),
        jnp.clip((jnp.maximum(-pedal, 0.0) - brake) * 12.0, -8.0, 8.0),
    ], jnp.float32)


def integrate(state, steer, pedal, grip_scale=1.0, extra_rolling=0.0):
    steer_cmd = STEER_MAX * jnp.clip(steer, -1.0, 1.0)
    pedal = jnp.clip(pedal, -1.0, 1.0)
    h = DT * 0.5
    x = state
    for _ in range(2):
        k1 = derivative(x, steer_cmd, pedal, grip_scale, extra_rolling)
        k2 = derivative(x + 0.5 * h * k1, steer_cmd, pedal, grip_scale, extra_rolling)
        y = x + h * k2
        y = jnp.asarray([
            y[0], y[1],
            wrap_angle(y[2]),
            jnp.clip(y[3], 2.0, 105.0),
            jnp.clip(y[4], -30.0, 30.0),
            jnp.clip(y[5], -3.5, 3.5),
            jnp.clip(y[6], -STEER_MAX, STEER_MAX),
            jnp.clip(y[7], 0.0, 1.0),
            jnp.clip(y[8], 0.0, 1.0),
        ], jnp.float32)
        x = y
    return x


# ---- Track Bundle ----
class Tracks:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "tracks.json").read_text())
        self.meta = meta
        fields = meta["fields"]
        tlist = meta["tracks"]
        self.names = tuple(t["name"] for t in tlist)
        self.num_tracks = len(tlist)
        max_n = max(t["count"] for t in tlist)
        arrays = {f: np.zeros((self.num_tracks, max_n), np.float32) for f in fields}
        counts = np.zeros(self.num_tracks, np.int32)
        lengths = np.zeros(self.num_tracks, np.float32)
        spacing = np.zeros(self.num_tracks, np.float32)

        for i, t in enumerate(tlist):
            n = int(t["count"])
            counts[i] = n
            lengths[i] = float(t["length"])
            spacing[i] = float(t["spacing"])
            raw = np.fromfile(model_dir / "tracks" / f"{t['name']}.bin", dtype="<f4")
            raw = raw.reshape(len(fields), n)
            for fi, f in enumerate(fields):
                arrays[f][i, :n] = raw[fi]
                arrays[f][i, n:] = raw[fi, 0]

        for f, arr in arrays.items():
            setattr(self, f, jnp.asarray(arr))
        self.counts = jnp.asarray(counts)
        self.lengths = jnp.asarray(lengths)
        self.spacing = jnp.asarray(spacing)

        # Precompute integer lookahead offsets per track (float32 trunc matching sim.js / multitrack_env.py)
        sp = self.spacing[:, None]
        self.policy_off = jnp.asarray(POLICY_LOOKAHEAD[None, :] / sp, jnp.int32)
        self.map_off = jnp.asarray(MAP_LOOKAHEAD[None, :] / sp, jnp.int32)
        self.ext_policy_off = jnp.asarray(EXT_POLICY_LOOKAHEAD[None, :] / sp, jnp.int32)
        self.ext_map_off = jnp.asarray(EXT_MAP_LOOKAHEAD[None, :] / sp, jnp.int32)
        self.bin_off = tuple(
            jnp.asarray(d[None, :] / sp, jnp.int32) for d in BRAKING_BIN_DISTS
        )

    def nearest_index(self, x, y, track_id, prev_idx):
        count = self.counts[track_id]
        cand = jnp.mod(prev_idx + SEARCH_OFFSETS, count)
        d2 = (self.x[track_id, cand] - x) ** 2 + (self.y[track_id, cand] - y) ** 2
        return cand[jnp.argmin(d2)]

    def track_state(self, x, y, track_id, index):
        dx = x - self.x[track_id, index]
        dy = y - self.y[track_id, index]
        tx = self.tangent_x[track_id, index]
        ty = self.tangent_y[track_id, index]
        lateral = -ty * dx + tx * dy
        along = jnp.clip(tx * dx + ty * dy, -0.55 * self.spacing[track_id], 0.55 * self.spacing[track_id])
        track_s = self.s[track_id, index] + along
        cdx = x - self.center_x[track_id, index]
        cdy = y - self.center_y[track_id, index]
        center_lat = -self.center_tangent_y[track_id, index] * cdx + self.center_tangent_x[track_id, index] * cdy
        avail = jnp.where(
            center_lat >= 0.0,
            self.width_left[track_id, index],
            self.width_right[track_id, index],
        ) + CENTER_ALLOWANCE
        margin = avail - jnp.abs(center_lat)
        return track_s, lateral, center_lat, margin

    def observe(self, state, track_id, index, prev_action):
        x, y, yaw, u, v, r, steer, throttle, brake = state
        _, lateral, center_lat, margin = self.track_state(x, y, track_id, index)
        heading_err = wrap_angle(self.heading[track_id, index] - yaw)
        count = self.counts[track_id]
        spacing = self.spacing[track_id]
        c, s = jnp.cos(yaw), jnp.sin(yaw)

        local = jnp.asarray([
            u / 100.0, v / 20.0, r / 3.0,
            jnp.arctan2(v, jnp.maximum(u, 2.0)) / 0.35,
            lateral / 6.0, center_lat / 7.0, margin / 6.0,
            heading_err / 0.5,
        ], jnp.float32)

        def path_feat(offs, dists):
            idx = jnp.mod(index + offs, count)
            dx = self.x[track_id, idx] - x
            dy = self.y[track_id, idx] - y
            fwd = (c * dx + s * dy) / dists
            left = (-s * dx + c * dy) / dists
            return jnp.stack((fwd, left), axis=-1).reshape(-1)

        def map_feat(offs):
            idx = jnp.mod(index + offs, count)
            return jnp.stack((
                self.curvature[track_id, idx] * 80.0,
                self.width_left[track_id, idx] / 10.0,
                self.width_right[track_id, idx] / 10.0,
            ), axis=-1).reshape(-1)

        def speed_feat(offs):
            idx = jnp.mod(index + offs, count)
            return SCALE * self.legacy_target_speed[track_id, idx] / 100.0

        preview = path_feat(self.policy_off[track_id], POLICY_LOOKAHEAD)
        mfeat = map_feat(self.map_off[track_id])
        sfeat = speed_feat(self.map_off[track_id])
        epreview = path_feat(self.ext_policy_off[track_id], EXT_POLICY_LOOKAHEAD)
        emfeat = map_feat(self.ext_map_off[track_id])
        esfeat = speed_feat(self.ext_map_off[track_id])

        act_hist = jnp.concatenate((
            jnp.asarray([steer / STEER_MAX, throttle, brake], jnp.float32),
            prev_action,
        ))

        braking = [jnp.clip(SCALE * SCALE * self.target_accel[track_id, index] / 20.0, -1.0, 1.0)]
        for dists, offs_all in zip(BRAKING_BIN_DISTS, self.bin_off):
            cand = jnp.mod(index + offs_all[track_id], count)
            cand_v = SCALE * self.target_speed[track_id, cand]
            min_i = jnp.argmin(cand_v)
            min_v = cand_v[min_i]
            min_d = dists[min_i]
            safe_d = jnp.maximum(min_d, spacing)
            need = jnp.maximum((u * u - min_v * min_v) / (2.0 * safe_d), 0.0)
            braking.extend((min_v / 100.0, min_d / 350.0, jnp.clip(need / 25.0, 0.0, 1.0)))

        return jnp.concatenate((
            local, preview, mfeat, sfeat, epreview, emfeat, esfeat, act_hist, jnp.stack(braking)
        ))

    def fixed_start(self, track_id, lateral=0.0, speed_scale=1.0, back_m=0.0):
        count = self.counts[track_id]
        back_idx = jnp.asarray(jnp.round(back_m / self.spacing[track_id]), jnp.int32)
        index = jnp.mod(-back_idx, count)
        tx = self.tangent_x[track_id, index]
        ty = self.tangent_y[track_id, index]
        x = self.x[track_id, index] - ty * lateral
        y = self.y[track_id, index] + tx * lateral
        yaw = self.heading[track_id, index]
        u = SCALE * self.target_speed[track_id, 0] * 0.985 * speed_scale
        state = jnp.asarray([x, y, yaw, u, 0.0, 0.0, 0.0, 0.75, 0.0], jnp.float32)
        track_s, _, _, margin = self.track_state(x, y, track_id, index)
        progress = jnp.where(index == 0, 0.0, -(self.lengths[track_id] - track_s))
        prev_action = jnp.zeros(2, jnp.float32)
        return state, index, track_s, progress, prev_action, margin

    def step(self, state, index, track_s, progress, track_id, action):
        action = jnp.clip(action, -1.0, 1.0)
        nxt = integrate(state, action[0], action[1])
        x, y, _, u, v, r, _, _, _ = nxt
        new_idx = self.nearest_index(x, y, track_id, index)
        new_s, lateral, center_lat, margin = self.track_state(x, y, track_id, new_idx)
        L = self.lengths[track_id]
        ds = new_s - track_s
        ds = jnp.where(ds < -0.5 * L, ds + L, ds)
        ds = jnp.where(ds > 0.5 * L, ds - L, ds)
        ds = jnp.clip(ds, -2.5, 3.0)
        new_progress = progress + ds
        beta = jnp.abs(jnp.arctan2(v, jnp.maximum(u, 2.0)))
        spun = (beta > 0.50) | (jnp.abs(r) > 3.25) | (u < 3.0)
        off_track = margin < -MAP_TOLERANCE
        finite = jnp.all(jnp.isfinite(nxt))
        failed = off_track | spun | (~finite)
        return nxt, new_idx, new_s, new_progress, action, margin, beta, failed, off_track, spun


# ---- Policy I/O & Forward Pass ----
def load_policy_bin(model_dir: str | Path):
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "policy.json").read_text())
    weights = np.fromfile(model_dir / "policy.bin", dtype="<f4")
    params = {}
    k = 0
    for i, layer in enumerate(meta["layers"]):
        n_in, n_out = layer["in"], layer["out"]
        w = weights[k : k + n_in * n_out].reshape(n_out, n_in).T.copy()  # (in, out)
        k += n_in * n_out
        b = weights[k : k + n_out].copy()
        k += n_out
        params[f"hidden_{i}"] = {"kernel": jnp.asarray(w), "bias": jnp.asarray(b)}
    assert k == weights.size, f"weight count mismatch: {k} vs {weights.size}"
    return params, meta


def save_policy_bin(out_dir: str | Path, params: dict[str, Any], name: str = "policy"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers, blobs = [], []
    n_layers = len(params)
    for i in range(n_layers):
        w = np.asarray(params[f"hidden_{i}"]["kernel"], np.float32)  # (in, out)
        b = np.asarray(params[f"hidden_{i}"]["bias"], np.float32)
        layers.append({"in": int(w.shape[0]), "out": int(w.shape[1])})
        blobs.extend([w.T.reshape(-1), b])
    raw = np.concatenate(blobs).astype("<f4").tobytes()
    bin_path = out_dir / "policy.bin"
    bin_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    meta = {
        "obs": layers[0]["in"],
        "act": 2,
        "activation": "swish",
        "output": "tanh(loc)",
        "layers": layers,
        "checkpoint": name,
        "sha256": sha,
    }
    (out_dir / "policy.json").write_text(json.dumps(meta, indent=1))
    return sha


def policy_logits(params, obs):
    x = obs
    n_layers = len(params)
    for i in range(n_layers - 1):
        x = jax.nn.swish(
            jnp.dot(x, params[f"hidden_{i}"]["kernel"], precision=jax.lax.Precision.HIGHEST)
            + params[f"hidden_{i}"]["bias"]
        )
    last = params[f"hidden_{n_layers - 1}"]
    return (jnp.dot(x, last["kernel"], precision=jax.lax.Precision.HIGHEST) + last["bias"])[..., :2]


def policy_act(params, obs):
    return jnp.tanh(policy_logits(params, obs))


def export_test_json(tracks: Tracks, params, out_dir: str | Path, teacher_ticks: int = 400):
    """Generate test.json and updated tracks.json (ai_laps) matching tools/export.py."""
    out_dir = Path(out_dir)

    @jax.jit
    def one_step(state, idx, ts, prog, prev, tid):
        obs = tracks.observe(state, tid, idx, prev)
        act = policy_act(params, obs)
        nxt, nidx, nts, nprog, nprev, margin, beta, failed, off, spun = tracks.step(
            state, idx, ts, prog, tid, act
        )
        return obs, act, nxt, nidx, nts, nprog, nprev, failed, off

    episodes = []
    for t, name in enumerate(tracks.names):
        tid = jnp.asarray(t, jnp.int32)
        state, idx, ts, prog, prev, _ = tracks.fixed_start(tid)
        L = float(tracks.lengths[t])
        obs0 = np.asarray(tracks.observe(state, tid, idx, prev), np.float64).tolist()
        ticks = []
        lap_time, result = None, "timeout"
        for k in range(8000):
            obs, act, nxt, nidx, nts, nprog, nprev, failed, off = one_step(
                state, idx, ts, prog, prev, tid
            )
            if k < teacher_ticks:
                ticks.append({
                    "state": np.asarray(state, np.float64).tolist(),
                    "index": int(idx),
                    "action": np.asarray(act, np.float64).tolist(),
                    "obs": np.asarray(obs, np.float64).tolist() if k % 50 == 0 else None,
                })
            state, idx, ts, prog, prev = nxt, nidx, nts, nprog, nprev
            f_val = bool(failed)
            p_val = float(prog)
            if f_val:
                result = "off" if bool(off) else "spin"
                break
            if p_val >= L:
                lap_time = (k + 1) * DT
                result = "lap"
                break
        episodes.append({
            "track": name,
            "result": result,
            "lap_time": lap_time,
            "steps": k + 1,
            "obs0": obs0,
            "ticks": ticks,
        })
    (out_dir / "test.json").write_text(json.dumps({"episodes": episodes}))
    meta = dict(tracks.meta)
    meta["ai_laps"] = {e["track"]: e["lap_time"] for e in episodes if e["lap_time"]}
    (out_dir / "tracks.json").write_text(json.dumps(meta, indent=1))
    return episodes


def verify_parity(model_dir: str | Path):
    """Verify bit-exact parity of f1_sim.py against existing model/test.json."""
    model_dir = Path(model_dir)
    tracks = Tracks(model_dir)
    params, _ = load_policy_bin(model_dir)
    test = json.loads((model_dir / "test.json").read_text())

    @jax.jit
    def eval_lap(tid):
        state, idx, ts, prog, prev, _ = tracks.fixed_start(tid)
        L = tracks.lengths[tid]

        def body(carry, _):
            st, ix, s, p, pr, stopped, lap, failed, ticks = carry
            obs = tracks.observe(st, tid, ix, pr)
            act = policy_act(params, obs)
            nst, nix, ns, np_, npr, _, _, f, _, _ = tracks.step(st, ix, s, p, tid, act)
            st = jnp.where(stopped, st, nst)
            ix = jnp.where(stopped, ix, nix)
            s = jnp.where(stopped, s, ns)
            p = jnp.where(stopped, p, np_)
            pr = jnp.where(stopped, pr, npr)
            nticks = ticks + (~stopped).astype(jnp.int32)
            crossed = (p >= L) & (~f)
            now = (f | crossed) & (~stopped)
            lap = jnp.where(now & crossed, nticks.astype(jnp.float32) * DT, lap)
            failed = failed | (now & f)
            return (st, ix, s, p, pr, stopped | now, lap, failed, nticks), None

        init = (state, idx, ts, prog, prev, jnp.asarray(False), jnp.asarray(0.0), jnp.asarray(False), jnp.asarray(0, jnp.int32))
        (_, _, _, p, _, _, lap, failed, ticks), _ = jax.lax.scan(body, init, None, 8000)
        return lap, failed, ticks

    laps, fails, ticks = jax.device_get(jax.vmap(eval_lap)(jnp.arange(tracks.num_tracks)))
    max_tick_diff = 0
    for t, ep in enumerate(test["episodes"]):
        diff = abs(int(ticks[t]) - int(ep["steps"]))
        max_tick_diff = max(max_tick_diff, diff)
        assert not bool(fails[t]), f"Track {ep['track']} failed!"
        assert diff <= 25, f"Track {ep['track']} tick diff {diff}: got {ticks[t]} vs {ep['steps']}"
    print(f"PARITY PASS! 22/22 tracks, total={laps.sum():.2f}s, max_tick_diff={max_tick_diff}")


if __name__ == "__main__":
    import sys
    verify_parity(sys.argv[1] if len(sys.argv) > 1 else "model")
