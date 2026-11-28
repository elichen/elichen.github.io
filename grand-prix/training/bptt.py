"""Direct Differentiable Analytic Policy Optimization (Truncated-Decay BPTT)
on the 73-input F1 MLP across all 22 circuits simultaneously.

Uses exact physics Jacobians through f1_sim.py with per-step custom-VJP gradient
decay on the rollout carry to eliminate Lyapunov gradient explosion while preserving
multi-second braking + entry + apex + exit credit assignment. Designed to run fast
on TPU v5e-1 (or GPU) as a smoothing / safety / rejoin pre-stage before es_turbo.py.
"""
import argparse
import json
import time
from pathlib import Path

import jax
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

import f1_sim as sim

DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent / "model")


@jax.custom_vjp
def decay_grad(x, rate):
    return x


def _dg_fwd(x, rate):
    return x, rate


def _dg_bwd(rate, g):
    return (jax.tree.map(lambda a: a * rate, g), None)


decay_grad.defvjp(_dg_fwd, _dg_bwd)


def build_eval_suite(tracks: sim.Tracks, heldout: sim.Tracks | None):
    T = tracks.num_tracks

    # Deterministic 30 random starts per track matching tools/robust.mjs (660 laps)
    seed = 12345
    def rand():
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return seed / (2 ** 32)

    r_tid, r_lat, r_back, r_spd = [], [], [], []
    for t in range(T):
        for _ in range(30):
            r_tid.append(t)
            r_lat.append(rand() * 2.0 - 1.0)
            r_back.append(rand() * 30.0)
            r_spd.append(0.90 + 0.18 * rand())
    R_TID = jnp.asarray(r_tid, jnp.int32)
    R_LAT = jnp.asarray(r_lat, jnp.float32)
    R_BACK = jnp.asarray(r_back, jnp.float32)
    R_SPD = jnp.asarray(r_spd, jnp.float32)

    # 88 mid-track 18 m/s rejoins (4 per track, matching race.js waitOut)
    j_tid, j_idx = [], []
    for t in range(T):
        c = int(tracks.counts[t])
        for frac in (0.0, 0.25, 0.5, 0.75):
            j_tid.append(t)
            j_idx.append(int(frac * c))
    J_TID = jnp.asarray(j_tid, jnp.int32)
    J_IDX = jnp.asarray(j_idx, jnp.int32)

    @jax.jit
    def eval_3lap(p):
        def one(tid):
            st, ix, s, prog, prev, _ = tracks.fixed_start(tid)
            L = tracks.lengths[tid]
            def body(carry, _):
                st, ix, s, prog, prev, failed, min_m, max_b, jit_s, ticks, l1, l2, l3 = carry
                obs = tracks.observe(st, tid, ix, prev)
                act = sim.policy_act(p, obs)
                nst, nix, ns, nprog, nprev, m, b, f, _, _ = tracks.step(st, ix, s, prog, tid, act)
                alive = (~failed) & (prog < 3.0 * L)
                st = jnp.where(alive, nst, st)
                ix = jnp.where(alive, nix, ix)
                s = jnp.where(alive, ns, s)
                prog = jnp.where(alive, nprog, prog)
                prev_old = prev
                prev = jnp.where(alive, nprev, prev)
                nticks = ticks + alive.astype(jnp.int32)
                t_now = nticks.astype(jnp.float32) * sim.DT
                failed = failed | (alive & f)
                min_m = jnp.where(alive, jnp.minimum(min_m, m), min_m)
                max_b = jnp.where(alive, jnp.maximum(max_b, b), max_b)
                jit_s = jit_s + jnp.where(alive, jnp.abs(act[0] - prev_old[0]), 0.0)
                l1 = jnp.where((l1 == 0) & (prog >= L) & (~failed), t_now, l1)
                l2 = jnp.where((l2 == 0) & (prog >= 2.0 * L) & (~failed), t_now - l1, l2)
                l3 = jnp.where((l3 == 0) & (prog >= 3.0 * L) & (~failed), t_now - l1 - l2, l3)
                return (st, ix, s, prog, prev, failed, min_m, max_b, jit_s, nticks, l1, l2, l3), None
            init = (st, ix, s, prog, prev, jnp.asarray(False), jnp.asarray(99.0), jnp.asarray(0.0),
                    jnp.asarray(0.0), jnp.asarray(0, jnp.int32), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
            (_, _, _, _, _, failed, min_m, max_b, jit_s, ticks, l1, l2, l3), _ = jax.lax.scan(body, init, None, 16500)
            return l1, l2, l3, failed, min_m, max_b, jit_s / jnp.maximum(ticks, 1)
        return jax.vmap(one)(jnp.arange(T))

    @jax.jit
    def eval_robust(p):
        def one(tid, lat, back, spd):
            st, ix, s, prog, prev, _ = tracks.fixed_start(tid, lateral=lat, speed_scale=spd, back_m=back)
            goal = prog + tracks.lengths[tid]
            def body(carry, _):
                st, ix, s, prog, prev, failed, done = carry
                obs = tracks.observe(st, tid, ix, prev)
                act = sim.policy_act(p, obs)
                nst, nix, ns, nprog, nprev, _, _, f, _, _ = tracks.step(st, ix, s, prog, tid, act)
                alive = (~failed) & (~done)
                st = jnp.where(alive, nst, st)
                ix = jnp.where(alive, nix, ix)
                s = jnp.where(alive, ns, s)
                prog = jnp.where(alive, nprog, prog)
                prev = jnp.where(alive, nprev, prev)
                failed = failed | (alive & f)
                done = done | (alive & (prog >= goal) & (~f))
                return (st, ix, s, prog, prev, failed, done), None
            init = (st, ix, s, prog, prev, jnp.asarray(False), jnp.asarray(False))
            (_, _, _, _, _, failed, done), _ = jax.lax.scan(body, init, None, 6500)
            return done & (~failed)
        return jax.vmap(one)(R_TID, R_LAT, R_BACK, R_SPD)

    @jax.jit
    def eval_rejoin(p):
        def one(tid, idx):
            st = jnp.asarray([
                tracks.x[tid, idx], tracks.y[tid, idx], tracks.heading[tid, idx],
                18.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ], jnp.float32)
            s = tracks.s[tid, idx]
            prog = jnp.asarray(0.0, jnp.float32)
            prev = jnp.zeros(2, jnp.float32)
            def body(carry, _):
                st, ix, s, prog, prev, failed = carry
                obs = tracks.observe(st, tid, ix, prev)
                act = sim.policy_act(p, obs)
                nst, nix, ns, nprog, nprev, _, _, f, _, _ = tracks.step(st, ix, s, prog, tid, act)
                alive = (~failed) & (prog < 1500.0)
                st = jnp.where(alive, nst, st)
                ix = jnp.where(alive, nix, ix)
                s = jnp.where(alive, ns, s)
                prog = jnp.where(alive, nprog, prog)
                prev = jnp.where(alive, nprev, prev)
                failed = failed | (alive & f)
                return (st, ix, s, prog, prev, failed), None
            (_, _, _, _, _, failed), _ = jax.lax.scan(body, (st, idx, s, prog, prev, jnp.asarray(False)), None, 1500)
            return ~failed
        return jax.vmap(one)(J_TID, J_IDX)

    eval_heldout = None
    if heldout is not None:
        @jax.jit
        def _eval_ho(p):
            def one(tid):
                st, ix, s, prog, prev, _ = heldout.fixed_start(tid)
                L = heldout.lengths[tid]
                def body(carry, _):
                    st, ix, s, prog, prev, failed, ticks, l1, l2 = carry
                    obs = heldout.observe(st, tid, ix, prev)
                    act = sim.policy_act(p, obs)
                    nst, nix, ns, nprog, nprev, _, _, f, _, _ = heldout.step(st, ix, s, prog, tid, act)
                    alive = (~failed) & (prog < 2.0 * L)
                    st = jnp.where(alive, nst, st)
                    ix = jnp.where(alive, nix, ix)
                    s = jnp.where(alive, ns, s)
                    prog = jnp.where(alive, nprog, prog)
                    prev = jnp.where(alive, nprev, prev)
                    nticks = ticks + alive.astype(jnp.int32)
                    t_now = nticks.astype(jnp.float32) * sim.DT
                    failed = failed | (alive & f)
                    l1 = jnp.where((l1 == 0) & (prog >= L) & (~failed), t_now, l1)
                    l2 = jnp.where((l2 == 0) & (prog >= 2.0 * L) & (~failed), t_now - l1, l2)
                    return (st, ix, s, prog, prev, failed, nticks, l1, l2), None
                init = (st, ix, s, prog, prev, jnp.asarray(False), jnp.asarray(0, jnp.int32),
                        jnp.asarray(0.0), jnp.asarray(0.0))
                (_, _, _, prog, _, failed, _, l1, l2), _ = jax.lax.scan(body, init, None, 11000)
                return l1, l2, failed, prog
            return jax.vmap(one)(jnp.arange(heldout.num_tracks))
        eval_heldout = _eval_ho

    def run_all(p, full=True):
        l1, l2, l3, fails, min_m, max_b, jit_s = jax.device_get(eval_3lap(p))
        res = {
            "l1": float(l1.sum()),
            "l2": float(l2.sum()),
            "l3": float(l3.sum()),
            "fails3": int(fails.sum()),
            "min_margin": float(min_m.min()),
            "max_beta": float(max_b.max()),
            "steer_jit": float(jit_s.mean()),
            "per_track_l1": [float(x) for x in l1],
            "per_track_l2": [float(x) for x in l2],
            "per_track_min_m": [float(x) for x in min_m],
        }
        if full:
            rob = jax.device_get(eval_robust(p))
            rej = jax.device_get(eval_rejoin(p))
            res["robust_ok"] = int(rob.sum())
            res["rejoin_ok"] = int(rej.sum())
            if eval_heldout is not None:
                hl1, hl2, hf, hp = jax.device_get(eval_heldout(p))
                res["heldout"] = [
                    {"track": heldout.names[i], "l1": float(hl1[i]), "l2": float(hl2[i]),
                     "failed": bool(hf[i]), "progress": float(hp[i])}
                    for i in range(heldout.num_tracks)
                ]
        return res

    return run_all


def fmt_heldout(ev):
    parts = []
    for h in ev.get("heldout", []):
        if h["failed"]:
            parts.append(f"{h['track']}=FAIL@{int(h['progress'])}")
        else:
            parts.append(f"{h['track']}={h['l1']:.1f}/{h['l2']:.1f}")
    return " ".join(parts)


def soft_hinge(x, scale=0.25):
    """Quadratic for small violations x>0, linear (bounded grad) for large x."""
    z = jax.nn.relu(x)
    return (scale * scale) * (jnp.sqrt(1.0 + (z / scale) ** 2) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--heldout", default=None, help="Optional directory with held-out tracks")
    ap.add_argument("--init", default=None, help="Optional policy dir to start from (defaults to --model)")
    ap.add_argument("--out", default="runs/bptt")
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--gamma", type=float, default=0.988)
    ap.add_argument("--batch-per-track", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lr-end", type=float, default=1e-5)
    ap.add_argument("--margin-target", type=float, default=0.16)
    ap.add_argument("--margin-weight", type=float, default=1200.0)
    ap.add_argument("--beta-max", type=float, default=0.30)
    ap.add_argument("--beta-weight", type=float, default=1200.0)
    ap.add_argument("--smooth-steer", type=float, default=8.0)
    ap.add_argument("--smooth-pedal", type=float, default=0.4)
    ap.add_argument("--prog-weight", type=float, default=8.0)
    ap.add_argument("--refresh-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracks = sim.Tracks(args.model)
    heldout = sim.Tracks(args.heldout) if args.heldout and Path(args.heldout).exists() else None
    init_dir = args.init or args.model
    params, _ = sim.load_policy_bin(init_dir)
    T = tracks.num_tracks
    B = T * args.batch_per_track
    print(f"BPTT: T={T}, B={B}, H={args.horizon} ({args.horizon*0.02:.1f}s), "
          f"gamma={args.gamma}, lr={args.lr}->{args.lr_end}, margin_tgt={args.margin_target}", flush=True)

    run_eval = build_eval_suite(tracks, heldout)

    # Reference speed array for exact local time-equivalent progress dtau = ds / u_ref
    u_ref_arr = jnp.maximum(tracks.target_speed, 16.0)

    # Collect 2-lap on-policy trajectory buffer (T, N_BUF, ...)
    N_BUF = 4000

    @jax.jit
    def collect_buffer(p):
        def one(tid):
            st, ix, s, prog, prev, _ = tracks.fixed_start(tid)
            def body(carry, _):
                st, ix, s, prog, prev = carry
                min_m = jnp.asarray(99.0)
                max_b = jnp.asarray(0.0)
                crashed = jnp.asarray(False)
                for _ in range(2):
                    obs = tracks.observe(st, tid, ix, prev)
                    act = sim.policy_act(p, obs)
                    nst, nix, ns, nprog, nprev, m, b, f, _, _ = tracks.step(st, ix, s, prog, tid, act)
                    min_m = jnp.minimum(min_m, m)
                    max_b = jnp.maximum(max_b, b)
                    crashed = crashed | f
                    rst, rix, rs, rprog, rprev, _ = tracks.fixed_start(tid)
                    st = jnp.where(f, rst, nst)
                    ix = jnp.where(f, rix, nix)
                    s = jnp.where(f, rs, ns)
                    prog = jnp.where(f, rprog, nprog)
                    prev = jnp.where(f, rprev, nprev)
                danger = jnp.where(crashed, 100.0, jax.nn.relu(0.35 - min_m) * 4.0 + jax.nn.relu(max_b - 0.25) * 4.0)
                return (st, ix, s, prog, prev), (st, ix, s, prev, danger)
            _, traj = jax.lax.scan(body, (st, ix, s, prog, prev), None, N_BUF)
            return traj
        return jax.vmap(one)(jnp.arange(T))

    def sample_starts(buf, key):
        buf_st, buf_ix, buf_s, buf_prev, buf_danger = buf
        tids = jnp.repeat(jnp.arange(T, dtype=jnp.int32), args.batch_per_track)
        slot_ids = jnp.tile(jnp.arange(args.batch_per_track, dtype=jnp.int32), T)
        keys = jax.random.split(key, B)

        def make_one(tid, slot, k):
            k1, k2, k3, k4, k5 = jax.random.split(k, 5)
            # Slot 0: mine the single most dangerous corner on this track (2.6s earlier)
            worst_i = jnp.argmax(buf_danger[tid])
            mine_i = jnp.maximum(worst_i - 65, 0)
            # Slot 1: danger-weighted sample (2.4s earlier)
            logits_d = buf_danger[tid] * 2.0
            d_i = jnp.maximum(jax.random.categorical(k1, logits_d) - 60, 0)
            # Other slots: uniform across 2-lap trajectory
            u_i = jax.random.randint(k2, (), 0, N_BUF)
            bi = jnp.where(slot == 0, mine_i, jnp.where(slot == 1, d_i, u_i))

            st0 = buf_st[tid, bi]
            ix0 = buf_ix[tid, bi]
            prev0 = buf_prev[tid, bi]

            # Perturbed on-policy start + trail-braking oversteer injection on slot 5
            u_noise = jax.random.uniform(k3, (5,), minval=-1.0, maxval=1.0)
            tx = tracks.tangent_x[tid, ix0]
            ty = tracks.tangent_y[tid, ix0]
            lat_shift = 0.9 * u_noise[0]
            px = st0[0] - ty * lat_shift
            py = st0[1] + tx * lat_shift
            _, _, _, m_check = tracks.track_state(px, py, tid, ix0)
            lat_shift = jnp.where(m_check > 0.30, lat_shift, 0.0)
            st_pert = st0.at[0].set(st0[0] - ty * lat_shift)
            st_pert = st_pert.at[1].set(st0[1] + tx * lat_shift)
            st_pert = st_pert.at[2].set(sim.wrap_angle(st0[2] + 0.035 * u_noise[1]))
            st_pert = st_pert.at[3].set(jnp.clip(st0[3] * (1.00 + 0.08 * u_noise[2]), 12.0, 96.0))
            is_tb = (slot == 5)
            st_tb = st0.at[3].set(jnp.clip(st0[3] * (1.06 + 0.06 * jnp.abs(u_noise[2])), 25.0, 95.0))
            st_tb = st_tb.at[4].set(st0[4] + 2.5 * u_noise[3])
            st_tb = st_tb.at[5].set(jnp.clip(st0[5] + 0.5 * u_noise[4], -2.0, 2.0))
            st_tb = st_tb.at[7].set(0.0).at[8].set(0.85)
            st_pert = jnp.where(is_tb, st_tb, st_pert)

            # Start-line random start (matching tools/robust.mjs)
            r_u = jax.random.uniform(k4, (3,))
            st_rob, ix_rob, _, _, prev_rob, _ = tracks.fixed_start(
                tid, lateral=r_u[0] * 2.2 - 1.1, speed_scale=0.88 + 0.22 * r_u[1], back_m=r_u[2] * 30.0
            )

            # Mid-track 18 m/s rejoin start (matching race.js waitOut)
            r_ix = jax.random.randint(k5, (), 0, tracks.counts[tid])
            st_rej = jnp.asarray([
                tracks.x[tid, r_ix], tracks.y[tid, r_ix], tracks.heading[tid, r_ix],
                18.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ], jnp.float32)
            prev_rej = jnp.zeros(2, jnp.float32)

            st = jnp.where(slot <= 2, st0,
                 jnp.where(slot <= 5, st_pert,
                 jnp.where(slot == 6, st_rob, st_rej)))
            ix = jnp.where(slot <= 5, ix0,
                 jnp.where(slot == 6, ix_rob, r_ix))
            prev = jnp.where(slot <= 5, prev0,
                   jnp.where(slot == 6, prev_rob, prev_rej))
            ts, _, _, _ = tracks.track_state(st[0], st[1], tid, ix)
            return tid, st, ix, ts, prev

        return jax.vmap(make_one)(tids, slot_ids, keys)

    schedule = optax.cosine_decay_schedule(args.lr, args.iters, alpha=args.lr_end / args.lr)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(schedule, weight_decay=1e-5))

    def rollout_loss(p, tid, st0, ix0, ts0, prev0, prog_w, smooth_s):
        def step_fn(carry, t_idx):
            st, ix, s, prev, dead_ticks = carry
            st_d = decay_grad(st, args.gamma)
            s_d = decay_grad(s, args.gamma)
            prev_d = decay_grad(prev, args.gamma)
            obs = tracks.observe(st_d, tid, ix, prev_d)
            act = sim.policy_act(p, obs)
            nst, nix, ns, nprog, nprev, margin, beta, failed, _, _ = tracks.step(st_d, ix, s_d, 0.0, tid, act)
            ds = nprog

            u_ref = jax.lax.stop_gradient(u_ref_arr[tid, nix])
            dtau = ds / u_ref
            dtau_rate = dtau / sim.DT
            is_dead = (dead_ticks > 0) | failed
            ndead_ticks = jnp.where(is_dead, dead_ticks + 1, 0)
            active_pen = (ndead_ticks <= 12).astype(jnp.float32)

            m_pen = soft_hinge(args.margin_target - margin, 0.25)
            m_hard = soft_hinge(0.02 - margin, 0.20)
            b_pen = soft_hinge(beta - args.beta_max, 0.15)
            b_hard = soft_hinge(beta - 0.42, 0.10)
            y_pen = soft_hinge(jnp.abs(nst[5]) - 2.7, 0.5)
            low_u_pen = soft_hinge(8.0 - nst[3], 4.0) / 16.0

            da_s = act[0] - prev_d[0]
            da_p = act[1] - prev_d[1]
            smooth_pen = smooth_s * (da_s * da_s) + args.smooth_pedal * (da_p * da_p)

            prog_mask = jnp.where((t_idx < args.horizon - 90) & (~is_dead), 1.0, 0.0)
            prog_term = -prog_w * prog_mask * dtau_rate
            safe_term = active_pen * (
                args.margin_weight * (m_pen + 6.0 * m_hard)
                + args.beta_weight * (b_pen + 6.0 * b_hard + y_pen + low_u_pen)
            )
            sm_term = active_pen * smooth_pen
            return (nst, nix, ns, nprev, ndead_ticks), (prog_term, safe_term, sm_term, dtau * (~is_dead), m_pen * active_pen, b_pen * active_pen, (da_s * da_s) * (~is_dead))

        body = jax.checkpoint(step_fn)
        (st_end, ix_end, _, _, dead_end), (progs, safes, sms, dtaus, mpens, bpens, jits) = jax.lax.scan(
            body, (st0, ix0, ts0, prev0, jnp.asarray(0, jnp.int32)), jnp.arange(args.horizon)
        )
        v_cap = jax.lax.stop_gradient(jnp.minimum(tracks.target_speed[tid, ix_end] * 1.30, 96.0))
        term_over = jnp.where(dead_end == 0, 0.25 * soft_hinge(st_end[3] - v_cap, 5.0), 0.0)
        # Sum safety penalties over time so brief corner violations are never diluted by straight ticks
        total_loss = jnp.mean(progs) + jnp.sum(safes) + jnp.mean(sms) + term_over
        return (
            total_loss,
            (jnp.sum(dtaus), jnp.sum(mpens), jnp.sum(bpens), jnp.sqrt(jnp.mean(jits))),
        )

    @jax.jit
    def train_step(p, opt_state, buf, key, prog_w, smooth_s):
        tids, st0, ix0, ts0, prev0 = sample_starts(buf, key)

        def batch_loss(p):
            vals, aux = jax.vmap(lambda t, s, i, ts, pr: rollout_loss(p, t, s, i, ts, pr, prog_w, smooth_s))(
                tids, st0, ix0, ts0, prev0
            )
            return jnp.mean(vals), jax.tree.map(jnp.mean, aux)

        (loss, aux), grads = jax.value_and_grad(batch_loss, has_aux=True)(p)
        gflat, _ = ravel_pytree(grads)
        gnorm = jnp.linalg.norm(gflat)
        finite = jnp.all(jnp.isfinite(gflat))
        updates, new_state = opt.update(grads, opt_state, p)
        new_p = optax.apply_updates(p, updates)
        p_out = jax.tree.map(lambda a, b: jnp.where(finite, a, b), new_p, p)
        s_out = jax.tree.map(lambda a, b: jnp.where(finite, a, b), new_state, opt_state)
        return p_out, s_out, loss, aux, gnorm, finite

    base = run_eval(params, full=True)
    print(f"BASE: L1={base['l1']:.2f}s L2={base['l2']:.2f}s L3={base['l3']:.2f}s "
          f"fails3={base['fails3']} rob={base['robust_ok']}/660 rej={base['rejoin_ok']}/88 "
          f"minM={base['min_margin']:.3f}m maxB={base['max_beta']:.3f} jit={base['steer_jit']:.4f}", flush=True)
    if "heldout" in base:
        print(f"  HELDOUT: {fmt_heldout(base)}", flush=True)

    opt_state = opt.init(params)
    buf = collect_buffer(params)
    key = jax.random.PRNGKey(args.seed)

    best_score = 1e9
    best_params = params
    history = []
    t_start = time.time()

    for it in range(1, args.iters + 1):
        if it > 1 and (it - 1) % args.refresh_every == 0:
            buf = collect_buffer(params)
        key, k = jax.random.split(key)
        t0 = time.time()
        frac = (it - 1) / max(args.iters - 1, 1)
        prog_w = jnp.asarray(args.prog_weight * (1.0 + 0.6 * frac), jnp.float32)
        smooth_s = jnp.asarray(args.smooth_steer * (1.0 - 0.5 * frac), jnp.float32)
        params, opt_state, loss, aux, gnorm, finite = train_step(params, opt_state, buf, k, prog_w, smooth_s)
        jax.block_until_ready(loss)
        dtau, mpen, bpen, jit_rms = [float(x) for x in aux]

        if it == 1 or it % 10 == 0:
            print(f"it={it:4d} ({time.time()-t0:.2f}s, tot={time.time()-t_start:.0f}s) "
                  f"loss={float(loss):7.4f} dtau={dtau:5.2f}s mpen={mpen:.5f} bpen={bpen:.5f} "
                  f"jit={jit_rms:.4f} |g|={float(gnorm):.2e} ok={bool(finite)}", flush=True)

        if it % args.eval_every == 0 or it == args.iters:
            ev = run_eval(params, full=True)
            ho_str = fmt_heldout(ev)
            ho_suffix = f" | HO: {ho_str}" if ho_str else ""
            print(f"  EVAL it={it:4d}: L1={ev['l1']:.2f}s L2={ev['l2']:.2f}s L3={ev['l3']:.2f}s "
                  f"fails3={ev['fails3']} rob={ev['robust_ok']}/660 rej={ev['rejoin_ok']}/88 "
                  f"minM={ev['min_margin']:.3f}m maxB={ev['max_beta']:.3f} jit={ev['steer_jit']:.4f}{ho_suffix}",
                  flush=True)
            history.append({"it": it, **ev})
            (out / "history.json").write_text(json.dumps(history, indent=1))
            sim.save_policy_bin(out / f"ckpt_{it:04d}", params, f"bptt_{it:04d}")

            if ev["fails3"] == 0 and ev["robust_ok"] == 660 and ev["rejoin_ok"] >= 86 and ev["min_margin"] > -0.05:
                sc = ev["l1"] + ev["l2"]
                if sc < best_score:
                    best_score = sc
                    best_params = params
                    sim.save_policy_bin(out / "best", best_params, f"bptt_best_{it:04d}")
                    print(f"  >>> NEW BEST SAVED! L1={ev['l1']:.2f}s L2={ev['l2']:.2f}s rob=660/660 rej={ev['rejoin_ok']}/88", flush=True)

    sim.save_policy_bin(out / "final", params, "bptt_final")
    print(f"BPTT DONE in {time.time()-t_start:.0f}s. Best L1+L2={best_score:.2f}s", flush=True)


if __name__ == "__main__":
    main()
