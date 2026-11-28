"""Multi-Lap Robust Evolution Strategies (es_turbo.py) for the 73-input F1 MLP.

Packs all 88 evaluation trajectories per candidate into a single 5,500-tick jax.lax.scan:
  - 22 rolling Lap-1 starts (exact qualifier starts)
  - 22 flying-entry starts (250 m before start/finish at flying speed -> tests Lap-2 T1)
  - 22 fresh randomized starts every generation (common random numbers across candidates)
  - 22 fresh 18 m/s mid-track rejoins every generation (checked over 1,200 m progress)

Uses TensorCore TF32 matmuls (Precision.HIGH) during population screening and exact FP32
(Precision.HIGHEST) for full gating (3-lap eval, 660 random starts, 88 rejoins, optional
held-out circuits). Intended to run on GPU (e.g. Colab L4) from a bptt.py checkpoint.
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

import f1_sim as sim
from bptt import build_eval_suite, fmt_heldout

jax.config.update("jax_default_matmul_precision", "high")

DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent / "model")


def policy_act_fast(params, obs):
    """Batched forward pass (N_cars, 73) -> (N_cars, 2) using fast high matmul precision."""
    x = obs
    n_layers = len(params)
    for i in range(n_layers - 1):
        x = jax.nn.swish(
            jnp.dot(x, params[f"hidden_{i}"]["kernel"], precision=jax.lax.Precision.HIGH)
            + params[f"hidden_{i}"]["bias"]
        )
    last = params[f"hidden_{n_layers - 1}"]
    return jnp.tanh((jnp.dot(x, last["kernel"], precision=jax.lax.Precision.HIGH) + last["bias"])[..., :2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--heldout", default=None, help="Optional directory with held-out tracks")
    ap.add_argument("--init", required=True, help="Initial policy directory (e.g. bptt.py best)")
    ap.add_argument("--out", default="runs/es_turbo")
    ap.add_argument("--generations", type=int, default=600)
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.0014)
    ap.add_argument("--sigma-end", type=float, default=0.00025)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--steps", type=int, default=5500)
    ap.add_argument("--smooth-coef", type=float, default=0.04)
    ap.add_argument("--margin-target", type=float, default=0.02)
    ap.add_argument("--margin-coef", type=float, default=0.08)
    ap.add_argument("--crash-floor", type=float, default=0.74)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracks = sim.Tracks(args.model)
    heldout = sim.Tracks(args.heldout) if args.heldout and Path(args.heldout).exists() else None
    params0, _ = sim.load_policy_bin(args.init)
    flat0, unravel = ravel_pytree(params0)
    T = tracks.num_tracks

    print(f"ES Turbo: {flat0.size:,} weights, pairs={args.pairs} ({2*args.pairs} cands), "
          f"chunk={args.chunk}, sigma={args.sigma}->{args.sigma_end}, lr={args.lr}, "
          f"smooth={args.smooth_coef}, m_tgt={args.margin_target}, m_c={args.margin_coef}", flush=True)

    run_eval = build_eval_suite(tracks, heldout)
    base = run_eval(params0, full=True)
    ho_str = fmt_heldout(base)
    ho_suffix = f" | HO: {ho_str}" if ho_str else ""
    print(f"INIT: L1={base['l1']:.2f}s L2={base['l2']:.2f}s L3={base['l3']:.2f}s "
          f"fails3={base['fails3']} rob={base['robust_ok']}/660 rej={base['rejoin_ok']}/88 "
          f"minM={base['min_margin']:.3f}m maxB={base['max_beta']:.3f} jit={base['steer_jit']:.4f}{ho_suffix}",
          flush=True)

    # Capture flying-lap entry states 250 m before start/finish so Lap 2 runs in parallel with Lap 1
    @jax.jit
    def capture_flying_starts(p):
        def one(tid):
            st, ix, s, prog, prev, _ = tracks.fixed_start(tid)
            L = tracks.lengths[tid]
            target_p = L - 250.0
            def body(carry, _):
                st, ix, s, prog, prev, cap_st, cap_ix, cap_s, cap_prev, captured = carry
                obs = tracks.observe(st, tid, ix, prev)
                act = sim.policy_act(p, obs)
                nst, nix, ns, nprog, nprev, _, _, _, _, _ = tracks.step(st, ix, s, prog, tid, act)
                hit = (~captured) & (nprog >= target_p)
                cap_st = jnp.where(hit, nst, cap_st)
                cap_ix = jnp.where(hit, nix, cap_ix)
                cap_s = jnp.where(hit, ns, cap_s)
                cap_prev = jnp.where(hit, nprev, cap_prev)
                return (nst, nix, ns, nprog, nprev, cap_st, cap_ix, cap_s, cap_prev, captured | hit), None
            init = (st, ix, s, prog, prev, st, ix, s, prev, jnp.asarray(False))
            (_, _, _, _, _, cap_st, cap_ix, cap_s, cap_prev, _), _ = jax.lax.scan(body, init, None, 5500)
            return cap_st, cap_ix, cap_s, cap_prev
        return jax.vmap(one)(jnp.arange(T))

    fly_st, fly_ix, fly_s, fly_prev = capture_flying_starts(params0)
    ref_l1 = jnp.asarray(base["per_track_l1"], jnp.float32)
    ref_l2 = jnp.asarray(base["per_track_l2"], jnp.float32)

    roll_st, roll_ix, roll_s, roll_prog, roll_prev, _ = jax.vmap(tracks.fixed_start)(jnp.arange(T))

    TIDS_88 = jnp.tile(jnp.arange(T, dtype=jnp.int32), 4)
    GOALS_88 = jnp.concatenate([
        tracks.lengths,
        tracks.lengths + 250.0,
        tracks.lengths,
        jnp.full((T,), 1200.0, jnp.float32),
    ])

    def build_init_88(r_lat, r_back, r_spd, j_fracs):
        r_st, r_ix, r_s, r_prog, r_prev, _ = jax.vmap(
            lambda tid, lat, spd, bk: tracks.fixed_start(tid, lateral=lat, speed_scale=spd, back_m=bk)
        )(jnp.arange(T), r_lat, r_spd, r_back)

        def one_rej(tid, frac):
            idx = jnp.asarray(jnp.floor(frac * tracks.counts[tid]), jnp.int32) % tracks.counts[tid]
            st = jnp.asarray([
                tracks.x[tid, idx], tracks.y[tid, idx], tracks.heading[tid, idx],
                18.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ], jnp.float32)
            return st, idx, tracks.s[tid, idx], jnp.asarray(0.0, jnp.float32), jnp.zeros(2, jnp.float32)
        j_st, j_ix, j_s, j_prog, j_prev = jax.vmap(one_rej)(jnp.arange(T), j_fracs)

        st88 = jnp.concatenate([roll_st, fly_st, r_st, j_st], axis=0)
        ix88 = jnp.concatenate([roll_ix, fly_ix, r_ix, j_ix], axis=0)
        s88 = jnp.concatenate([roll_s, fly_s, r_s, j_s], axis=0)
        prog88 = jnp.concatenate([roll_prog, jnp.zeros(T, jnp.float32), jnp.zeros(T, jnp.float32), j_prog], axis=0)
        prev88 = jnp.concatenate([roll_prev, fly_prev, r_prev, j_prev], axis=0)
        return st88, ix88, s88, prog88, prev88

    obs_88 = jax.vmap(tracks.observe, in_axes=(0, 0, 0, 0))
    step_88 = jax.vmap(tracks.step, in_axes=(0, 0, 0, 0, 0, 0))

    def eval_one_cand(flat, init88):
        p = unravel(flat)
        st0, ix0, s0, prog0, prev0 = init88

        def body(carry, _):
            st, ix, s, prog, prev, stopped, t_done, min_m, jit_s, ticks = carry
            obs = obs_88(st, TIDS_88, ix, prev)
            act = policy_act_fast(p, obs)
            nst, nix, ns, nprog, nprev, m, _, f, _, _ = step_88(st, ix, s, prog, TIDS_88, act)
            st = jnp.where(stopped[:, None], st, nst)
            ix = jnp.where(stopped, ix, nix)
            s = jnp.where(stopped, s, ns)
            prog = jnp.where(stopped, prog, nprog)
            prev_old = prev
            prev = jnp.where(stopped[:, None], prev, nprev)
            nticks = ticks + (~stopped).astype(jnp.int32)
            crossed = (prog >= GOALS_88) & (~f)
            now = (f | crossed) & (~stopped)
            t_done = jnp.where(now & crossed, nticks.astype(jnp.float32) * sim.DT, t_done)
            min_m = jnp.where(~stopped, jnp.minimum(min_m, m), min_m)
            jit_s = jit_s + jnp.where(~stopped, jnp.abs(act[:, 0] - prev_old[:, 0]), 0.0)
            return (st, ix, s, prog, prev, stopped | now, t_done, min_m, jit_s, nticks), None

        init = (
            st0, ix0, s0, prog0, prev0,
            jnp.zeros(88, bool), jnp.zeros(88, jnp.float32),
            jnp.full(88, 99.0, jnp.float32), jnp.zeros(88, jnp.float32),
            jnp.zeros(88, jnp.int32),
        )
        (_, _, _, prog, _, _, t_done, min_m, jit_s, ticks), _ = jax.lax.scan(body, init, None, args.steps)
        frac_done = jnp.clip(prog / GOALS_88, 0.0, 1.0)
        mean_jit = jit_s / jnp.maximum(ticks, 1)

        t_roll, d_roll, m_roll, j_roll = t_done[0:T], frac_done[0:T], min_m[0:T], mean_jit[0:T]
        t_fly, d_fly, m_fly, j_fly = t_done[T:2*T], frac_done[T:2*T], min_m[T:2*T], mean_jit[T:2*T]
        t_rand, d_rand = t_done[2*T:3*T], frac_done[2*T:3*T]
        t_rej, d_rej = t_done[3*T:4*T], frac_done[3*T:4*T]

        ref_fly = ref_l2 + 3.1
        cf = args.crash_floor
        s_roll = jnp.where(t_roll > 0, ref_l1 / jnp.maximum(t_roll, 1.0), cf * d_roll)
        s_fly = jnp.where(t_fly > 0, ref_fly / jnp.maximum(t_fly, 1.0), cf * d_fly)
        s_rand = jnp.where(t_rand > 0, ref_l1 / jnp.maximum(t_rand, 1.0), cf * d_rand)
        s_rej = jnp.where(t_rej > 0, 1.0, cf * d_rej)

        min_m_nom = jnp.minimum(m_roll, m_fly)
        m_pen = args.margin_coef * jnp.mean(jax.nn.relu(args.margin_target - min_m_nom))
        j_pen = args.smooth_coef * 0.5 * (jnp.mean(j_roll) + jnp.mean(j_fly))

        fit = (
            0.40 * jnp.mean(s_roll)
            + 0.32 * jnp.mean(s_fly)
            + 0.22 * jnp.mean(s_rand)
            + 0.06 * jnp.mean(s_rej)
            - m_pen
            - j_pen
        )
        ok_rate = jnp.mean((t_done[:3*T] > 0).astype(jnp.float32))
        return fit, ok_rate

    eval_chunk = jax.jit(jax.vmap(eval_one_cand, in_axes=(0, None)))

    def centered_ranks(x):
        r = np.argsort(np.argsort(x))
        return (r / (x.size - 1) - 0.5).astype(np.float32)

    opt = optax.adam(args.lr)
    flat = flat0
    ostate = opt.init(flat)
    key = jax.random.PRNGKey(args.seed)

    best_fast = (base["l1"] + base["l2"]) if (base["fails3"] == 0 and base["robust_ok"] == 660) else 1e9
    best_all = (base["l1"] + base["l2"]) if (base["fails3"] == 0 and base["robust_ok"] == 660 and base["rejoin_ok"] >= 86) else 1e9
    sim.save_policy_bin(out / "best_fast", params0, "init")
    if best_all < 1e8:
        sim.save_policy_bin(out / "best_all", params0, "init")

    log = []
    t_start = time.time()

    for gen in range(1, args.generations + 1):
        t0 = time.time()
        key, k_eps, k_r = jax.random.split(key, 3)
        sigma = args.sigma * (args.sigma_end / args.sigma) ** ((gen - 1) / max(args.generations - 1, 1))

        ru = jax.random.uniform(k_r, (4, T))
        r_lat = ru[0] * 1.4 - 0.7
        r_back = ru[1] * 20.0
        r_spd = 0.93 + 0.12 * ru[2]
        j_fracs = ru[3]
        init88 = build_init_88(r_lat, r_back, r_spd, j_fracs)

        eps = jax.random.normal(k_eps, (args.pairs, flat.size), dtype=jnp.float32)
        cands = jnp.concatenate([flat + sigma * eps, flat - sigma * eps], axis=0)

        fits, oks = [], []
        for i in range(0, 2 * args.pairs, args.chunk):
            f_c, ok_c = jax.device_get(eval_chunk(cands[i : i + args.chunk], init88))
            fits.append(f_c)
            oks.append(ok_c)
        fits = np.concatenate(fits)
        pop_ok = float(np.mean(np.concatenate(oks)))

        ranks = jnp.asarray(centered_ranks(fits))
        grad = -(ranks[: args.pairs] - ranks[args.pairs :]) @ eps / (2.0 * args.pairs * sigma)
        updates, ostate = opt.update(grad, ostate, flat)
        flat = optax.apply_updates(flat, updates)

        dt = time.time() - t0
        row = {"gen": gen, "s": round(dt, 1), "sigma": round(float(sigma), 5),
               "pop_ok": round(pop_ok, 4), "fit_max": round(float(fits.max()), 5),
               "fit_mean": round(float(fits.mean()), 5)}

        if gen == 1 or gen % args.eval_every == 0 or gen == args.generations:
            p = unravel(flat)
            ev = run_eval(p, full=True)
            row.update({
                "l1": round(ev["l1"], 2), "l2": round(ev["l2"], 2), "l3": round(ev["l3"], 2),
                "fails3": ev["fails3"], "rob": ev["robust_ok"], "rej": ev["rejoin_ok"],
                "min_m": round(ev["min_margin"], 3), "jit": round(ev["steer_jit"], 4),
            })
            ho_str = fmt_heldout(ev)
            ho_suffix = f" | HO: {ho_str}" if ho_str else ""
            print(f"gen={gen:4d} ({dt:.1f}s, tot={time.time()-t_start:.0f}s) sig={sigma:.5f} pop_ok={pop_ok:.3f} "
                  f"L1={ev['l1']:.2f}s L2={ev['l2']:.2f}s fails3={ev['fails3']} rob={ev['robust_ok']}/660 "
                  f"rej={ev['rejoin_ok']}/88 minM={ev['min_margin']:.3f}m maxB={ev['max_beta']:.3f} "
                  f"jit={ev['steer_jit']:.4f}{ho_suffix}", flush=True)
            if ev["fails3"] == 0 and ev["robust_ok"] == 660:
                sc = ev["l1"] + ev["l2"]
                if sc < best_fast:
                    best_fast = sc
                    sim.save_policy_bin(out / "best_fast", p, f"es_fast_{gen:04d}")
                    print(f"  >>> NEW BEST_FAST! L1={ev['l1']:.2f}s L2={ev['l2']:.2f}s rej={ev['rejoin_ok']}/88 minM={ev['min_margin']:.3f}m jit={ev['steer_jit']:.4f}", flush=True)
                if ev["rejoin_ok"] >= 86 and ev["min_margin"] > -0.05 and sc < best_all:
                    best_all = sc
                    sim.save_policy_bin(out / "best_all", p, f"es_all_{gen:04d}")
                    print(f"  >>> NEW BEST_ALL! L1={ev['l1']:.2f}s L2={ev['l2']:.2f}s rej={ev['rejoin_ok']}/88 minM={ev['min_margin']:.3f}m jit={ev['steer_jit']:.4f}", flush=True)
            if gen % 50 == 0:
                sim.save_policy_bin(out / f"ckpt_{gen:04d}", p, f"es_{gen:04d}")
        elif gen % 5 == 0:
            print(json.dumps(row), flush=True)

        log.append(row)
        (out / "es_log.json").write_text(json.dumps(log, indent=1))

    sim.save_policy_bin(out / "final", unravel(flat), "es_final")
    print(f"ES Turbo DONE in {time.time()-t_start:.0f}s. best_fast={best_fast:.2f}s best_all={best_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
