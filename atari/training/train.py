"""Super-human Atari trainer: Vectorized BTR-style Rainbow-C51 with unclipped rewards.

Features:
  - Native C++ multithreaded ale_py.vector_env.AtariVectorEnv (exact game.js pixel & life parity)
  - Impala-CNN (width_scale=2) + SpectralNorm (stages 1-2) + per-sample min-max renormalize + Dueling C51
  - Unclipped raw rewards + exact raw-return projection on R2D2 sqrt-rescaled support v_k = h^{-1}(z_k)
  - Double DQN + n-step=3 + hard target update every 500 learner updates (32k moves)
  - AMP (bf16 on Ampere/Hopper/Ada, fp16+GradScaler on Turing/T4) with FP32 projection/loss/Q
  - Periodic 20-game exact-parity evaluations + lightweight TF.js snapshot exports
  - Final 100-game held-out evaluation on best checkpoint + resume support
"""
import argparse
import collections
import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from ale_py.vector_env import AtariVectorEnv

from model import ImpalaC51Net, make_support_values, project_raw_c51, export_tfjs
from replay import VectorReplayBuffer
from eval_ale import evaluate_policy


DEFAULT_MILESTONES = [
    100_000, 250_000, 500_000, 1_000_000, 2_000_000, 3_000_000,
    5_000_000, 7_500_000, 10_000_000, 12_500_000, 15_000_000,
    20_000_000, 25_000_000,
]

HUMAN_SCORES = {
    "space_invaders": 1668.7,
    "ms_pacman": 6951.6,
    "qbert": 13455.0,
    "kung_fu_master": 22736.3,
}


def auto_replay_capacity(requested: int) -> int:
    if requested > 0:
        return requested
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    gb = int(line.split()[1]) / (1024 * 1024)
                    if gb >= 28:
                        return 1_048_576
                    return 524_288
    except Exception:
        pass
    return 524_288


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=list(HUMAN_SCORES.keys()))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--total-steps", type=int, default=15_000_000, help="Total agent moves (4 frames each)")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--updates-per-step", type=int, default=1, help="Gradient updates per vectorized env step")
    p.add_argument("--replay-capacity", type=int, default=0, help="0 = auto based on RAM (524k or 1M)")
    p.add_argument("--learning-starts", type=int, default=50_000)
    p.add_argument("--n-step", type=int, default=3)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-end", type=float, default=-1.0, help="If >=0, linearly anneal LR from --lr to --lr-end over remaining steps")
    p.add_argument("--adam-eps", type=float, default=1.5e-4)
    p.add_argument("--no-life-terminal", action="store_true",
                   help="Bootstrap across surviving life losses (only true game_over sets done=1), while still clearing frame stack on life loss for game.js parity")
    p.add_argument("--target-update-every", type=int, default=500, help="Learner updates between target syncs")
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay-steps", type=int, default=250_000)
    p.add_argument("--diverse-eps", action="store_true",
                   help="Per-lane final eps diversity (75%% eps_end, 12.5%% 0.05, 12.5%% 0.15) to avoid deterministic route lock-in")
    p.add_argument("--width-scale", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--num-atoms", type=int, default=51)
    p.add_argument("--z-max", type=float, default=260.0)
    p.add_argument("--no-spectral-norm", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-games", type=int, default=20)
    p.add_argument("--final-eval-games", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=0, help="If >0, eval every N steps instead of milestones")
    p.add_argument("--milestones", type=str, default="", help="Comma-separated step milestones to save/eval")
    p.add_argument("--target-score", type=float, default=0.0,
                   help="Optional early stop if eval mean >= target_score AND lower 95%% CI > human")
    p.add_argument("--resume", type=str, default="", help="Path to ckpt.pt to resume weights/step from")
    p.add_argument("--log-every", type=int, default=50_000)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--per", action="store_true", help="Enable Prioritized Experience Replay (alpha=0.5, beta=0.4->1.0)")
    p.add_argument("--per-alpha", type=float, default=0.5)
    p.add_argument("--save-full-ckpt", action="store_true", help="Also keep per-milestone .pt files")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    export_root = os.path.join(args.out_dir, "export")
    os.makedirs(export_root, exist_ok=True)
    log_path = os.path.join(args.out_dir, "metrics.jsonl")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        # Only use bf16 on Ampere+ (SM >= 8.0); Turing (T4, SM 7.5) emulates bf16 in software (~30x slower than fp16!).
        bf16_ok = cc_major >= 8
    else:
        device = torch.device("cpu")
        gpu_name = "cpu"
        cc_major, cc_minor = 0, 0
        bf16_ok = False

    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    replay_cap = auto_replay_capacity(args.replay_capacity)
    print(f"[init] game={args.game} device={device} ({gpu_name}) amp={use_amp}/{amp_dtype} "
          f"envs={args.num_envs} bs={args.batch_size} ups={args.updates_per_step} "
          f"gamma={args.gamma} replay={replay_cap:,} total_steps={args.total_steps:,}", flush=True)

    env = AtariVectorEnv(
        game=args.game,
        num_envs=args.num_envs,
        max_num_frames_per_episode=100000,
        repeat_action_probability=0.0,
        full_action_space=False,
        img_height=84,
        img_width=84,
        grayscale=True,
        stack_num=1,
        frameskip=4,
        maxpool=True,
        noop_max=30,
        episodic_life=False,
        life_loss_info=True,
        reward_clipping=False,
        use_fire_reset=False,
        autoreset_mode="SameStep",
    )
    num_actions = env.single_action_space.n
    support_values = make_support_values(num_atoms=args.num_atoms, z_min=0.0, z_max=args.z_max)
    print(f"[init] num_actions={num_actions} support=[{support_values[0]:.1f}, {support_values[1]:.1f}, ..., {support_values[-1]:.1f}]", flush=True)

    online = ImpalaC51Net(
        num_actions=num_actions,
        support_values=support_values,
        width_scale=args.width_scale,
        hidden_dim=args.hidden_dim,
        use_spectral_norm=not args.no_spectral_norm,
    ).to(device)
    target = ImpalaC51Net(
        num_actions=num_actions,
        support_values=support_values,
        width_scale=args.width_scale,
        hidden_dim=args.hidden_dim,
        use_spectral_norm=not args.no_spectral_norm,
    ).to(device)
    if device.type == "cuda":
        online = online.to(memory_format=torch.channels_last)
        target = target.to(memory_format=torch.channels_last)
    target.load_state_dict(online.state_dict())
    target.eval()

    optimizer = torch.optim.Adam(online.parameters(), lr=args.lr, eps=args.adam_eps)

    start_step = 0
    learner_updates = 0
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        online.load_state_dict(ck["online"])
        target.load_state_dict(ck["target"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            # Always honor CLI --lr when resuming (e.g. lowering LR for fine-tuning / churn reduction)
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr
        start_step = int(ck.get("steps", 0))
        learner_updates = int(ck.get("updates", 0))
        print(f"[resume] loaded {args.resume} at step={start_step:,} updates={learner_updates:,}", flush=True)

    replay = VectorReplayBuffer(
        num_envs=args.num_envs,
        capacity=replay_cap,
        n_step=args.n_step,
        gamma=args.gamma,
        stack=4,
        use_per=args.per,
        per_alpha=args.per_alpha,
    )

    if args.milestones:
        milestones = sorted(int(x) for x in args.milestones.split(",") if x.strip())
    elif args.eval_every > 0:
        milestones = list(range(args.eval_every, args.total_steps + 1, args.eval_every))
    else:
        milestones = [m for m in DEFAULT_MILESTONES if m <= args.total_steps]
        if not milestones or milestones[-1] != args.total_steps:
            milestones.append(args.total_steps)
    milestones = [m for m in milestones if m > start_step]
    next_ms_idx = 0

    obs, info = env.reset(seed=args.seed)  # [N, 1, 84, 84]
    prev_ep_frame = info["episode_frame_number"].copy()
    stacks = np.zeros((args.num_envs, 4, 84, 84), dtype=np.uint8)
    stacks[:, 3] = obs[:, 0]
    is_reset_obs = np.ones(args.num_envs, dtype=np.bool_)

    ep_returns = np.zeros(args.num_envs, dtype=np.float64)
    recent_returns = collections.deque(maxlen=100)
    rng = np.random.default_rng(args.seed + 100)

    gamma_n = args.gamma ** args.n_step
    steps = start_step
    last_log_step = steps
    t_start = time.time()
    t_window = t_start
    steps_window = steps
    batch_arange = torch.arange(args.batch_size, device=device)
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    ovf_sum = torch.zeros((), device=device, dtype=torch.float32)
    q_sum = torch.zeros((), device=device, dtype=torch.float32)
    upd_window = 0
    recv_wait_s = 0.0
    vec_steps_window = 0

    best_eval_mean = -1.0
    best_step = 0
    best_state_dict = None
    eval_history = []
    # Collect a handful of real game states during training for export parity verification
    parity_states_nhwc = None

    def save_and_eval(step_tag: int, num_games: int, eval_seed: int):
        nonlocal best_eval_mean, best_step, best_state_dict, parity_states_nhwc
        t_e = time.time()
        # Use target network for acting/eval? Wait: in standard Rainbow/BTR online network acts (eval mode).
        # Let's evaluate `online` in eval() mode (and export `online`!).
        res = evaluate_policy(
            online, args.game, num_games=num_games, seed=eval_seed, epsilon=0.001, device=device
        )
        # Collect real replay states for export parity check if not yet collected
        if parity_states_nhwc is None and replay.size_per_env > 20:
            sb = replay.sample(32, rng)["states"]  # [32, 4, 84, 84]
            parity_states_nhwc = np.transpose(sb, (0, 2, 3, 1)).copy()

        step_str = f"{step_tag:08d}" if step_tag >= 1_000_000 else f"{step_tag:06d}"
        out_snap = os.path.join(export_root, step_str)
        exp_stats = export_tfjs(online, out_snap, training_steps=step_tag, test_states_nhwc=parity_states_nhwc)

        # Always overwrite latest.pt for safe resume
        ck_payload = {
            "online": online.state_dict(),
            "target": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "steps": step_tag,
            "updates": learner_updates,
            "args": vars(args),
            "support_values": support_values,
            "eval": res,
        }
        torch.save(ck_payload, os.path.join(args.out_dir, "latest.pt"))
        if args.save_full_ckpt:
            torch.save(ck_payload, os.path.join(args.out_dir, f"ckpt_{step_str}.pt"))

        if res["mean"] > best_eval_mean:
            best_eval_mean = res["mean"]
            best_step = step_tag
            best_state_dict = copy.deepcopy(online.state_dict())
            torch.save(ck_payload, os.path.join(args.out_dir, "best.pt"))

        human = HUMAN_SCORES[args.game]
        lo95 = res["mean"] - res["ci95"]
        pct_super = 100.0 * sum(1 for sc in res["scores"] if sc > human) / max(1, len(res["scores"]))
        rec = {
            "type": "eval",
            "step": step_tag,
            "elapsed_s": round(time.time() - t_start, 1),
            "eval_s": round(time.time() - t_e, 1),
            "mean": round(res["mean"], 2),
            "ci95": round(res["ci95"], 2),
            "lo95": round(lo95, 2),
            "median": round(res["median"], 1),
            "pct_super": round(pct_super, 1),
            "min": res["min"],
            "max": res["max"],
            "games": res["games"],
            "seed": res["seed"],
            "human": human,
            "export_mb": round(exp_stats["mb"], 2),
            "quant_max_diff": round(exp_stats["max_abs_diff"], 4),
            "quant_argmax_agree": round(exp_stats["argmax_agree"], 4),
            "snapshot_dir": step_str,
        }
        eval_history.append(rec)
        with open(log_path, "a") as lf:
            lf.write(json.dumps(rec) + "\n")
        print(
            f"[EVAL step={step_tag:,}] mean={res['mean']:.1f} ± {res['ci95']:.1f} "
            f"(lo95={lo95:.1f}, med={res['median']:.0f}, >hum={pct_super:.0f}%, min={res['min']:.0f}, max={res['max']:.0f}, n={res['games']}) "
            f"vs human={human:.1f} | export={exp_stats['mb']:.2f}MB q_agree={exp_stats['argmax_agree']:.3f} "
            f"({rec['eval_s']:.1f}s)",
            flush=True,
        )
        return res

    # Per-lane final epsilon vector (supports --diverse-eps for deterministic ALE coverage)
    lane_eps_end = np.full(args.num_envs, args.eps_end, dtype=np.float32)
    if args.diverse_eps and args.num_envs >= 8:
        n_hi = args.num_envs // 8
        lane_eps_end[-2 * n_hi:-n_hi] = max(args.eps_end, 0.05)
        lane_eps_end[-n_hi:] = max(args.eps_end, 0.15)

    while steps < args.total_steps:
        # 1. Select actions with epsilon-greedy on online network
        frac = min(1.0, max(0.0, (steps - args.learning_starts) / max(1, args.eps_decay_steps)))
        if steps < args.learning_starts:
            eps = 1.0
            lane_eps = np.ones(args.num_envs, dtype=np.float32)
        else:
            lane_eps = args.eps_start + frac * (lane_eps_end - args.eps_start)
            eps = float(lane_eps.mean())

        if eps >= 0.999:
            actions = rng.integers(0, num_actions, size=args.num_envs, dtype=np.int32)
        else:
            online.eval()
            with torch.no_grad():
                x_act = torch.from_numpy(stacks).to(device, non_blocking=True)
                if device.type == "cuda":
                    x_act = x_act.to(memory_format=torch.channels_last)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    q_act = online.q_values(x_act)
                best_act = q_act.argmax(dim=1).cpu().numpy()
            rand_mask = rng.random(args.num_envs) < lane_eps
            rand_act = rng.integers(0, num_actions, size=args.num_envs, dtype=np.int32)
            actions = np.where(rand_mask, rand_act, best_act).astype(np.int32)

        obs_before = obs[:, 0].copy()
        # 1b. Dispatch C++ ALE step asynchronously so it overlaps with the GPU learner update!
        env.send(actions)

        # 2. Gradient updates (on already-committed replay, overlapped with C++ env stepping)
        if steps >= args.learning_starts and replay.total_steps >= min(args.learning_starts, replay.capacity) and replay.size_per_env > (args.n_step + 8):
            online.train()
            per_beta = min(1.0, 0.4 + 0.6 * (steps / max(1, args.total_steps)))
            for _ in range(args.updates_per_step):
                batch = replay.sample(args.batch_size, rng, per_beta=per_beta)
                s_b = torch.from_numpy(batch["states"]).to(device, non_blocking=True)
                a_b = torch.from_numpy(batch["actions"]).to(device, non_blocking=True)
                r_b = torch.from_numpy(batch["rewards"]).to(device, non_blocking=True)
                d_b = torch.from_numpy(batch["dones"]).to(device, non_blocking=True)
                ns_b = torch.from_numpy(batch["next_states"]).to(device, non_blocking=True)
                w_b = torch.from_numpy(batch["weights"]).to(device, non_blocking=True)
                if device.type == "cuda":
                    s_b = s_b.to(memory_format=torch.channels_last)
                    ns_b = ns_b.to(memory_format=torch.channels_last)

                with torch.no_grad():
                    # Double DQN action selection with online net (eval mode freezes spectral norm stats)
                    online.eval()
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        next_q_online = online.q_values(ns_b)
                        next_logits_target = target.forward_logits(ns_b)
                    online.train()

                    next_actions = next_q_online.argmax(dim=1)  # [B]
                    target_logits_a = next_logits_target[batch_arange, next_actions]
                    target_probs = F.softmax(target_logits_a.float(), dim=-1)
                    proj_probs, overflow = project_raw_c51(
                        target_probs, r_b.float(), d_b.float(), gamma_n, online.support
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = online.forward_logits(s_b)
                logits_a = logits[batch_arange, a_b].float()
                log_probs = F.log_softmax(logits_a, dim=-1)
                per_sample_loss = -(proj_probs * log_probs).sum(dim=-1)
                loss = (w_b * per_sample_loss).mean()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()

                if args.lr_end >= 0.0:
                    prog = min(1.0, max(0.0, (steps - start_step) / max(1, args.total_steps - start_step)))
                    cur_lr = args.lr + prog * (args.lr_end - args.lr)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr

                if args.per:
                    replay.update_priorities(batch["envs"], batch["times"], per_sample_loss.detach().cpu().numpy())

                learner_updates += 1
                if learner_updates % args.target_update_every == 0:
                    target.load_state_dict(online.state_dict())
                    target.eval()

                with torch.no_grad():
                    loss_sum.add_(loss.detach())
                    ovf_sum.add_(overflow.detach())
                    q_sum.add_((F.softmax(logits_a.detach(), dim=-1) * online.support).sum(dim=-1).mean())
                    upd_window += 1

        # 2b. Receive finished C++ ALE step and commit to replay buffer
        t_r0 = time.perf_counter()
        obs, rew, term, trunc, info = env.recv()
        recv_wait_s += time.perf_counter() - t_r0
        vec_steps_window += 1
        ep_frame = info["episode_frame_number"]

        # Track true full-game returns & update stacks matching game.js
        ep_returns += rew
        true_game_over = term & (ep_frame <= prev_ep_frame)
        is_game_over = trunc | true_game_over
        next_reset = term | trunc

        # Store transition BEFORE updating stacks/is_reset_obs
        learn_term = true_game_over.astype(np.bool_) if args.no_life_terminal else term.astype(np.bool_)
        replay.add(
            obs_frame=obs_before,
            action=actions.astype(np.uint8),
            reward=rew.astype(np.float32),
            term=learn_term,
            trunc=trunc.astype(np.bool_),
            is_reset_obs=is_reset_obs,
        )

        if is_game_over.any():
            for idx in np.flatnonzero(is_game_over):
                recent_returns.append(float(ep_returns[idx]))
                ep_returns[idx] = 0.0

        stacks[:, :3] = stacks[:, 1:]
        if next_reset.any():
            stacks[next_reset, :3] = 0
        stacks[:, 3] = obs[:, 0]

        is_reset_obs = next_reset
        prev_ep_frame = ep_frame.copy()
        steps += args.num_envs

        # 3. Periodic progress logging
        if steps - last_log_step >= args.log_every:
            now = time.time()
            sps = (steps - steps_window) / max(now - t_window, 1e-6)
            mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            if upd_window > 0:
                mean_loss = float((loss_sum / upd_window).item())
                mean_ovf = float((ovf_sum / upd_window).item())
                mean_q = float((q_sum / upd_window).item())
            else:
                mean_loss = mean_ovf = mean_q = 0.0
            recv_ms = (recv_wait_s / max(1, vec_steps_window)) * 1000.0
            rec = {
                "type": "train",
                "step": steps,
                "updates": learner_updates,
                "elapsed_s": round(now - t_start, 1),
                "sps": round(sps, 1),
                "recv_ms": round(recv_ms, 2),
                "eps": round(eps, 4),
                "train_ret100": round(mean_ret, 1),
                "loss": round(mean_loss, 4),
                "q_mean": round(mean_q, 1),
                "overflow_mass": round(mean_ovf, 6),
            }
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(
                f"[step {steps:>9,}] sps={sps:6.0f} ({sps*4:7.0f} fps) recv={recv_ms:4.1f}ms upd={learner_updates:>7,} "
                f"eps={eps:.3f} ret100={mean_ret:7.1f} q={mean_q:7.1f} loss={mean_loss:.3f} ovf={mean_ovf:.5f} "
                f"t={(now-t_start)/60:.1f}m",
                flush=True,
            )
            last_log_step = steps
            t_window = now
            steps_window = steps
            loss_sum.zero_()
            ovf_sum.zero_()
            q_sum.zero_()
            upd_window = 0
            recv_wait_s = 0.0
            vec_steps_window = 0

        # 4. Milestone evaluation & snapshot export
        while next_ms_idx < len(milestones) and steps >= milestones[next_ms_idx]:
            ms = milestones[next_ms_idx]
            next_ms_idx += 1
            res = save_and_eval(ms, num_games=args.eval_games, eval_seed=1000)
            human = HUMAN_SCORES[args.game]
            if args.target_score > 0 and res["mean"] >= args.target_score and (res["mean"] - res["ci95"]) > human:
                print(f"[early-stop] Reached target_score={args.target_score} and lo95 > human={human} at step {ms:,}!", flush=True)
                steps = args.total_steps
                break

    # Final held-out 100-game evaluation on the best checkpoint (separate held-out seed 5000!)
    if best_state_dict is not None and args.final_eval_games > 0:
        print(f"[final-eval] Evaluating best checkpoint (step={best_step:,}) on {args.final_eval_games} held-out games (seed=5000)...", flush=True)
        online.load_state_dict(best_state_dict)
        online.eval()
        final_res = evaluate_policy(
            online, args.game, num_games=args.final_eval_games, seed=5000, epsilon=0.001, device=device
        )
        human = HUMAN_SCORES[args.game]
        lo95 = final_res["mean"] - final_res["ci95"]
        summary = {
            "game": args.game,
            "human": human,
            "best_step": best_step,
            "final_eval": final_res,
            "lo95": lo95,
            "superhuman": bool(lo95 > human),
            "elapsed_s": round(time.time() - t_start, 1),
            "snapshots": eval_history,
        }
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[FINAL {args.game} step={best_step:,}] mean={final_res['mean']:.1f} ± {final_res['ci95']:.1f} "
            f"(lo95={lo95:.1f}, med={final_res['median']:.0f}, n={final_res['games']}) vs human={human:.1f} "
            f"-> {'SUPERHUMAN!' if lo95 > human else 'BELOW_CI'}",
            flush=True,
        )

    env.close()


if __name__ == "__main__":
    main()
