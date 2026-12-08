"""Browser-Exact Counterfactual Rollout Policy Improvement (Approximate Policy Iteration).

Implements Astra's recommended rollout-based policy improvement directly under
exact atari/game.js semantics (4-frame initial no-ops -> phase 0 mod 4,
mid-frameskip life-loss break, bit-exact preprocess.js INTER_AREA):

  1. Collect dev trajectories (seeds dev_seed..dev_seed+dev_games-1) and select
     distinct pre-death and periodic junction states, deduplicated by observation hash.
  2. For each junction, screen all (action, hold) counterfactual branches over a
     fixed horizon in parallel on GPU/MPS, then play the top-K finalists + control
     to game over with paired epsilon=0.001 exploration streams.
  3. Fine-tune the existing ImpalaC51Net on verified winning prefixes (DQfD Q-margin
     + cross-entropy loss) mixed with C51 KL distillation on anchor states from dev
     play (preserving strong play everywhere else without catastrophic forgetting).
  4. Validate freely acting exported f16 student on disjoint held-out dev seeds
     (val_seed..val_seed+val_games-1). Never touches acceptance seeds (9000).
"""
import argparse
import copy
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from ale_py import roms

from eval_browser import (
    BrowserGame,
    TorchExactResizer,
    _mulberry32,
    evaluate_browser,
    load_ckpt_model,
)
from eval_exported import load_exported_model
from model import ImpalaC51Net, export_tfjs


def _hash_state(state_4x84x84: np.ndarray) -> bytes:
    return hashlib.blake2b(state_4x84x84.tobytes(), digest_size=8).digest()


@dataclass
class GameSnapshot:
    ale_state: object
    screens0: np.ndarray
    screens1: np.ndarray
    state: np.ndarray
    score: float
    moves: int
    lives: int
    game_over: bool
    rng_seed_val: int


def snapshot_game(g: BrowserGame, rng_seed_val: int) -> GameSnapshot:
    return GameSnapshot(
        ale_state=g.ale.cloneState(include_rng=True),
        screens0=g.screens[0].copy(),
        screens1=g.screens[1].copy(),
        state=g.state.copy(),
        score=float(g.score),
        moves=int(g.moves),
        lives=int(g.lives),
        game_over=bool(g.game_over),
        rng_seed_val=int(rng_seed_val),
    )


def restore_snapshot(g: BrowserGame, snap: GameSnapshot, paired_rng_seed: int):
    g.ale.restoreState(snap.ale_state)
    g.screens[0] = snap.screens0.copy()
    g.screens[1] = snap.screens1.copy()
    g.state = snap.state.copy()
    g.score = float(snap.score)
    g.moves = int(snap.moves)
    g.lives = int(snap.lives)
    g.game_over = bool(snap.game_over)
    g.last_score = 0.0
    g.rng = _mulberry32(paired_rng_seed)


@torch.no_grad()
def collect_dev_data(
    net: ImpalaC51Net,
    game: str,
    dev_games: int,
    dev_seed: int,
    device: torch.device,
    max_junctions: int = 128,
    pre_death_offsets=(4, 8, 12, 18, 25, 35, 50, 70, 95),
    periodic_every: int = 40,
    max_anchor_states: int = 30000,
    threads: int = 8,
):
    """Plays dev_games ordinary browser games; returns (summary, candidate_junctions, anchor_states)."""
    rom_path = str(roms.get_rom_path(game))
    games = [BrowserGame(rom_path, seed=dev_seed + i, epsilon=0.001) for i in range(dev_games)]
    states = torch.from_numpy(np.stack([g.state for g in games], axis=0)).to(device)
    resizer = TorchExactResizer(device)
    s0_buf = np.empty((dev_games, 210, 160), dtype=np.uint8)
    s1_buf = np.empty((dev_games, 210, 160), dtype=np.uint8)

    # Per-game trajectory storage: ring of recent snapshots + death events + anchor frames
    # Keep a lightweight history of (move, state_hash, state_u8, greedy_a, snapshot_or_None)
    trajs = [[] for _ in range(dev_games)]
    death_moves = [[] for _ in range(dev_games)]
    scores = [None] * dev_games
    live = list(range(dev_games))

    # Save snapshots every 2 moves so we can look back pre_death_offsets cleanly without huge RAM
    snap_stride = 2
    pool = ThreadPoolExecutor(max_workers=min(threads, dev_games))
    t0 = time.time()
    try:
        while live:
            live_idx = torch.tensor(live, dtype=torch.long, device=device)
            cur_cpu = states[live_idx].cpu().numpy()
            q = net.q_values(states[live_idx]).float().cpu().numpy()
            actions = [games[i].choose_action(q[k]) for k, i in enumerate(live)]

            for k, i in enumerate(live):
                g = games[i]
                g.state = cur_cpu[k]
                h = _hash_state(cur_cpu[k])
                greedy_a = int(np.argmax(q[k]))
                snap = snapshot_game(g, dev_seed + i * 100003 + g.moves) if (g.moves % snap_stride == 0) else None
                trajs[i].append((g.moves, h, cur_cpu[k].copy(), greedy_a, snap))

            step_out = list(pool.map(lambda pair: games[pair[0]].step_raw(pair[1]), zip(live, actions)))

            next_live = []
            term_flags = []
            for i, (ended, terminal) in zip(live, step_out):
                if terminal or ended:
                    death_moves[i].append(games[i].moves)
                if ended:
                    scores[i] = games[i].last_score
                else:
                    k = len(next_live)
                    s0_buf[k] = games[i].screens[0]
                    s1_buf[k] = games[i].screens[1]
                    next_live.append(i)
                    term_flags.append(terminal)

            if next_live:
                n_act = len(next_live)
                obs_dev = resizer.observe_batch(s0_buf[:n_act], s1_buf[:n_act])
                nl_idx = torch.tensor(next_live, dtype=torch.long, device=device)
                cur = states[nl_idx]
                nxt = torch.empty_like(cur)
                nxt[:, :3] = cur[:, 1:]
                if any(term_flags):
                    tmask = torch.tensor(term_flags, dtype=torch.bool, device=device)
                    nxt[tmask, :3] = 0
                nxt[:, 3] = obs_dev
                states[nl_idx] = nxt
            live = next_live
    finally:
        pool.shutdown(wait=False)

    # Rank candidate junctions by frequency across games (deduplicated by state_hash)
    junc_map = {}  # hash -> {"snap", "greedy_a", "count", "priority", "min_score", "move"}
    anchor_list = []

    for i in range(dev_games):
        traj = trajs[i]
        d_set = set()
        for dm in death_moves[i]:
            for off in pre_death_offsets:
                target_m = dm - off
                if target_m >= 0:
                    # Snap to nearest snap_stride
                    target_m = (target_m // snap_stride) * snap_stride
                    d_set.add(target_m)

        # Also add periodic states (lower priority) to improve later routes too
        p_set = set(range(0, len(traj), periodic_every))

        for m, h, st_u8, greedy_a, snap in traj:
            anchor_list.append((h, st_u8))
            if snap is None:
                continue
            is_pre_death = m in d_set
            is_periodic = (m in p_set)
            if not (is_pre_death or is_periodic):
                continue
            prio = 3.0 if is_pre_death else 1.0
            if h not in junc_map:
                junc_map[h] = {
                    "hash": h,
                    "snap": snap,
                    "greedy_a": greedy_a,
                    "count": 1,
                    "priority": prio,
                    "score_sum": scores[i],
                    "move": m,
                }
            else:
                entry = junc_map[h]
                entry["count"] += 1
                entry["priority"] += prio
                entry["score_sum"] += scores[i]

    # Sort junctions: prefer high priority (recurrent pre-death states), tie-break by earlier move
    candidates = sorted(
        junc_map.values(),
        key=lambda e: (-e["priority"], -e["count"], e["move"]),
    )[:max_junctions]

    # Keep frequency-weighted anchors (do NOT deduplicate away frequency: states visited by
    # 32/32 games naturally get 32x stronger anchor protection than 1/32 dead-end states!).
    rng = np.random.default_rng(dev_seed)
    if len(anchor_list) > max_anchor_states:
        sel = rng.choice(len(anchor_list), size=max_anchor_states, replace=False)
        anchor_states = [anchor_list[idx] for idx in sel]
    else:
        anchor_states = anchor_list

    arr = np.array(scores, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(arr))
    summary = {
        "mean": mean,
        "ci95": ci95,
        "lo95": mean - ci95,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "elapsed_s": time.time() - t0,
    }
    return summary, candidates, anchor_states


@torch.no_grad()
def run_batched_branches(
    net: ImpalaC51Net,
    rom_path: str,
    branch_specs: list,
    device: torch.device,
    max_steps: int,
    record_prefix: bool = False,
    record_cont_limit: int = 0,
    batch_size: int = 256,
    threads: int = 8,
):
    """Runs counterfactual branches in parallel batches.

    Each spec is (snap, forced_action, hold_steps, paired_rng_seed).
    forced_action = -1 means control (no forced moves).
    Returns list of dicts: {score, lives, ended, moves, prefix_pairs, cont_states}.
    """
    n_total = len(branch_specs)
    results = [None] * n_total
    resizer = TorchExactResizer(device)
    pool_env_count = min(batch_size, n_total)
    games = [BrowserGame(rom_path, seed=1, epsilon=0.001, max_noops=0) for _ in range(pool_env_count)]
    s0_buf = np.empty((pool_env_count, 210, 160), dtype=np.uint8)
    s1_buf = np.empty((pool_env_count, 210, 160), dtype=np.uint8)
    pool = ThreadPoolExecutor(max_workers=min(threads, pool_env_count))

    try:
        for start in range(0, n_total, pool_env_count):
            chunk = branch_specs[start : start + pool_env_count]
            m = len(chunk)
            for k, (snap, fa, hold, rseed) in enumerate(chunk):
                restore_snapshot(games[k], snap, rseed)

            states = torch.from_numpy(np.stack([games[k].state for k in range(m)], axis=0)).to(device)
            live = list(range(m))
            step_in_branch = [0] * m
            prefix_pairs = [[] for _ in range(m)]
            cont_states = [[] for _ in range(m)]

            while live:
                live_idx = torch.tensor(live, dtype=torch.long, device=device)
                # Only need Q-values for lanes past their forced hold
                need_q_pos = []
                need_q_slots = []
                actions = [0] * len(live)

                for pos, k in enumerate(live):
                    _, fa, hold, _ = chunk[k]
                    st_step = step_in_branch[k]
                    if fa >= 0 and st_step < hold:
                        actions[pos] = fa
                        if record_prefix:
                            s_cpu = states[k].cpu().numpy().copy()
                            prefix_pairs[k].append((_hash_state(s_cpu), s_cpu, fa))
                    else:
                        need_q_pos.append(pos)
                        need_q_slots.append(k)
                        if record_cont_limit > 0 and len(cont_states[k]) < record_cont_limit and (st_step % 3 == 0):
                            s_cpu = states[k].cpu().numpy().copy()
                            cont_states[k].append((_hash_state(s_cpu), s_cpu))

                if need_q_slots:
                    q_idx = torch.tensor(need_q_slots, dtype=torch.long, device=device)
                    q = net.q_values(states[q_idx]).float().cpu().numpy()
                    for qi, (pos, k) in enumerate(zip(need_q_pos, need_q_slots)):
                        actions[pos] = games[k].choose_action(q[qi])

                step_out = list(pool.map(lambda pair: games[pair[0]].step_raw(pair[1]), zip(live, actions)))

                next_live = []
                term_flags = []
                for k, (ended, terminal) in zip(live, step_out):
                    step_in_branch[k] += 1
                    hit_cap = (max_steps > 0) and (step_in_branch[k] >= max_steps)
                    if ended or hit_cap:
                        results[start + k] = {
                            "score": float(games[k].last_score if ended else games[k].score),
                            "lives": int(games[k].lives),
                            "ended": bool(ended),
                            "moves": int(step_in_branch[k]),
                            "prefix_pairs": prefix_pairs[k],
                            "cont_states": cont_states[k],
                        }
                    else:
                        idx_b = len(next_live)
                        s0_buf[idx_b] = games[k].screens[0]
                        s1_buf[idx_b] = games[k].screens[1]
                        next_live.append(k)
                        term_flags.append(terminal)

                if next_live:
                    n_act = len(next_live)
                    obs_dev = resizer.observe_batch(s0_buf[:n_act], s1_buf[:n_act])
                    nl_idx = torch.tensor(next_live, dtype=torch.long, device=device)
                    cur = states[nl_idx]
                    nxt = torch.empty_like(cur)
                    nxt[:, :3] = cur[:, 1:]
                    if any(term_flags):
                        tmask = torch.tensor(term_flags, dtype=torch.bool, device=device)
                        nxt[tmask, :3] = 0
                    nxt[:, 3] = obs_dev
                    states[nl_idx] = nxt
                live = next_live
    finally:
        pool.shutdown(wait=False)

    return results


def search_counterfactuals(
    net: ImpalaC51Net,
    game: str,
    candidates: list,
    num_actions: int,
    device: torch.device,
    holds=(1, 4),
    screen_steps: int = 400,
    top_k: int = 3,
    paired_seeds: int = 3,
    min_gain: float = 500.0,
    batch_size: int = 256,
    threads: int = 8,
):
    """Two-stage counterfactual search: fast horizon screen -> exact full-game paired verification."""
    rom_path = str(roms.get_rom_path(game))
    t0 = time.time()

    # Stage 1: build screen specs
    screen_specs = []
    screen_meta = []  # (j_idx, fa, hold)
    for ji, cand in enumerate(candidates):
        snap = cand["snap"]
        ga = cand["greedy_a"]
        base_seed = snap.rng_seed_val
        # Control
        screen_specs.append((snap, -1, 0, base_seed))
        screen_meta.append((ji, -1, 0))
        for h in holds:
            for a in range(num_actions):
                if a == ga and h == 1:
                    continue
                screen_specs.append((snap, a, h, base_seed))
                screen_meta.append((ji, a, h))

    screen_res = run_batched_branches(
        net, rom_path, screen_specs, device=device, max_steps=screen_steps,
        record_prefix=False, batch_size=batch_size, threads=threads,
    )
    t_screen = time.time() - t0
    screen_moves = sum(r["moves"] for r in screen_res)

    # Group screen results by junction and pick top_k finalists that beat or tie control
    by_j = [[] for _ in range(len(candidates))]
    ctrl_screen = [None] * len(candidates)
    for (ji, fa, hold), r in zip(screen_meta, screen_res):
        if fa < 0:
            ctrl_screen[ji] = r
        else:
            by_j[ji].append((fa, hold, r))

    # Stage 2: full-game paired rollouts on finalists + control
    verify_specs = []
    verify_meta = []  # (ji, fa, hold, p_idx)
    for ji, cand in enumerate(candidates):
        cr = ctrl_screen[ji]
        snap = cand["snap"]
        # Rank candidates by screen score gain + lives preservation tie-breaker
        ranked = sorted(
            by_j[ji],
            key=lambda x: ((x[2]["score"] - cr["score"]) + 200.0 * (x[2]["lives"] - cr["lives"])),
            reverse=True,
        )
        # Only verify finalists that show positive screen signal (or preserved more lives)
        finalists = [
            (fa, hold) for fa, hold, r in ranked[:top_k]
            if (r["score"] > cr["score"]) or (r["lives"] > cr["lives"]) or (not r["ended"] and cr["ended"])
        ]
        if not finalists:
            continue
        for p in range(paired_seeds):
            p_seed = snap.rng_seed_val + 7919 * (p + 1)
            verify_specs.append((snap, -1, 0, p_seed))
            verify_meta.append((ji, -1, 0, p))
            for fa, hold in finalists:
                verify_specs.append((snap, fa, hold, p_seed))
                verify_meta.append((ji, fa, hold, p))

    t1 = time.time()
    verify_res = run_batched_branches(
        net, rom_path, verify_specs, device=device, max_steps=0,
        record_prefix=True, record_cont_limit=64, batch_size=batch_size, threads=threads,
    ) if verify_specs else []
    t_verify = time.time() - t1
    verify_moves = sum(r["moves"] for r in verify_res)

    # Aggregate paired full-game returns
    ctrl_scores = {}  # (ji, p) -> score
    cand_groups = {}  # (ji, fa, hold) -> list of (p, res)
    for (ji, fa, hold, p), r in zip(verify_meta, verify_res):
        if fa < 0:
            ctrl_scores[(ji, p)] = r["score"]
        else:
            cand_groups.setdefault((ji, fa, hold), []).append((p, r))

    best_per_j = {}
    for (ji, fa, hold), entries in cand_groups.items():
        diffs = [r["score"] - ctrl_scores[(ji, p)] for p, r in entries]
        mean_gain = float(np.mean(diffs))
        min_d = float(np.min(diffs))
        mean_cand = float(np.mean([r["score"] for _, r in entries]))
        mean_ctrl = float(np.mean([ctrl_scores[(ji, p)] for p, _ in entries]))
        if mean_gain >= min_gain and min_d >= -0.1 * min_gain:
            # Prefer highest gain; collect prefix pairs from p=0
            r0 = sorted(entries, key=lambda x: x[0])[0][1]
            cur = best_per_j.get(ji)
            if cur is None or mean_gain > cur["gain"]:
                best_per_j[ji] = {
                    "ji": ji,
                    "move": candidates[ji]["move"],
                    "count": candidates[ji]["count"],
                    "action": fa,
                    "hold": hold,
                    "ctrl_mean": mean_ctrl,
                    "cand_mean": mean_cand,
                    "gain": mean_gain,
                    "min_diff": min_d,
                    "prefix_pairs": r0["prefix_pairs"],
                    "cont_states": r0["cont_states"],
                }

    wins = sorted(best_per_j.values(), key=lambda w: (-w["gain"] * math.sqrt(w["count"]), w["move"]))
    stats = {
        "candidates": len(candidates),
        "screen_branches": len(screen_specs),
        "screen_moves": screen_moves,
        "screen_s": t_screen,
        "verify_branches": len(verify_specs),
        "verify_moves": verify_moves,
        "verify_s": t_verify,
        "wins": len(wins),
    }
    return wins, stats


def finetune_student(
    student: ImpalaC51Net,
    teacher: ImpalaC51Net,
    prefix_db: dict,  # hash -> {"state": u8, "action": int, "weight": float}
    anchor_list: list,  # list of (hash, u8) preserving visit frequency!
    device: torch.device,
    steps: int = 200,
    batch_size: int = 256,
    prefix_frac: float = 0.08,
    lr: float = 1e-5,
    margin_frac: float = 0.04,
    kl_anchor_weight: float = 40.0,
    kl_prefix_weight: float = 0.1,
    ce_weight: float = 0.15,
    l2_tether: float = 0.1,
    head_only: bool = False,
    seed: int = 0,
):
    """Fine-tunes student with DQfD Q-margin on verified winning prefixes + strict frequency-weighted anchoring."""
    rng = np.random.default_rng(seed)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.train()
    if head_only:
        for s in range(3):
            for p in getattr(student, f"stage{s}").parameters():
                p.requires_grad_(False)

    # Build arrays (exclude prefix hashes from anchors to prevent conflicting gradients!)
    p_entries = list(prefix_db.values())
    p_states = np.stack([e["state"] for e in p_entries], axis=0)
    p_actions = np.array([e["action"] for e in p_entries], dtype=np.int64)
    p_weights = np.array([e["weight"] for e in p_entries], dtype=np.float64)
    p_probs = p_weights / p_weights.sum()

    a_states_list = [st for h, st in anchor_list if h not in prefix_db]
    a_states = np.stack(a_states_list, axis=0)

    n_pref = max(4, min(len(p_states) * 2, int(batch_size * prefix_frac)))
    n_anc = batch_size - n_pref

    support = student.support
    q_scale = float(support[-1].item())
    min_margin = max(0.5, 0.002 * q_scale)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    teacher_params = [tp for sp, tp in zip(student.parameters(), teacher.parameters()) if sp.requires_grad]
    opt = torch.optim.Adam(trainable_params, lr=lr, eps=1.5e-4)
    t0 = time.time()
    loss_m_sum = 0.0
    loss_a_sum = 0.0
    actual_steps = 0

    sp_eval_all = torch.from_numpy(p_states).to(device)
    ap_eval_all = torch.from_numpy(p_actions).to(device)
    with torch.no_grad():
        t_q_all = teacher.q_values(sp_eval_all)
        t_span_all = (t_q_all.max(dim=-1).values - t_q_all.min(dim=-1).values).clamp(min=min_margin)
        req_margin_all = (margin_frac * t_span_all).clamp(min=min_margin)
        oh_eval_all = F.one_hot(ap_eval_all, num_classes=t_q_all.shape[1]).bool()

    for step in range(1, steps + 1):
        actual_steps = step
        p_idx = rng.choice(len(p_states), size=n_pref, replace=True, p=p_probs)
        a_idx = rng.integers(0, len(a_states), size=n_anc)

        sp = torch.from_numpy(p_states[p_idx]).to(device)
        ap = torch.from_numpy(p_actions[p_idx]).to(device)
        sa = torch.from_numpy(a_states[a_idx]).to(device)

        with torch.no_grad():
            t_logp_p = F.log_softmax(teacher.forward_logits(sp), dim=-1)
            t_probs_p = t_logp_p.exp()
            t_q_p = (t_probs_p * support).sum(dim=-1)
            q_span = (t_q_p.max(dim=-1).values - t_q_p.min(dim=-1).values).clamp(min=min_margin)
            margin = (margin_frac * q_span).clamp(min=min_margin)

            t_logp_a = F.log_softmax(teacher.forward_logits(sa), dim=-1)
            t_probs_a = t_logp_a.exp()
            t_q_a = (t_probs_a * support).sum(dim=-1)
            t_act_a = t_q_a.argmax(dim=-1)
            q_span_a = (t_q_a.max(dim=-1).values - t_q_a.min(dim=-1).values).clamp(min=min_margin)

        # Student forward on combined batch
        s_all = torch.cat([sp, sa], dim=0)
        s_logp_all = F.log_softmax(student.forward_logits(s_all), dim=-1)
        s_logp_p = s_logp_all[:n_pref]
        s_logp_a = s_logp_all[n_pref:]

        s_probs_p = s_logp_p.exp()
        s_q_p = (s_probs_p * support).sum(dim=-1)
        s_probs_a = s_logp_a.exp()
        s_q_a = (s_probs_a * support).sum(dim=-1)

        # 1. Margin + scaled CE loss on winning prefixes
        q_target = s_q_p.gather(1, ap[:, None]).squeeze(1)
        one_hot = F.one_hot(ap, num_classes=s_q_p.shape[1]).bool()
        q_other_max = s_q_p.masked_fill(one_hot, -1e9).max(dim=-1).values
        l_margin = F.relu((q_other_max + margin - q_target) / q_span).mean()
        l_ce = F.cross_entropy(s_q_p / q_span[:, None], ap)
        kl_p = (t_probs_p * (t_logp_p - s_logp_p)).sum(dim=-1)  # [n_pref, A]
        kl_p_other = kl_p.masked_fill(one_hot, 0.0).mean()

        # 2. Strict frequency-weighted anchor distillation: C51 KL + q_span-normalized Q MSE + argmax preservation
        kl_a = (t_probs_a * (t_logp_a - s_logp_a)).sum(dim=-1).mean()
        q_mse_a = ((s_q_a - t_q_a) / q_span_a[:, None]).pow(2).mean()
        one_hot_a = F.one_hot(t_act_a, num_classes=s_q_a.shape[1]).bool()
        t_q_best = t_q_a.gather(1, t_act_a[:, None]).squeeze(1)
        t_q_2nd = t_q_a.masked_fill(one_hot_a, -1e9).max(dim=-1).values
        t_gap = (t_q_best - t_q_2nd).clamp(min=0.0)
        s_q_best = s_q_a.gather(1, t_act_a[:, None]).squeeze(1)
        s_q_2nd = s_q_a.masked_fill(one_hot_a, -1e9).max(dim=-1).values
        l_anc_margin = F.relu((s_q_2nd + 0.8 * t_gap - s_q_best) / q_span_a).mean()

        # 3. L2 weight tether toward teacher parameters to prevent global drift
        l_tether = sum((sp_w - tp_w).pow(2).sum() for sp_w, tp_w in zip(trainable_params, teacher_params)) / max(1, len(trainable_params))

        loss = (
            l_margin + ce_weight * l_ce + kl_prefix_weight * kl_p_other
            + kl_anchor_weight * (kl_a + 2.0 * q_mse_a + 3.0 * l_anc_margin)
            + l2_tether * l_tether
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
        opt.step()

        loss_m_sum += float(l_margin.item())
        loss_a_sum += float(kl_a.item())

        # Early-stop surgical check every 25 steps once every prefix state satisfies its margin!
        if step >= 25 and step % 25 == 0:
            with torch.no_grad():
                sq = student.q_values(sp_eval_all)
                qt = sq.gather(1, ap_eval_all[:, None]).squeeze(1)
                qo = sq.masked_fill(oh_eval_all, -1e9).max(dim=-1).values
                if bool(((qt - qo) >= 0.9 * req_margin_all).all().item()):
                    break

    # Evaluate exact prefix acc & frequency-weighted anchor agreement
    student.eval()
    with torch.no_grad():
        p_final_acc = float((student.q_values(sp_eval_all).argmax(dim=-1) == ap_eval_all).float().mean().item())
        chk_idx = rng.integers(0, len(a_states), size=min(2048, len(a_states)))
        sa_chk = torch.from_numpy(a_states[chk_idx]).to(device)
        t_chk = teacher.q_values(sa_chk).argmax(dim=-1)
        s_chk = student.q_values(sa_chk).argmax(dim=-1)
        anc_final_agree = float((t_chk == s_chk).float().mean().item())

    if head_only:
        for p in student.parameters():
            p.requires_grad_(True)

    return {
        "steps": actual_steps,
        "prefix_states": len(p_states),
        "anchor_states": len(a_states),
        "mean_margin_loss": loss_m_sum / actual_steps,
        "mean_anchor_kl": loss_a_sum / actual_steps,
        "prefix_acc": p_final_acc,
        "anchor_agree": anc_final_agree,
        "elapsed_s": time.time() - t0,
    }


def clone_as_trainable(model_path: str, device: torch.device) -> ImpalaC51Net:
    if os.path.isdir(model_path):
        net = load_exported_model(model_path, device)
    else:
        net = load_ckpt_model(model_path, device)
    # Build clean spectral-norm-free copy with exact folded weights so export_tfjs is 1:1
    net.eval()
    # Fold any spectral norm by triggering forward once
    dummy = torch.zeros((1, 4, 84, 84), dtype=torch.uint8, device=device)
    with torch.no_grad():
        net.q_values(dummy)
    clean = ImpalaC51Net(
        num_actions=net.num_actions,
        support_values=net.support.detach().cpu().numpy(),
        width_scale=net.width_scale,
        hidden_dim=net.hidden_dim,
        use_spectral_norm=False,
    ).to(device)
    with torch.no_grad():
        for s in range(3):
            src_st = getattr(net, f"stage{s}")
            dst_st = getattr(clean, f"stage{s}")
            for c in range(5):
                sc = getattr(src_st, f"conv{c}")
                dc = getattr(dst_st, f"conv{c}")
                dc.weight.copy_(sc.weight)
                dc.bias.copy_(sc.bias)
        for name in ("projection", "advantage", "value"):
            sl = getattr(net, name)
            dl = getattr(clean, name)
            dl.weight.copy_(sl.weight)
            dl.bias.copy_(sl.bias)
    clean.eval()
    return clean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_path", help="Starting snapshot dir or .pt checkpoint")
    p.add_argument("game")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--dev-games", type=int, default=32)
    p.add_argument("--dev-seed", type=int, default=6000)
    p.add_argument("--val-games", type=int, default=50)
    p.add_argument("--val-seed", type=int, default=7000)
    p.add_argument("--max-junctions", type=int, default=128)
    p.add_argument("--screen-steps", type=int, default=400)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--paired-seeds", type=int, default=3)
    p.add_argument("--min-gain", type=float, default=500.0)
    p.add_argument("--holds", type=str, default="1,4")
    p.add_argument("--ft-steps", type=int, default=300)
    p.add_argument("--ft-lr", type=float, default=1.5e-5)
    p.add_argument("--head-only", action="store_true", help="Freeze conv encoder and only fine-tune projection+dueling head")
    p.add_argument("--top-wins", type=int, default=3, help="Max winning junctions to add per round (keeps edits surgical)")
    p.add_argument("--min-count", type=int, default=4, help="Min dev games visiting a junction to accept it")
    p.add_argument("--min-move-gap", type=int, default=30, help="Min move separation between selected junctions in a round")
    p.add_argument("--try-single-best", action="store_true", help="Also try editing only the #1 best junction and pick better val")
    p.add_argument("--batch-envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--base-steps", type=int, default=0, help="Starting training steps for export metadata")
    p.add_argument("--target-lo95", type=float, default=0.0, help="Stop early if val lo95 exceeds this")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    holds = tuple(int(x) for x in args.holds.split(","))

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"[rollout_improve] game={args.game} device={device} start={args.model_path} out={args.out_dir}")
    net = clone_as_trainable(args.model_path, device)
    num_actions = net.num_actions

    # Baseline on held-out dev val seeds (7000)
    base_val = evaluate_browser(net, args.game, num_games=args.val_games, seed=args.val_seed, device=device, threads=args.threads)
    print(
        f"[BASELINE val seed={args.val_seed} n={args.val_games}] "
        f"mean={base_val['mean']:.1f} ± {base_val['ci95']:.1f} (lo95={base_val['lo95']:.1f}, "
        f"med={base_val['median']:.0f}, min={base_val['min']:.0f}, max={base_val['max']:.0f})"
    )

    best_val_mean = base_val["mean"]
    best_val_lo95 = base_val["lo95"]
    cum_branch_moves = 0
    history = [{"round": 0, "val": {k: v for k, v in base_val.items() if k != "scores"}}]

    for r in range(1, args.rounds + 1):
        print(f"\n=== ROUND {r}/{args.rounds} ===")
        r_dev_seed = args.dev_seed + (r - 1) * 100
        dev_sum, candidates, new_anchors = collect_dev_data(
            net, args.game, dev_games=args.dev_games, dev_seed=r_dev_seed,
            device=device, max_junctions=args.max_junctions, threads=args.threads,
        )
        print(
            f"[R{r} collect seed={r_dev_seed} n={args.dev_games}] "
            f"mean={dev_sum['mean']:.1f} ± {dev_sum['ci95']:.1f} (med={dev_sum['median']:.0f}, max={dev_sum['max']:.0f}) "
            f"candidates={len(candidates)} anchors={len(new_anchors)} ({dev_sum['elapsed_s']:.1f}s)"
        )

        wins, s_stats = search_counterfactuals(
            net, args.game, candidates, num_actions=num_actions, device=device,
            holds=holds, screen_steps=args.screen_steps, top_k=args.top_k,
            paired_seeds=args.paired_seeds, min_gain=args.min_gain,
            batch_size=args.batch_envs, threads=args.threads,
        )
        cum_branch_moves += s_stats["screen_moves"] + s_stats["verify_moves"]
        print(
            f"[R{r} search] screen={s_stats['screen_branches']}br/{s_stats['screen_moves']:,}m ({s_stats['screen_s']:.1f}s) "
            f"verify={s_stats['verify_branches']}br/{s_stats['verify_moves']:,}m ({s_stats['verify_s']:.1f}s) "
            f"verified_wins={s_stats['wins']}"
        )
        for w in wins[:10]:
            print(
                f"  win move={w['move']:4d} cnt={w['count']:2d} a={w['action']} hold={w['hold']} "
                f"ctrl={w['ctrl_mean']:.0f} -> cand={w['cand_mean']:.0f} (+{w['gain']:.0f}, min={w['min_diff']:+.0f})"
            )

        if not wins:
            print(f"[R{r}] No verified counterfactual wins >= {args.min_gain}; stopping.")
            break

        # Select non-overlapping verified wins separated by >= min_move_gap
        pool_wins = [w for w in wins if w["count"] >= args.min_count]
        if not pool_wins:
            pool_wins = wins
        filtered_wins = []
        for w in pool_wins:
            if all(abs(w["move"] - prev["move"]) >= args.min_move_gap for prev in filtered_wins):
                filtered_wins.append(w)
                if len(filtered_wins) >= args.top_wins:
                    break

        # Build candidate edit sets: always try filtered_wins, and optionally single-best (#1 junction only)
        edit_sets = [("topK", filtered_wins)]
        if args.try_single_best and len(filtered_wins) > 1:
            edit_sets.insert(0, ("top1", filtered_wins[:1]))

        best_cand = None
        for tag, chosen_wins in edit_sets:
            round_prefix = {}
            # Fresh frequency-weighted anchors from CURRENT policy's own games + winning continuations!
            round_anchors = list(new_anchors)
            for w in chosen_wins:
                wgt = math.sqrt(max(w["gain"], 1.0)) * math.sqrt(max(w["count"], 1.0))
                for h, st_u8, act in w["prefix_pairs"]:
                    prev = round_prefix.get(h)
                    if prev is None or w["gain"] > prev["gain"]:
                        round_prefix[h] = {"state": st_u8, "action": act, "weight": wgt, "gain": w["gain"]}
                for h, st_u8 in w["cont_states"]:
                    round_anchors.append((h, st_u8))

            teacher = copy.deepcopy(net).to(device).eval()
            student = copy.deepcopy(net).to(device)
            ft_stats = finetune_student(
                student, teacher, round_prefix, round_anchors, device=device,
                steps=args.ft_steps, lr=args.ft_lr, head_only=args.head_only, seed=r * 1337,
            )
            cand_dir = os.path.join(args.out_dir, f"round_{r:02d}_{tag}")
            sample_obs_nchw = np.stack(
                [e["state"] for e in list(round_prefix.values())[:16]] + [st for _, st in round_anchors[:16]],
                axis=0,
            )[:32]
            sample_obs_nhwc = np.transpose(sample_obs_nchw, (0, 2, 3, 1)).copy()
            exp_info = export_tfjs(
                student, cand_dir, training_steps=args.base_steps + cum_branch_moves,
                test_states_nhwc=sample_obs_nhwc, dense_dtype="f16",
            )
            exp_net = load_exported_model(cand_dir, device)
            val_res = evaluate_browser(
                exp_net, args.game, num_games=args.val_games, seed=args.val_seed,
                device=device, threads=args.threads,
            )
            print(
                f"[R{r} {tag} wins={len(chosen_wins)} pref={len(round_prefix)} steps={ft_stats['steps']}] "
                f"prefix_acc={ft_stats['prefix_acc']:.3f} anchor_agree={ft_stats['anchor_agree']:.4f} ({ft_stats['elapsed_s']:.1f}s) -> "
                f"VAL mean={val_res['mean']:.1f} ± {val_res['ci95']:.1f} (lo95={val_res['lo95']:.1f}, "
                f"med={val_res['median']:.0f}, min={val_res['min']:.0f}, max={val_res['max']:.0f}) "
                f"| {exp_info['mb']:.2f}MB q_agree={exp_info['argmax_agree']:.3f}"
            )
            if best_cand is None or val_res["mean"] > best_cand["val"]["mean"]:
                best_cand = {
                    "tag": tag, "student": student, "ft_stats": ft_stats,
                    "val": val_res, "dir": cand_dir, "round_prefix": round_prefix,
                    "chosen_wins": chosen_wins,
                }

        val_res = best_cand["val"]
        ft_stats = best_cand["ft_stats"]
        round_dir = best_cand["dir"]
        history.append({
            "round": r,
            "tag": best_cand["tag"],
            "dev": dev_sum,
            "search": s_stats,
            "finetune": ft_stats,
            "val": {k: v for k, v in val_res.items() if k != "scores"},
            "export_dir": round_dir,
        })
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

        # Accept round if val mean improved
        if val_res["mean"] > best_val_mean:
            best_val_mean = val_res["mean"]
            best_val_lo95 = val_res["lo95"]
            net = best_cand["student"].eval()
            torch.save(
                {"online": net.state_dict(), "support_values": net.support.detach().cpu().numpy(),
                 "num_actions": net.num_actions, "args": {"width_scale": net.width_scale, "hidden_dim": net.hidden_dim}},
                os.path.join(args.out_dir, "best.pt"),
            )
            print(f"[R{r}] NEW BEST on val ({best_cand['tag']}): mean={best_val_mean:.1f} lo95={best_val_lo95:.1f} -> {round_dir}")
        else:
            print(f"[R{r}] Did not beat best val ({best_val_mean:.1f}); continuing to next dev seed.")

        if args.target_lo95 > 0 and best_val_lo95 >= args.target_lo95:
            print(f"[R{r}] Reached target val lo95 {best_val_lo95:.1f} >= {args.target_lo95:.1f}! Stopping early.")
            break

    print(f"\n[rollout_improve DONE] best_val_mean={best_val_mean:.1f} best_val_lo95={best_val_lo95:.1f}")


if __name__ == "__main__":
    main()
