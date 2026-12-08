"""Exact game.js-parity vectorized evaluator for Atari 2600 checkpoints.

Uses ale_py.vector_env.AtariVectorEnv with:
  - repeat_action_probability = 0.0 (no sticky actions)
  - frameskip = 4, maxpool = True, grayscale = True, 84x84 INTER_AREA
  - max_num_frames_per_episode = 100000
  - 0..29 random no-ops on reset
  - life loss clears the 4-frame stack (matching atari/game.js)
  - epsilon = 0.001 greedy action selection
  - 27,000-move cap per game
"""
import numpy as np
import torch
from ale_py.vector_env import AtariVectorEnv


@torch.no_grad()
def evaluate_policy(
    model: torch.nn.Module,
    game_id: str,
    num_games: int = 20,
    seed: int = 1000,
    epsilon: float = 0.001,
    max_moves: int = 27000,
    device: torch.device | str = "cuda",
) -> dict:
    """Evaluate `model` on `num_games` independent episodes with exact game.js semantics."""
    model_was_train = model.training
    model.eval()

    n = int(num_games)
    env = AtariVectorEnv(
        game=game_id,
        num_envs=n,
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
    obs, info = env.reset(seed=seed)  # obs: [n, 1, 84, 84] uint8
    prev_ep_frame = info["episode_frame_number"].copy()

    stacks = np.zeros((n, 4, 84, 84), dtype=np.uint8)
    stacks[:, 3] = obs[:, 0]

    scores = np.zeros(n, dtype=np.float64)
    moves = np.zeros(n, dtype=np.int64)
    finished = np.zeros(n, dtype=np.bool_)
    rng = np.random.default_rng(seed + 1)

    while not finished.all():
        live_idx = np.flatnonzero(~finished)
        x = torch.from_numpy(stacks[live_idx]).to(device, non_blocking=True)
        q = model.q_values(x).cpu().numpy()
        best = q.argmax(axis=1)
        rand_mask = rng.random(len(live_idx)) <= epsilon
        rand_acts = rng.integers(0, num_actions, size=len(live_idx))
        acts_live = np.where(rand_mask, rand_acts, best)

        acts_all = np.zeros(n, dtype=np.int32)
        acts_all[live_idx] = acts_live

        obs, rew, term, trunc, info = env.step(acts_all)
        ep_frame = info["episode_frame_number"]

        for i in live_idx:
            scores[i] += float(rew[i])
            moves[i] += 1
            # In AtariVectorEnv(episodic_life=False, life_loss_info=True, SameStep):
            # - Life loss: term[i]=True, ep_frame increases (no autoreset)
            # - True game over: term[i]=True, SameStep autoresets -> ep_frame resets <= prev_ep_frame
            # - Time limit: trunc[i]=True
            is_game_over = bool(trunc[i]) or (bool(term[i]) and int(ep_frame[i]) <= int(prev_ep_frame[i]))
            is_life_loss_only = bool(term[i]) and not is_game_over

            if is_game_over or moves[i] >= max_moves:
                finished[i] = True
            else:
                if is_life_loss_only:
                    stacks[i, :3] = 0
                    stacks[i, 3] = obs[i, 0]
                else:
                    stacks[i, :3] = stacks[i, 1:]
                    stacks[i, 3] = obs[i, 0]
        prev_ep_frame = ep_frame.copy()

    env.close()
    if model_was_train:
        model.train()

    mean = float(scores.mean())
    std = float(scores.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95": ci95,
        "min": float(scores.min()),
        "max": float(scores.max()),
        "median": float(np.median(scores)),
        "scores": [int(round(s)) for s in sorted(scores.tolist())],
        "games": n,
        "seed": seed,
    }
