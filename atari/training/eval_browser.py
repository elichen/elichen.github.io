"""Exact browser-semantics (atari/game.js + atari/preprocess.js) evaluator in Python.

Mirrors atari/game.js bit-for-bit (verified 0 pixel/score/life mismatches across full games):
  - ale.setInt('random_seed', seed), repeat_action_probability=0.0, max_num_frames_per_episode=100000
  - mulberry32(seed + 1) RNG for initial no-ops (0..29) and epsilon-greedy (epsilon=0.001)
  - Each initial no-op calls envStep(0), advancing 4 raw frames (so games start on phase 0 mod 4)
  - envStep breaks mid-frameskip on game_over or life loss; grayscales stored at t=2,3
  - preprocess.js exact float32 INTER_AREA areaTab accumulation + round-half-to-even
  - 4-frame stack cleared on life loss (terminal), max 27,000 agent moves per game
  - Fast batched execution: ALE C++ stepping runs in ThreadPoolExecutor (GIL-free),
    followed by a single batched exact float32 resize on GPU/MPS (or NumPy).
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from ale_py import ALEInterface, LoggerMode, roms

from eval_exported import load_exported_model
from model import ImpalaC51Net


def _mulberry32(seed: int):
    a = seed & 0xFFFFFFFF
    def rng() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return rng


def _area_tab(ssize: int, dsize: int):
    scale = ssize / dsize
    tab = []
    for dx in range(dsize):
        fsx1 = dx * scale
        fsx2 = fsx1 + scale
        cell_w = min(scale, ssize - fsx1)
        sx1 = math.ceil(fsx1)
        sx2 = math.floor(fsx2)
        sx2 = min(sx2, ssize - 1)
        sx1 = min(sx1, sx2)
        if sx1 - fsx1 > 1e-3:
            tab.append((dx, sx1 - 1, np.float32((sx1 - fsx1) / cell_w)))
        for sx in range(sx1, sx2):
            tab.append((dx, sx, np.float32(1.0 / cell_w)))
        if fsx2 - sx2 > 1e-3:
            tab.append((dx, sx2, np.float32(min(min(fsx2 - sx2, 1.0), cell_w) / cell_w)))
    return tab


def _build_taps(ssize: int, dsize: int):
    tab = _area_tab(ssize, dsize)
    by_d = [[] for _ in range(dsize)]
    for d, s, w in tab:
        by_d[d].append((s, w))
    max_taps = max(len(x) for x in by_d)
    idx = np.zeros((max_taps, dsize), dtype=np.int32)
    wts = np.zeros((max_taps, dsize), dtype=np.float32)
    for d, entries in enumerate(by_d):
        for k, (s, w) in enumerate(entries):
            idx[k, d] = s
            wts[k, d] = w
    return idx, wts


_X_IDX, _X_WTS = _build_taps(160, 84)
_Y_IDX, _Y_WTS = _build_taps(210, 84)


def resize_area_exact_batch(src_u8: np.ndarray) -> np.ndarray:
    """Bit-exact float32 match to atari/preprocess.js makeResizer(160, 210, 84, 84)."""
    src = src_u8.astype(np.float32)
    buf = np.zeros((src.shape[0], 210, 84), dtype=np.float32)
    for k in range(_X_IDX.shape[0]):
        buf = np.float32(buf + np.float32(src[:, :, _X_IDX[k]] * _X_WTS[k]))
    out = np.zeros((src.shape[0], 84, 84), dtype=np.float32)
    for k in range(_Y_IDX.shape[0]):
        out = np.float32(out + np.float32(buf[:, _Y_IDX[k], :] * _Y_WTS[k][:, None]))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class TorchExactResizer:
    """GPU/MPS batched bit-exact match to atari/preprocess.js."""

    def __init__(self, device: torch.device):
        self.device = device
        self.x_idx = [torch.tensor(_X_IDX[k], dtype=torch.long, device=device) for k in range(_X_IDX.shape[0])]
        self.x_wts = [torch.tensor(_X_WTS[k], dtype=torch.float32, device=device) for k in range(_X_WTS.shape[0])]
        self.y_idx = [torch.tensor(_Y_IDX[k], dtype=torch.long, device=device) for k in range(_Y_IDX.shape[0])]
        self.y_wts = [torch.tensor(_Y_WTS[k][:, None], dtype=torch.float32, device=device) for k in range(_Y_WTS.shape[0])]

    @torch.no_grad()
    def observe_batch(self, s0_u8: np.ndarray, s1_u8: np.ndarray) -> torch.Tensor:
        """Takes [N, 210, 160] uint8 pair -> returns [N, 84, 84] uint8 tensor on device."""
        t0 = torch.from_numpy(s0_u8).to(self.device, non_blocking=True)
        t1 = torch.from_numpy(s1_u8).to(self.device, non_blocking=True)
        src = torch.maximum(t0, t1).to(torch.float32)
        buf = torch.zeros((src.shape[0], 210, 84), dtype=torch.float32, device=self.device)
        for idx, wt in zip(self.x_idx, self.x_wts):
            buf = buf + (src[:, :, idx] * wt)
        out = torch.zeros((src.shape[0], 84, 84), dtype=torch.float32, device=self.device)
        for idx, wt in zip(self.y_idx, self.y_wts):
            out = out + (buf[:, idx, :] * wt)
        return torch.round(out).clamp_(0, 255).to(torch.uint8)


class BrowserGame:
    """Exact Python mirror of atari/game.js Game class."""

    def __init__(self, rom_path: str, seed: int = 0, epsilon: float = 0.001, max_noops: int = 30):
        ALEInterface.setLoggerMode(LoggerMode.Error)
        self.ale = ALEInterface()
        self.ale.setInt("random_seed", int(seed))
        self.ale.setFloat("repeat_action_probability", 0.0)
        self.ale.setInt("max_num_frames_per_episode", 100000)
        self.ale.loadROM(rom_path)
        self.actions = list(self.ale.getMinimalActionSet())
        self.epsilon = float(epsilon)
        self.max_noops = int(max_noops)
        self.rng = _mulberry32(seed + 1)
        self.screens = [np.zeros((210, 160), dtype=np.uint8), np.zeros((210, 160), dtype=np.uint8)]
        self.state = np.zeros((4, 84, 84), dtype=np.uint8)  # [4, 84, 84] NCHW (newest at index 3)
        self.score = 0.0
        self.last_score = 0.0
        self.moves = 0
        self.lives = 0
        self.game_over = False
        self.reset()

    def _observe(self) -> np.ndarray:
        pooled = np.maximum(self.screens[0], self.screens[1])
        return resize_area_exact_batch(pooled[None])[0]

    def env_reset_raw(self):
        self.ale.reset_game()
        self.lives = self.ale.lives()
        self.screens[0] = self.ale.getScreenGrayscale()
        self.screens[1].fill(0)

    def env_reset(self) -> np.ndarray:
        self.env_reset_raw()
        return self._observe()

    def env_step_raw(self, action_idx: int):
        a = self.actions[action_idx]
        reward = 0.0
        terminal = False
        game_over = False
        for t in range(4):
            reward += self.ale.act(a)
            game_over = bool(self.ale.game_over(with_truncation=True))
            lives = self.ale.lives()
            terminal = game_over or (lives < self.lives)
            self.lives = lives
            if t >= 2:
                self.screens[t - 2] = self.ale.getScreenGrayscale()
            if terminal:
                break
        self.game_over = game_over
        return reward, terminal

    def env_step(self, action_idx: int):
        reward, terminal = self.env_step_raw(action_idx)
        return reward, terminal, self._observe()

    def _push(self, obs: np.ndarray):
        self.state[:3] = self.state[1:]
        self.state[3] = obs

    def reset(self):
        self.env_reset_raw()
        noops = int(math.floor(self.rng() * self.max_noops))
        for _ in range(noops):
            _, term = self.env_step_raw(0)
            if term:
                self.env_reset_raw()
        obs = self._observe()
        self.state.fill(0)
        self._push(obs)
        self.score = 0.0
        self.moves = 0
        self.game_over = False

    def choose_action(self, q_row: np.ndarray) -> int:
        if self.rng() <= self.epsilon:
            return int(math.floor(self.rng() * len(self.actions)))
        return int(np.argmax(q_row))

    def step_raw(self, action_idx: int):
        """Steps ALE only (GIL-free); returns (ended, terminal)."""
        reward, terminal = self.env_step_raw(action_idx)
        self.score += reward
        self.moves += 1
        ended = self.game_over or (self.moves >= 27000)
        if ended:
            self.last_score = self.score
        return ended, terminal

    def step(self, action_idx: int) -> bool:
        ended, terminal = self.step_raw(action_idx)
        if ended:
            return True
        if terminal:
            self.state.fill(0)
        self._push(self._observe())
        return False


def load_ckpt_model(ckpt_path: str, device: torch.device) -> ImpalaC51Net:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    support = np.asarray(ckpt.get("support_values", ckpt.get("support")), dtype=np.float32)
    num_actions = ckpt.get("num_actions")
    if num_actions is None:
        num_actions = ckpt["online"]["advantage.bias"].shape[0] // len(support)
    net = ImpalaC51Net(
        num_actions=num_actions,
        support_values=support,
        width_scale=args.get("width_scale", 1),
        hidden_dim=args.get("hidden_dim", 512),
        use_spectral_norm=True,
    ).to(device)
    net.load_state_dict(ckpt["online"])
    net.eval()
    return net


@torch.no_grad()
def evaluate_browser(
    net: ImpalaC51Net,
    game: str,
    num_games: int = 100,
    seed: int = 9000,
    epsilon: float = 0.001,
    device: torch.device = torch.device("cpu"),
    threads: int = 8,
) -> dict:
    rom_path = str(roms.get_rom_path(game))
    games = [BrowserGame(rom_path, seed=seed + i, epsilon=epsilon) for i in range(num_games)]
    scores = [None] * num_games
    live = list(range(num_games))

    # Keep all 4-frame stacks directly on GPU/MPS so resize + stack update + Q-eval stay on device!
    states = torch.from_numpy(np.stack([g.state for g in games], axis=0)).to(device)
    resizer = TorchExactResizer(device)
    s0_buf = np.empty((num_games, 210, 160), dtype=np.uint8)
    s1_buf = np.empty((num_games, 210, 160), dtype=np.uint8)
    pool = ThreadPoolExecutor(max_workers=min(threads, num_games)) if threads > 1 else None

    t0 = time.time()
    total_steps = 0
    try:
        while live:
            live_idx = torch.tensor(live, dtype=torch.long, device=device)
            q = net.q_values(states[live_idx]).float().cpu().numpy()
            actions = [games[i].choose_action(q[k]) for k, i in enumerate(live)]
            total_steps += len(live)

            if pool is not None and len(live) >= 4:
                step_out = list(pool.map(lambda pair: games[pair[0]].step_raw(pair[1]), zip(live, actions)))
            else:
                step_out = [games[i].step_raw(a) for i, a in zip(live, actions)]

            next_live = []
            term_flags = []
            for i, (ended, terminal) in zip(live, step_out):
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
                # Shift 4-frame stack left and clear lanes that lost a life
                nxt = torch.empty_like(cur)
                nxt[:, :3] = cur[:, 1:]
                if any(term_flags):
                    tmask = torch.tensor(term_flags, dtype=torch.bool, device=device)
                    nxt[tmask, :3] = 0
                nxt[:, 3] = obs_dev
                states[nl_idx] = nxt

            live = next_live
    finally:
        if pool is not None:
            pool.shutdown(wait=False)

    elapsed = time.time() - t0
    arr = np.array(scores, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return {
        "games": len(arr),
        "seed": seed,
        "mean": mean,
        "std": std,
        "ci95": ci95,
        "lo95": mean - ci95,
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "scores": [float(s) for s in scores],
        "elapsed_s": elapsed,
        "moves_per_s": total_steps / max(elapsed, 1e-6),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_path", help="Exported snapshot directory OR .pt checkpoint")
    p.add_argument("game")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=9000)
    p.add_argument("--epsilon", type=float, default=0.001)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--save-json", default=None)
    args = p.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if os.path.isdir(args.model_path):
        net = load_exported_model(args.model_path, device)
        tag = f"EXPORTED {os.path.basename(os.path.normpath(args.model_path))}"
    else:
        net = load_ckpt_model(args.model_path, device)
        tag = f"CKPT {os.path.basename(args.model_path)}"

    res = evaluate_browser(
        net, args.game, num_games=args.games, seed=args.seed,
        epsilon=args.epsilon, device=device, threads=args.threads,
    )
    print(
        f"[BROWSER-EXACT {args.game} {tag}] "
        f"mean={res['mean']:.1f} ± {res['ci95']:.1f} (lo95={res['lo95']:.1f}, "
        f"med={res['median']:.0f}, p25={res['p25']:.0f}, p75={res['p75']:.0f}, "
        f"min={res['min']:.0f}, max={res['max']:.0f}, n={res['games']}, seed={args.seed}, "
        f"{res['moves_per_s']:.0f} m/s in {res['elapsed_s']:.1f}s)"
    )
    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
