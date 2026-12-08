"""Per-lane ring replay buffer with exact 4-frame stacking & n-step boundary handling.

Each of the `num_envs` vector lanes writes sequentially into its own ring of length
`cap_per_env`. Every slot stores:
  - obs[e, t]: uint8 (84, 84) observation BEFORE taking action[e, t]
  - act[e, t]: uint8 action taken from obs[e, t]
  - rew[e, t]: float32 raw reward received after taking act[e, t]
  - term[e, t]: bool — True if taking act[e, t] caused a life loss OR game over (learning terminal)
  - reset[e, t]: bool — True if obs[e, t] is the first frame after a reset or life loss
                 (so the 4-frame stack ending at slot t must zero all earlier frames!)

CRITICAL INVARIANTS (matching atari/game.js):
  1. When step t causes a life loss (term[e, t] = True, not game over), game.js clears the
     frame stack and pushes the new boundary observation as the newest frame. Therefore slot
     t+1 has obs[e, t+1] = boundary_obs and reset[e, t+1] = True!
  2. When step t causes game_over or truncation (actual episode end), AtariVectorEnv with
     autoreset_mode="SameStep" immediately returns the NEW game's initial obs! Therefore:
     - slot t has term[e, t] = True (if game_over) or trunc[e, t] = True (if time-limit),
       and boundary_break[e, t] = True (never bootstrap across autoreset!),
     - slot t+1 has obs[e, t+1] = new_game_init_obs and reset[e, t+1] = True!
  3. An n-step transition starting at (e, t) sums rewards r_{t+k} for k = 0..n-1, stopping
     immediately after the first k where term[e, t+k] or trunc[e, t+k] is True:
       - If stopped by term[e, t+k]: done = True (zero bootstrap), reward includes r_{t+k}.
       - If stopped by trunc[e, t+k] without term: cannot bootstrap from autoreset obs;
         we mark `valid = False` for transitions whose n-step window crosses a pure truncation
         (rare: only once every 25,000+ moves) so we never bias truncation returns!
  4. Never sample indices within `n_step` of the write head `ptr` (where the future doesn't
     exist yet) or whose 4-frame lookback would wrap across the write head `ptr`.
"""
import numpy as np


class VectorReplayBuffer:
    def __init__(self, num_envs: int, capacity: int, n_step: int = 3, gamma: float = 0.997,
                 stack: int = 4, use_per: bool = False, per_alpha: float = 0.5):
        self.num_envs = int(num_envs)
        # Round cap_per_env to a multiple of 64 for fast 2-level hierarchical PER
        raw_cap = int(capacity // num_envs)
        self.cap_per_env = max(64, (raw_cap // 64) * 64) if use_per else raw_cap
        self.capacity = self.cap_per_env * self.num_envs
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.stack = int(stack)
        self.use_per = bool(use_per)
        self.per_alpha = float(per_alpha)

        self.obs = np.zeros((self.num_envs, self.cap_per_env, 84, 84), dtype=np.uint8)
        self.act = np.zeros((self.num_envs, self.cap_per_env), dtype=np.uint8)
        self.rew = np.zeros((self.num_envs, self.cap_per_env), dtype=np.float32)
        self.term = np.zeros((self.num_envs, self.cap_per_env), dtype=np.bool_)
        self.trunc = np.zeros((self.num_envs, self.cap_per_env), dtype=np.bool_)
        # reset[e, t] == True means obs[e, t] starts a fresh stack (frames before t are zeroed)
        self.reset = np.ones((self.num_envs, self.cap_per_env), dtype=np.bool_)

        self.ptr = 0  # next write column (0 .. cap_per_env - 1)
        self.size_per_env = 0  # valid columns written so far (up to cap_per_env)

        if self.use_per:
            self.block_size = 64
            self.num_blocks = self.cap_per_env // self.block_size
            self.prio = np.zeros((self.num_envs, self.cap_per_env), dtype=np.float32)
            self.block_sum = np.zeros((self.num_envs, self.num_blocks), dtype=np.float64)
            self.env_sum = np.zeros(self.num_envs, dtype=np.float64)
            self.max_prio = 1.0

    @property
    def total_steps(self) -> int:
        return self.size_per_env * self.num_envs

    def add(
        self,
        obs_frame: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        term: np.ndarray,
        trunc: np.ndarray,
        is_reset_obs: np.ndarray,
    ) -> None:
        """Write one vectorized step across all lanes.

        obs_frame: uint8 [num_envs, 84, 84] — observation BEFORE taking `action`
        is_reset_obs: bool [num_envs] — True if obs_frame starts a clean frame stack
        """
        t = self.ptr
        self.obs[:, t] = obs_frame
        self.act[:, t] = action
        self.rew[:, t] = reward
        self.term[:, t] = term
        self.trunc[:, t] = trunc
        self.reset[:, t] = is_reset_obs
        if self.use_per:
            p_val = self.max_prio ** self.per_alpha
            old = self.prio[:, t].copy()
            self.prio[:, t] = p_val
            b = t // self.block_size
            delta = p_val - old
            self.block_sum[:, b] += delta
            self.env_sum += delta
        self.ptr = (self.ptr + 1) % self.cap_per_env
        if self.size_per_env < self.cap_per_env:
            self.size_per_env += 1

    def update_priorities(self, envs: np.ndarray, times: np.ndarray, priorities: np.ndarray) -> None:
        if not self.use_per:
            return
        p_raw = np.maximum(np.asarray(priorities, dtype=np.float32), 1e-6)
        self.max_prio = max(self.max_prio, float(p_raw.max()))
        p_pow = (p_raw ** self.per_alpha).astype(np.float32)
        self.prio[envs, times] = p_pow
        # Recompute touched blocks cleanly (avoids float drift)
        blocks = times // self.block_size
        eb = np.unique(envs * self.num_blocks + blocks)
        ue = eb // self.num_blocks
        ub = eb % self.num_blocks
        for e, b in zip(ue, ub):
            s = b * self.block_size
            self.block_sum[e, b] = float(self.prio[e, s:s + self.block_size].sum())
        self.env_sum = self.block_sum.sum(axis=1)

    def _build_stacks(self, envs: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Reconstruct uint8 [B, 4, 84, 84] stacks ending at (envs, times), zeroing across resets."""
        B = len(envs)
        C = self.cap_per_env
        out = np.zeros((B, self.stack, 84, 84), dtype=np.uint8)
        # Walk backwards from newest frame (k = stack - 1) to oldest (k = 0).
        # Once a frame has reset==True, all strictly older frames must remain 0.
        alive = np.ones(B, dtype=np.bool_)
        for offset in range(self.stack):
            idx = (times - offset) % C
            slot = self.stack - 1 - offset
            if offset == 0:
                out[:, slot] = self.obs[envs, idx]
            else:
                out[alive, slot] = self.obs[envs[alive], idx[alive]]
            # If THIS frame is a reset boundary, frames older than it are zeroed
            alive &= ~self.reset[envs, idx]
        return out

    def _sample_per_indices(self, k_draw: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 2-level hierarchical stratified proportional sampling."""
        env_cdf = np.cumsum(self.env_sum)
        total = float(env_cdf[-1])
        if total <= 0.0:
            envs = rng.integers(0, self.num_envs, size=k_draw)
            times = rng.integers(0, max(1, self.size_per_env), size=k_draw)
            return envs, times, np.full(k_draw, 1.0 / max(1, self.total_steps), dtype=np.float64)

        seg = total / k_draw
        u = (np.arange(k_draw, dtype=np.float64) + rng.random(k_draw)) * seg
        envs = np.clip(np.searchsorted(env_cdf, u, side="right"), 0, self.num_envs - 1)
        env_base = np.where(envs > 0, env_cdf[envs - 1], 0.0)
        rem_env = np.maximum(0.0, u - env_base)

        # Level 2: block within each sampled env
        blk_cdfs = np.cumsum(self.block_sum[envs], axis=1)  # [k_draw, num_blocks]
        # Vectorized search along axis 1
        blocks = np.clip((blk_cdfs <= rem_env[:, None]).sum(axis=1), 0, self.num_blocks - 1)
        blk_base = np.where(blocks > 0, blk_cdfs[np.arange(k_draw), np.maximum(0, blocks - 1)], 0.0)
        rem_blk = np.maximum(0.0, rem_env - blk_base)

        # Level 3: slot within block (size 64)
        starts = blocks * self.block_size
        offsets = np.arange(self.block_size)[None, :]
        slot_p = self.prio[envs[:, None], starts[:, None] + offsets]  # [k_draw, 64]
        slot_cdfs = np.cumsum(slot_p, axis=1)
        in_blk = np.clip((slot_cdfs <= rem_blk[:, None]).sum(axis=1), 0, self.block_size - 1)
        times = starts + in_blk
        probs = np.maximum(self.prio[envs, times].astype(np.float64), 1e-12) / total
        return envs, times, probs

    def sample(self, batch_size: int, rng: np.random.Generator, per_beta: float = 0.4) -> dict[str, np.ndarray]:
        """Sample a batch of valid n-step transitions."""
        C = self.cap_per_env
        n = self.n_step
        s = self.stack
        full = self.size_per_env == C

        if full:
            max_d = C - s + 1
            min_d = n + 1
            if max_d < min_d:
                raise RuntimeError("Replay buffer too small for stack + n_step")
        else:
            hi = self.size_per_env - n
            if hi <= 0:
                raise RuntimeError("Not enough transitions in replay buffer")

        chosen_e = []
        chosen_t = []
        chosen_r = []
        chosen_d = []
        chosen_p = []
        need = batch_size

        while need > 0:
            k_draw = max(need + 16, int(need * 1.15))
            if self.use_per:
                envs, times, probs = self._sample_per_indices(k_draw, rng)
                if full:
                    dist_behind = (self.ptr - times) % C
                    in_bounds = (dist_behind >= min_d) & (dist_behind <= max_d)
                else:
                    in_bounds = times < hi
            else:
                envs = rng.integers(0, self.num_envs, size=k_draw)
                if full:
                    d = rng.integers(min_d, max_d + 1, size=k_draw)
                    times = (self.ptr - d) % C
                else:
                    times = rng.integers(0, hi, size=k_draw)
                probs = np.ones(k_draw, dtype=np.float64)
                in_bounds = np.ones(k_draw, dtype=np.bool_)

            # Compute n-step returns & done flags along each lane
            R = np.zeros(k_draw, dtype=np.float32)
            done = np.zeros(k_draw, dtype=np.bool_)
            invalid = ~in_bounds
            active = in_bounds.copy()
            g = 1.0
            for k in range(n):
                tk = (times + k) % C
                R += np.where(active, g * self.rew[envs, tk], 0.0)
                t_flag = self.term[envs, tk]
                tr_flag = self.trunc[envs, tk]
                invalid |= active & tr_flag & (~t_flag)
                done |= active & t_flag
                active &= ~(t_flag | tr_flag)
                g *= self.gamma

            ok = ~invalid
            if ok.any():
                # Permute valid candidates so stratified oversampling never drops the top of the CDF
                idx_ok = rng.permutation(np.flatnonzero(ok))[:need]
                chosen_e.append(envs[idx_ok])
                chosen_t.append(times[idx_ok])
                chosen_r.append(R[idx_ok])
                chosen_d.append(done[idx_ok])
                chosen_p.append(probs[idx_ok])
                need -= len(idx_ok)

        envs = np.concatenate(chosen_e)
        times = np.concatenate(chosen_t)
        rewards = np.concatenate(chosen_r)
        dones = np.concatenate(chosen_d)
        probs = np.concatenate(chosen_p)
        next_times = (times + n) % C

        if self.use_per:
            N_valid = max(1, (self.size_per_env - n) * self.num_envs)
            weights = (N_valid * probs) ** (-per_beta)
            weights = (weights / max(float(weights.max()), 1e-12)).astype(np.float32)
        else:
            weights = np.ones(batch_size, dtype=np.float32)

        states = self._build_stacks(envs, times)
        next_states = self._build_stacks(envs, next_times)
        actions = self.act[envs, times].astype(np.int64)

        return {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "dones": dones.astype(np.float32),
            "next_states": next_states,
            "weights": weights,
            "envs": envs,
            "times": times,
        }
