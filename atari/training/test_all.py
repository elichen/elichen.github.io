"""Unit tests for raw C51 projection, per-lane replay buffer, and TF.js export parity."""
import os
import subprocess
import tempfile
import numpy as np
import torch

from model import ImpalaC51Net, make_support_values, project_raw_c51, export_tfjs
from replay import VectorReplayBuffer


def test_projection_exact_mean():
    support = torch.tensor(make_support_values(51, 0.0, 260.0), dtype=torch.float32)
    # 1. Terminal 10-point dot: E[proj] MUST equal 10.0000 (not 16.1!)
    probs = torch.zeros((4, 51), dtype=torch.float32)
    probs[:, 0] = 1.0  # deterministic mass at atom 0
    rewards = torch.tensor([10.0, float(support[7].item()), 0.0, float(support[-1].item()) + 5000.0])
    dones = torch.ones(4, dtype=torch.float32)
    proj, ovf = project_raw_c51(probs, rewards, dones, gamma_n=0.997**3, support=support)
    means = (proj * support).sum(dim=1)
    assert abs(means[0].item() - 10.0) < 1e-4, f"10pt dot inflated to {means[0].item()}"
    assert abs(means[1].item() - support[7].item()) < 1e-3, f"exact atom mismatch {means[1].item()}"
    assert abs(means[2].item() - 0.0) < 1e-6, f"zero mismatch {means[2].item()}"
    assert abs(means[3].item() - support[-1].item()) < 1e-2, f"upper clamp mismatch {means[3].item()}"
    assert abs(ovf.item() - 0.25) < 1e-6, f"overflow mass expected 0.25, got {ovf.item()}"

    # 2. Non-terminal multi-atom mixture: E[proj] must equal R + gamma^n * E[V]
    p2 = torch.softmax(torch.randn(8, 51), dim=-1)
    r2 = torch.tensor([0.0, 10.0, 50.0, 200.0, 400.0, 800.0, 1600.0, 5000.0])
    d2 = torch.zeros(8)
    gamma_n = 0.997 ** 3
    # Keep mass away from top bins so nothing clips
    p2[:, 35:] = 0.0
    p2 = p2 / p2.sum(dim=1, keepdim=True)
    proj2, ovf2 = project_raw_c51(p2, r2, d2, gamma_n=gamma_n, support=support)
    expected = r2 + gamma_n * (p2 * support).sum(dim=1)
    actual = (proj2 * support).sum(dim=1)
    err = (actual - expected).abs().max().item()
    assert err < 1e-2, f"Mixture mean preservation failed: max err={err}"
    assert ovf2.item() == 0.0
    print(f"PASS test_projection_exact_mean (10pt={means[0].item():.5f}, mix max_err={err:.5f})")


def test_replay_life_loss_and_wrap():
    gamma = 0.9
    buf = VectorReplayBuffer(num_envs=2, capacity=40, n_step=3, gamma=gamma, stack=4)
    # Write 24 steps per env (wraps around cap_per_env=20! ptr=4, valid times=[7..20])
    # Lane 0: life loss at t=11 (rew=50, term=True), normal steps otherwise (rew=1)
    # Lane 1: pure truncation at t=15 (rew=7, trunc=True, term=False)
    is_reset = np.array([True, True])
    for t in range(24):
        obs = np.full((2, 84, 84), t + 1, dtype=np.uint8)
        act = np.array([t % 6, 10 + (t % 6)], dtype=np.uint8)
        rew = np.array([50.0 if t == 11 else 1.0, 7.0 if t == 15 else 2.0], dtype=np.float32)
        term = np.array([t == 11, False], dtype=np.bool_)
        trunc = np.array([False, t == 15], dtype=np.bool_)
        buf.add(obs, act, rew, term, trunc, is_reset)
        is_reset = term | trunc

    # Verify exact stacks on Lane 0:
    # t=12 is immediately after life loss at t=11 -> reset[0, 12] == True -> stack must be [0, 0, 0, 13]!
    st12 = buf._build_stacks(np.array([0]), np.array([12]))
    vals12 = [int(st12[0, k, 0, 0]) for k in range(4)]
    assert vals12 == [0, 0, 0, 13], f"Post-life-loss stack wrong: {vals12}"

    # t=13 is 1 step after life loss -> stack must be [0, 0, 13, 14]!
    st13 = buf._build_stacks(np.array([0]), np.array([13]))
    vals13 = [int(st13[0, k, 0, 0]) for k in range(4)]
    assert vals13 == [0, 0, 13, 14], f"t+1 post-life-loss stack wrong: {vals13}"

    # t=22 (wrapped to slot 2, frames 19,20,21,22 -> values 20,21,22,23)
    st22 = buf._build_stacks(np.array([0]), np.array([2]))
    vals22 = [int(st22[0, k, 0, 0]) for k in range(4)]
    assert vals22 == [20, 21, 22, 23], f"Wrapped stack wrong: {vals22}"

    # Verify n-step sampling handles life-loss on step 2 of 3 AND filters pure truncation on lane 1
    rng = np.random.default_rng(0)
    batch = buf.sample(1024, rng)
    # Lane 0, t=10 (newest frame == 11, action < 10):
    # t=10 (rew=1), t=11 (rew=50, term=True) -> R = 1 + 0.9*50 = 46.0, done=1.0!
    mask_t10 = (batch["states"][:, 3, 0, 0] == 11) & (batch["actions"] < 10)
    assert mask_t10.any(), "Expected samples from lane 0 t=10"
    assert np.allclose(batch["rewards"][mask_t10], 46.0), f"Wrong 3-step life-loss return: {batch['rewards'][mask_t10][:5]}"
    assert np.all(batch["dones"][mask_t10] == 1.0), "Life-loss step must have done=1.0"

    # Lane 1, t in {13, 14, 15} (newest frame in {14, 15, 16}, action >= 10) crosses pure trunc at t=15:
    # MUST be filtered out completely!
    mask_trunc = (batch["actions"] >= 10) & np.isin(batch["states"][:, 3, 0, 0], [14, 15, 16])
    assert not mask_trunc.any(), f"Pure truncation transitions leaked into batch: {mask_trunc.sum()}"
    print("PASS test_replay_life_loss_and_wrap")


def test_export_and_tfjs_parity():
    support = make_support_values(51, 0.0, 260.0)
    net = ImpalaC51Net(num_actions=9, support_values=support, width_scale=2, hidden_dim=512, use_spectral_norm=True)
    # Give non-zero head weights so Q values are non-trivial across all actions
    with torch.no_grad():
        net.advantage.weight.normal_(0, 0.05)
        net.value.weight.normal_(0, 0.05)
        # Run a forward pass in train mode to update spectral norm u/v vectors
        net.train()
        _ = net.q_values(torch.randint(0, 256, (4, 4, 84, 84), dtype=torch.uint8))

    states_nhwc = np.random.default_rng(42).integers(0, 256, (8, 84, 84, 4), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        stats = export_tfjs(net, tmp, training_steps=123456, test_states_nhwc=states_nhwc)
        print(f"Exported: {stats}")
        # Run Node TF.js policy_check.mjs!
        policy_check = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools", "policy_check.mjs"))
        r = subprocess.run(["node", policy_check, tmp], capture_output=True, text=True)
        print("policy_check.mjs:", r.stdout.strip(), r.stderr.strip())
        assert r.returncode == 0, f"TF.js parity check FAILED: {r.stdout} {r.stderr}"
    print("PASS test_export_and_tfjs_parity")


def test_per_replay():
    import time
    buf = VectorReplayBuffer(num_envs=64, capacity=64 * 128, n_step=3, gamma=0.997, stack=4, use_per=True, per_alpha=0.5)
    rng = np.random.default_rng(0)
    is_reset = np.ones(64, dtype=np.bool_)
    for t in range(160):  # wraps around 128!
        obs = np.full((64, 84, 84), t % 250, dtype=np.uint8)
        act = rng.integers(0, 9, size=64, dtype=np.uint8)
        rew = np.where(t == 50, 1600.0, 0.0).astype(np.float32)
        term = np.zeros(64, dtype=np.bool_)
        trunc = np.zeros(64, dtype=np.bool_)
        buf.add(obs, act, rew, term, trunc, is_reset)
        is_reset = np.zeros(64, dtype=np.bool_)

    # Boost priority on a single slot (env=3, t=60) and verify it gets sampled way more often
    buf.update_priorities(np.array([3]), np.array([60]), np.array([10000.0]))
    b0 = buf.sample(256, rng, per_beta=0.4)
    hits0 = int(((b0["envs"] == 3) & (b0["times"] == 60)).sum())
    assert hits0 >= 2, f"High-priority slot should be oversampled in first batch, got {hits0}"
    t0 = time.time()
    for _ in range(20):
        b = buf.sample(256, rng, per_beta=0.4)
        buf.update_priorities(b["envs"], b["times"], rng.random(256) + 0.1)
    dt_ms = (time.time() - t0) / 20 * 1000
    assert b["weights"].min() > 0.0 and b["weights"].max() <= 1.0001
    # Regression test: equal priorities on a full ring MUST sample all 64 lanes uniformly!
    counts = np.zeros(64, dtype=np.int64)
    buf2 = VectorReplayBuffer(num_envs=64, capacity=64 * 128, n_step=3, gamma=0.997, stack=4, use_per=True, per_alpha=0.5)
    is_reset = np.ones(64, dtype=np.bool_)
    for t in range(140):
        buf2.add(np.zeros((64, 84, 84), np.uint8), np.zeros(64, np.uint8), np.zeros(64, np.float32),
                 np.zeros(64, np.bool_), np.zeros(64, np.bool_), is_reset)
        is_reset = np.zeros(64, np.bool_)
    for _ in range(200):
        bu = buf2.sample(256, rng, per_beta=0.4)
        np.add.at(counts, bu["envs"], 1)
    # Expected 800 per lane (51,200 / 64); verify lanes 57..63 are NOT starved!
    assert counts.min() > 600 and counts.max() < 1000, f"Lane bias detected: min={counts.min()} max={counts.max()} tail={counts[56:]}"
    print(f"PASS test_per_replay (hits0={hits0}, sample+update={dt_ms:.2f} ms, lane min/max={counts.min()}/{counts.max()})")


if __name__ == "__main__":
    test_projection_exact_mean()
    test_replay_life_loss_and_wrap()
    test_per_replay()
    test_export_and_tfjs_parity()
    print("ALL TESTS PASSED!")
