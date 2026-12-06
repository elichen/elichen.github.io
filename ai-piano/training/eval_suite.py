"""3-Tier Evaluation Suite for Piano Genie (Astra §5).

Tier 1: Encoded held-out performances (NLL bits/note, top-1/top-5, melodic vs chord breakdown,
        hard-code directional reversals & ties, repeat agreement, 8-button frequencies,
        endpoint occupancy & consecutive runs, per-button pitch stats, 8x8 transition matrix).
Tier 2: Same-state button interventions (10,000 validation states stratified by register & timing,
        forked across all 8 buttons at T=1.0 and deployment temps: adjacent median-pitch diffs,
        inversion rate, tie rate, median 0->7 span, P(up/same/down)).
Tier 3: Closed-loop gesture replay (100+ held-out validation prefixes + cold starts: sweeps,
        adjacent trills, 0<->7, 32 repeated taps per button, 8 repeats of 4-button motifs,
        uniform mashing, 3-button chords in all 6 arrival orders, crossed with timings & pauses).
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    BOS_PITCH,
    BUTTON_SCALARS,
    CHORD_WINDOW_SEC,
    NUM_BUTTONS,
    NUM_PITCHES,
    compute_causal_timing,
)
from model import PianoDecoder, PianoGenieAutoencoder


def _sample_from_logits(
    logits: torch.Tensor, temperature: float, rng: np.random.Generator
) -> int:
    """Exact deterministic sampling helper (mirrored in JS)."""
    if temperature <= 1e-6:
        return int(logits.argmax().item())
    scaled = (logits.float() / temperature).cpu().numpy()
    scaled = scaled - scaled.max()
    probs = np.exp(scaled)
    probs = probs / probs.sum()
    u = float(rng.random())
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, len(probs) - 1)


def _sample_batch_logits(
    logits: torch.Tensor, temperature: float, generator: torch.Generator
) -> torch.Tensor:
    """Vectorized sampling from [N, 88] logits."""
    if temperature <= 1e-6:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _levenshtein(a: List[int], b: List[int]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


@torch.no_grad()
def eval_tier1_encoded(
    model: PianoGenieAutoencoder,
    pieces: List[dict],
    device: torch.device,
    chunk_len: int = 512,
    max_pieces: Optional[int] = None,
) -> Dict:
    """Tier 1: Per-performance evaluation on encoded held-out performances."""
    model.eval()
    subset = pieces if max_pieces is None else pieces[:max_pieces]

    piece_nll_all: List[float] = []
    piece_nll_mel: List[float] = []
    piece_nll_chd: List[float] = []
    piece_top1_all: List[float] = []
    piece_top5_all: List[float] = []
    piece_rev_rate: List[float] = []
    piece_tie_rate: List[float] = []
    piece_rep_agree: List[float] = []

    btn_counts = np.zeros(NUM_BUTTONS, dtype=np.int64)
    trans_counts = np.zeros((NUM_BUTTONS, NUM_BUTTONS), dtype=np.int64)
    btn_pitch_sum = np.zeros(NUM_BUTTONS, dtype=np.float64)
    btn_pitch_sq = np.zeros(NUM_BUTTONS, dtype=np.float64)
    endpoint_run_lens: List[int] = []
    sat_vals: List[float] = []

    for piece in subset:
        times = piece["times"]
        pitches_np = piece["pitches"].astype(np.int64)
        T = len(pitches_np)
        if T < 8:
            continue

        dt_prev_np, is_cc_np, tid_np = compute_causal_timing(times)
        prev_p_np = np.empty(T, dtype=np.int64)
        prev_p_np[0] = BOS_PITCH
        prev_p_np[1:] = pitches_np[:-1]

        # Encode in non-overlapping chunks (matches bounded training context, avoids OOM on 10k-note pieces)
        q_idx_chunks = []
        q_norm_chunks = []
        for s in range(0, T, chunk_len):
            e = min(T, s + chunk_len)
            p_t = torch.from_numpy(pitches_np[s:e]).unsqueeze(0).to(device)
            tid_t = torch.from_numpy(tid_np[s:e]).unsqueeze(0).to(device)
            z_raw = model.encoder(p_t, tid_t)
            q_out = model.quantizer(z_raw)
            q_idx_chunks.append(q_out["q_idx"].squeeze(0).cpu().numpy())
            q_norm_chunks.append(q_out["q_norm_ste"].squeeze(0))
            sat_vals.append(float(q_out["sat_metric"].item()))

        q_idx_np = np.concatenate(q_idx_chunks, axis=0)
        q_norm_all = torch.cat(q_norm_chunks, dim=0).unsqueeze(0).to(device)

        # Decode full piece causally in one shot (LSTM hidden state carries across whole piece!)
        p_full = torch.from_numpy(pitches_np).unsqueeze(0).to(device)
        pp_full = torch.from_numpy(prev_p_np).unsqueeze(0).to(device)
        tid_full = torch.from_numpy(tid_np).unsqueeze(0).to(device)
        logits, _, _ = model.decoder.forward_with_states(
            q_norm_all, pp_full, tid_full, return_pre_states=False
        )
        logits = logits.squeeze(0)  # [T, 88]
        nll_per_note = F.cross_entropy(logits, p_full.squeeze(0), reduction="none").cpu().numpy()
        bits_per_note = nll_per_note / math.log(2.0)

        top1 = (logits.argmax(dim=-1) == p_full.squeeze(0)).float().cpu().numpy()
        top5_idx = torch.topk(logits, k=5, dim=-1).indices
        top5 = (top5_idx == p_full.squeeze(0).unsqueeze(-1)).any(dim=-1).float().cpu().numpy()

        cc_bool = is_cc_np.astype(bool)
        mel_bool = ~cc_bool

        piece_nll_all.append(float(bits_per_note.mean()))
        if mel_bool.any():
            piece_nll_mel.append(float(bits_per_note[mel_bool].mean()))
        if cc_bool.any():
            piece_nll_chd.append(float(bits_per_note[cc_bool].mean()))
        piece_top1_all.append(float(top1.mean()))
        piece_top5_all.append(float(top5.mean()))

        # Hard-code melodic contour stats (eligible: non-chord, dt <= 0.5s)
        dp = pitches_np[1:] - pitches_np[:-1]
        dq = q_idx_np[1:] - q_idx_np[:-1]
        elig_mel = (~cc_bool[1:]) & (dt_prev_np[1:] <= 0.5)
        nz = elig_mel & (dp != 0)
        if nz.any():
            prod = np.sign(dp[nz]) * np.sign(dq[nz])
            piece_rev_rate.append(float((prod < 0).mean()))
            piece_tie_rate.append(float((prod == 0).mean()))
        zr = elig_mel & (dp == 0)
        if zr.any():
            piece_rep_agree.append(float((dq[zr] == 0).mean()))

        # Button frequencies, pitch distributions, transitions, endpoint runs
        for b in range(NUM_BUTTONS):
            mask_b = q_idx_np == b
            c = int(mask_b.sum())
            btn_counts[b] += c
            if c > 0:
                pb = pitches_np[mask_b].astype(np.float64)
                btn_pitch_sum[b] += pb.sum()
                btn_pitch_sq[b] += (pb * pb).sum()

        np.add.at(trans_counts, (q_idx_np[:-1], q_idx_np[1:]), 1)

        # Consecutive runs on endpoints (0 or 7)
        cur_run = 0
        cur_end = -1
        for b in q_idx_np:
            if b == 0 or b == NUM_BUTTONS - 1:
                if b == cur_end:
                    cur_run += 1
                else:
                    if cur_run > 0:
                        endpoint_run_lens.append(cur_run)
                    cur_end = int(b)
                    cur_run = 1
            else:
                if cur_run > 0:
                    endpoint_run_lens.append(cur_run)
                cur_run = 0
                cur_end = -1
        if cur_run > 0:
            endpoint_run_lens.append(cur_run)

    total_btns = max(1, int(btn_counts.sum()))
    btn_freqs = (btn_counts / total_btns).tolist()
    btn_entropy = float(-sum(f * math.log2(f) for f in btn_freqs if f > 0))
    btn_mean_pitch = [
        float(btn_pitch_sum[b] / btn_counts[b]) if btn_counts[b] > 0 else float("nan")
        for b in range(NUM_BUTTONS)
    ]
    btn_std_pitch = [
        float(
            math.sqrt(
                max(0.0, btn_pitch_sq[b] / btn_counts[b] - (btn_pitch_sum[b] / btn_counts[b]) ** 2)
            )
        )
        if btn_counts[b] > 0
        else float("nan")
        for b in range(NUM_BUTTONS)
    ]
    trans_row_sums = np.maximum(1, trans_counts.sum(axis=1, keepdims=True))
    trans_probs = (trans_counts / trans_row_sums).tolist()

    return {
        "n_pieces": len(piece_nll_all),
        "nll_bits_all": float(np.mean(piece_nll_all)),
        "nll_bits_melodic": float(np.mean(piece_nll_mel)) if piece_nll_mel else float("nan"),
        "nll_bits_chord": float(np.mean(piece_nll_chd)) if piece_nll_chd else float("nan"),
        "perplexity_all": float(2.0 ** np.mean(piece_nll_all)),
        "top1_all": float(np.mean(piece_top1_all)),
        "top5_all": float(np.mean(piece_top5_all)),
        "enc_rev_rate": float(np.mean(piece_rev_rate)) if piece_rev_rate else float("nan"),
        "enc_tie_rate": float(np.mean(piece_tie_rate)) if piece_tie_rate else float("nan"),
        "enc_repeat_agree": float(np.mean(piece_rep_agree)) if piece_rep_agree else float("nan"),
        "btn_freqs": btn_freqs,
        "btn_entropy_bits": btn_entropy,
        "endpoint_occ": float(btn_freqs[0] + btn_freqs[-1]),
        "endpoint_mean_run": float(np.mean(endpoint_run_lens)) if endpoint_run_lens else 0.0,
        "endpoint_p95_run": float(np.percentile(endpoint_run_lens, 95)) if endpoint_run_lens else 0.0,
        "btn_mean_pitch": btn_mean_pitch,
        "btn_std_pitch": btn_std_pitch,
        "sat_metric": float(np.mean(sat_vals)) if sat_vals else 0.0,
        "trans_probs": trans_probs,
    }


@torch.no_grad()
def eval_tier2_interventions(
    model: PianoGenieAutoencoder,
    pieces: List[dict],
    device: torch.device,
    num_states: int = 10000,
    temperatures: Tuple[float, ...] = (1.0, 0.25, 0.0),
    seed: int = 2026,
) -> Dict:
    """Tier 2: Sample validation pre-keypress states stratified across pieces/registers/timing,
    fork each across all 8 buttons, and measure counterfactual monotonic control."""
    model.eval()
    rng = np.random.default_rng(seed)

    # Collect pre-keypress states by running encoder+decoder on validation pieces
    # Stratified sample across pieces
    per_piece_quota = max(20, (num_states * 2) // max(1, len(pieces)))
    h1_list, c1_list, h2_list, c2_list = [], [], [], []
    pp_list, tid_list, cc_list, prev_b_list = [], [], [], []

    for piece in pieces:
        times = piece["times"]
        pitches_np = piece["pitches"].astype(np.int64)
        T = len(pitches_np)
        if T < 64:
            continue
        # Take up to 1024 notes per piece (random slice for speed & diversity)
        start = int(rng.integers(0, max(1, T - 512))) if T > 512 else 0
        end = min(T, start + 512)
        times_s = times[start:end] - times[start]
        p_s = pitches_np[start:end]
        L = len(p_s)

        _, is_cc_np, tid_np = compute_causal_timing(times_s)
        prev_p_np = np.empty(L, dtype=np.int64)
        prev_p_np[0] = BOS_PITCH
        prev_p_np[1:] = p_s[:-1]

        p_t = torch.from_numpy(p_s).unsqueeze(0).to(device)
        pp_t = torch.from_numpy(prev_p_np).unsqueeze(0).to(device)
        tid_t = torch.from_numpy(tid_np).unsqueeze(0).to(device)

        z_raw = model.encoder(p_t, tid_t)
        q_out = model.quantizer(z_raw)
        _, _, pre_states = model.decoder.forward_with_states(
            q_out["q_norm_ste"], pp_t, tid_t, return_pre_states=True
        )
        assert pre_states is not None
        h1_p, c1_p, h2_p, c2_p = pre_states
        q_idx = q_out["q_idx"].squeeze(0).cpu().numpy()

        # Sample positions t in [16, L-1]
        cand = np.arange(16, L)
        take = min(per_piece_quota, len(cand))
        chosen = rng.choice(cand, size=take, replace=False)
        idx_t = torch.from_numpy(chosen).to(device)

        h1_list.append(h1_p[0, idx_t].cpu())
        c1_list.append(c1_p[0, idx_t].cpu())
        h2_list.append(h2_p[0, idx_t].cpu())
        c2_list.append(c2_p[0, idx_t].cpu())
        pp_list.append(prev_p_np[chosen])
        tid_list.append(tid_np[chosen])
        cc_list.append(is_cc_np[chosen])
        prev_b_list.append(q_idx[chosen - 1])

    h1_all = torch.cat(h1_list, dim=0)
    c1_all = torch.cat(c1_list, dim=0)
    h2_all = torch.cat(h2_list, dim=0)
    c2_all = torch.cat(c2_list, dim=0)
    pp_all = np.concatenate(pp_list, axis=0)
    tid_all = np.concatenate(tid_list, axis=0)
    cc_all = np.concatenate(cc_list, axis=0)
    prev_b_all = np.concatenate(prev_b_list, axis=0)

    # Stratify by register (low < 30, mid 30..57, high >= 58) & chord vs melodic
    total_avail = len(pp_all)
    if total_avail > num_states:
        strata_indices = []
        reg = np.where(pp_all < 30, 0, np.where(pp_all < 58, 1, 2))
        strata_keys = reg * 2 + cc_all
        unique_keys = np.unique(strata_keys)
        per_stratum = num_states // len(unique_keys)
        used = np.zeros(total_avail, dtype=bool)
        for k in unique_keys:
            locs = np.where(strata_keys == k)[0]
            take = min(per_stratum, len(locs))
            pick = rng.choice(locs, size=take, replace=False)
            strata_indices.append(pick)
            used[pick] = True
        picked = np.concatenate(strata_indices)
        if len(picked) < num_states:
            rem = np.where(~used)[0]
            extra = rng.choice(rem, size=min(num_states - len(picked), len(rem)), replace=False)
            picked = np.concatenate([picked, extra])
    else:
        picked = np.arange(total_avail)

    N = len(picked)
    h1_s = h1_all[picked]
    c1_s = c1_all[picked]
    h2_s = h2_all[picked]
    c2_s = c2_all[picked]
    pp_s = torch.from_numpy(pp_all[picked])
    tid_s = torch.from_numpy(tid_all[picked])
    cc_s = cc_all[picked]
    prev_b_s = prev_b_all[picked]

    # Batched forward across all 8 buttons
    btn_scalars = torch.tensor(BUTTON_SCALARS, dtype=torch.float32, device=device)
    logits_8_chunks = []
    bs = 1024
    for s in range(0, N, bs):
        e = min(N, s + bs)
        n_b = e - s
        h1_8 = h1_s[s:e].to(device).unsqueeze(1).expand(n_b, NUM_BUTTONS, -1).reshape(n_b * NUM_BUTTONS, -1)
        c1_8 = c1_s[s:e].to(device).unsqueeze(1).expand(n_b, NUM_BUTTONS, -1).reshape(n_b * NUM_BUTTONS, -1)
        h2_8 = h2_s[s:e].to(device).unsqueeze(1).expand(n_b, NUM_BUTTONS, -1).reshape(n_b * NUM_BUTTONS, -1)
        c2_8 = c2_s[s:e].to(device).unsqueeze(1).expand(n_b, NUM_BUTTONS, -1).reshape(n_b * NUM_BUTTONS, -1)
        pp_8 = pp_s[s:e].to(device).unsqueeze(1).expand(n_b, NUM_BUTTONS).reshape(n_b * NUM_BUTTONS)
        tid_8 = tid_s[s:e].to(device).unsqueeze(1).expand(n_b, NUM_BUTTONS).reshape(n_b * NUM_BUTTONS)
        b_8 = btn_scalars.unsqueeze(0).expand(n_b, NUM_BUTTONS).reshape(n_b * NUM_BUTTONS)

        l8, _, _ = model.decoder.step(b_8, pp_8, tid_8, (h1_8, c1_8, h2_8, c2_8))
        logits_8_chunks.append(l8.view(n_b, NUM_BUTTONS, NUM_PITCHES).cpu())

    logits_8 = torch.cat(logits_8_chunks, dim=0)  # [N, 8, 88]
    pp_np = pp_s.numpy()
    mel_mask = cc_s == 0

    results: Dict[str, dict] = {"num_states": int(N), "by_temp": {}}
    p_vals = torch.arange(NUM_PITCHES, dtype=torch.float32)

    for temp in temperatures:
        if temp > 1e-6:
            probs = F.softmax(logits_8.float() / temp, dim=-1)  # [N, 8, 88]
        else:
            # Greedy one-hot
            argm = logits_8.argmax(dim=-1)
            probs = F.one_hot(argm, NUM_PITCHES).float()

        cdf = torch.cumsum(probs, dim=-1)  # [N, 8, 88]
        # Median pitch of distribution: first k where cdf >= 0.5
        med_pitch = (cdf >= 0.5).float().argmax(dim=-1).numpy()  # [N, 8]
        exp_pitch = (probs * p_vals.view(1, 1, NUM_PITCHES)).sum(dim=-1).numpy()  # [N, 8]

        # Exact CDF stochastic dominance violation (1-Wasserstein semitones)
        cdf_inv = F.relu(cdf[:, 1:, :-1] - cdf[:, :-1, :-1]).sum(dim=-1).numpy()  # [N, 7]

        # Focus on melodic states for primary button ordering stats
        med_m = med_pitch[mel_mask]
        exp_m = exp_pitch[mel_mask]
        adj_med_diff = med_m[:, 1:] - med_m[:, :-1]  # [Nm, 7]
        adj_exp_diff = exp_m[:, 1:] - exp_m[:, :-1]  # [Nm, 7]

        # Probability of moving up / same / down relative to prev_pitch when pressing b vs prev_b
        pp_m = pp_np[mel_mask]
        pb_m = prev_b_s[mel_mask]
        probs_m = probs[mel_mask].numpy()  # [Nm, 8, 88]

        up_dir_up, up_dir_same, up_dir_down = [], [], []
        dn_dir_up, dn_dir_same, dn_dir_down = [], [], []
        sm_dir_up, sm_dir_same, sm_dir_down = [], [], []

        for b in range(NUM_BUTTONS):
            # Vectorized over states for button b
            p_b = probs_m[:, b, :]  # [Nm, 88]
            k_grid = np.arange(NUM_PITCHES)[None, :]  # [1, 88]
            pp_col = pp_m[:, None]
            prob_up = (p_b * (k_grid > pp_col)).sum(axis=1)
            prob_same = (p_b * (k_grid == pp_col)).sum(axis=1)
            prob_down = (p_b * (k_grid < pp_col)).sum(axis=1)

            m_up = b > pb_m
            m_dn = b < pb_m
            m_sm = b == pb_m
            if m_up.any():
                up_dir_up.append(prob_up[m_up].mean())
                up_dir_same.append(prob_same[m_up].mean())
                up_dir_down.append(prob_down[m_up].mean())
            if m_dn.any():
                dn_dir_up.append(prob_up[m_dn].mean())
                dn_dir_same.append(prob_same[m_dn].mean())
                dn_dir_down.append(prob_down[m_dn].mean())
            if m_sm.any():
                sm_dir_up.append(prob_up[m_sm].mean())
                sm_dir_same.append(prob_same[m_sm].mean())
                sm_dir_down.append(prob_down[m_sm].mean())

        results["by_temp"][f"{temp:.2f}"] = {
            "adj_median_diffs": [float(np.median(adj_med_diff[:, j])) for j in range(7)],
            "adj_mean_exp_diffs": [float(np.mean(adj_exp_diff[:, j])) for j in range(7)],
            "adj_median_inv_rate": float((adj_med_diff < 0).mean()),
            "adj_median_tie_rate": float((adj_med_diff == 0).mean()),
            "adj_exp_inv_rate": float((adj_exp_diff < 0).mean()),
            "cdf_1w_inversion_semitones": float(cdf_inv[mel_mask].mean()),
            "span_0_to_7_median": float(np.median(med_m[:, 7] - med_m[:, 0])),
            "span_0_to_7_mean_exp": float(np.mean(exp_m[:, 7] - exp_m[:, 0])),
            "when_btn_up_P_up_same_down": [
                float(np.mean(up_dir_up)),
                float(np.mean(up_dir_same)),
                float(np.mean(up_dir_down)),
            ],
            "when_btn_down_P_up_same_down": [
                float(np.mean(dn_dir_up)),
                float(np.mean(dn_dir_same)),
                float(np.mean(dn_dir_down)),
            ],
            "when_btn_same_P_up_same_down": [
                float(np.mean(sm_dir_up)),
                float(np.mean(sm_dir_same)),
                float(np.mean(sm_dir_down)),
            ],
        }

    return results


@torch.no_grad()
def _build_val_prefixes(
    model: PianoGenieAutoencoder,
    pieces: List[dict],
    device: torch.device,
    num_prefixes: int = 100,
    prefix_len: int = 48,
    seed: int = 777,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, np.ndarray, np.ndarray]:
    """Encode & warm up decoder on `num_prefixes` held-out validation prefixes + 20 cold starts."""
    rng = np.random.default_rng(seed)
    h1_l, c1_l, h2_l, c2_l = [], [], [], []
    last_p_l, last_t_l, is_cold_l = [], [], []

    # 1. Warm starts from validation pieces
    eligible = [p for p in pieces if len(p["pitches"]) >= prefix_len + 16]
    for i in range(num_prefixes):
        piece = eligible[i % len(eligible)]
        max_s = len(piece["pitches"]) - prefix_len
        s = int(rng.integers(0, max_s + 1))
        e = s + prefix_len
        times = piece["times"][s:e] - piece["times"][s]
        pitches = piece["pitches"][s:e].astype(np.int64)
        _, _, tid = compute_causal_timing(times)
        prev_p = np.empty(prefix_len, dtype=np.int64)
        prev_p[0] = BOS_PITCH
        prev_p[1:] = pitches[:-1]

        p_t = torch.from_numpy(pitches).unsqueeze(0).to(device)
        pp_t = torch.from_numpy(prev_p).unsqueeze(0).to(device)
        tid_t = torch.from_numpy(tid).unsqueeze(0).to(device)

        q_out = model.quantizer(model.encoder(p_t, tid_t))
        # Step through prefix to get exact final (h1, c1, h2, c2)
        st = model.decoder.init_state(1, device)
        qn = q_out["q_norm_ste"].squeeze(0)
        for t in range(prefix_len):
            _, _, st = model.decoder.step(qn[t : t + 1], pp_t[0, t : t + 1], tid_t[0, t : t + 1], st)
        h1_l.append(st[0])
        c1_l.append(st[1])
        h2_l.append(st[2])
        c2_l.append(st[3])
        last_p_l.append(int(pitches[-1]))
        last_t_l.append(float(times[-1]))
        is_cold_l.append(False)

    # 2. 20 cold starts
    H = model.decoder.hidden_dim
    for _ in range(20):
        z = torch.zeros(1, H, device=device)
        h1_l.append(z)
        c1_l.append(z.clone())
        h2_l.append(z.clone())
        c2_l.append(z.clone())
        last_p_l.append(BOS_PITCH)
        last_t_l.append(0.0)
        is_cold_l.append(True)

    state = (
        torch.cat(h1_l, dim=0),
        torch.cat(c1_l, dim=0),
        torch.cat(h2_l, dim=0),
        torch.cat(c2_l, dim=0),
    )
    last_p = torch.tensor(last_p_l, dtype=torch.long, device=device)
    return state, last_p, np.array(last_t_l, dtype=np.float64), np.array(is_cold_l, dtype=bool)


@torch.no_grad()
def _replay_gesture_batch(
    decoder: PianoDecoder,
    init_state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    init_prev_pitch: torch.Tensor,
    is_cold: np.ndarray,
    buttons: List[int],
    dts: List[float],
    temperature: float,
    device: torch.device,
    seed: int = 999,
) -> np.ndarray:
    """Run closed-loop batched replay of a gesture (buttons, dts) from all N starting states.

    Returns emitted pitches array of shape [N, len(buttons)].
    """
    N = init_prev_pitch.shape[0]
    L = len(buttons)
    btn_scalars = torch.tensor(BUTTON_SCALARS, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Compute causal timing for warm starts (t_0 = dts[0] after prefix) and cold starts (t_0 = BOS)
    # Build onset timestamps relative to last prefix note at t=0
    times_warm = np.cumsum(np.array(dts, dtype=np.float64))
    # Prepend dummy anchor at t=0 so event 0 has elapsed time dts[0]
    _, _, tid_warm_full = compute_causal_timing(np.concatenate([[0.0], times_warm]))
    tid_warm = tid_warm_full[1:]
    # For cold starts, event 0 is BOS (timing_id=0), subsequent events follow times_warm - times_warm[0]
    _, _, tid_cold = compute_causal_timing(times_warm - times_warm[0])

    tid_mat = np.zeros((N, L), dtype=np.int64)
    tid_mat[~is_cold] = tid_warm[None, :]
    tid_mat[is_cold] = tid_cold[None, :]
    tid_tensor = torch.from_numpy(tid_mat).to(device)

    st = tuple(x.clone() for x in init_state)
    prev_p = init_prev_pitch.clone()
    emitted = np.zeros((N, L), dtype=np.int64)

    for step_idx in range(L):
        b_s = btn_scalars[buttons[step_idx]].expand(N)
        logits, _, st = decoder.step(b_s, prev_p, tid_tensor[:, step_idx], st)
        p_out = _sample_batch_logits(logits, temperature, gen)
        emitted[:, step_idx] = p_out.cpu().numpy()
        prev_p = p_out

    return emitted


@torch.no_grad()
def eval_tier3_gestures(
    model: PianoGenieAutoencoder,
    pieces: List[dict],
    device: torch.device,
    temperature: float = 0.25,
    num_prefixes: int = 100,
    seed: int = 777,
) -> Dict:
    """Tier 3: Comprehensive closed-loop human-gesture replay benchmark (Astra §5)."""
    model.eval()
    init_state, init_pp, _, is_cold = _build_val_prefixes(
        model, pieces, device, num_prefixes=num_prefixes, seed=seed
    )
    dec = model.decoder

    def dir_stats(emitted: np.ndarray, buttons: List[int], start_idx: int = 1) -> dict:
        dp = emitted[:, start_idx:] - emitted[:, start_idx - 1 : -1]
        db = np.array(buttons[start_idx:]) - np.array(buttons[start_idx - 1 : -1])
        sign_db = np.sign(db)[None, :]
        nz = sign_db != 0
        wrong = (np.sign(dp) * sign_db < 0)[np.broadcast_to(nz, dp.shape)]
        tie = (dp == 0)[np.broadcast_to(nz, dp.shape)]
        strict = (np.sign(dp) * sign_db > 0)[np.broadcast_to(nz, dp.shape)]
        big_leap = (np.abs(dp) > 12).mean()
        edge_occ = ((emitted <= 2) | (emitted >= 85)).mean()
        return {
            "wrong_dir": float(wrong.mean()),
            "tie": float(tie.mean()),
            "strict_correct": float(strict.mean()),
            "leap_gt_12": float(big_leap),
            "edge_occ": float(edge_occ),
        }

    report: Dict[str, dict] = {"temperature": temperature, "num_prefixes": num_prefixes, "num_cold": 20}

    # 1. Mid-register sweeps (2->6, 6->2) and full sweeps (0->7, 7->0) across 80/200/500 ms
    sweep_mid_wrong, sweep_mid_tie, sweep_mid_strict, sweep_mid_leap = [], [], [], []
    sweep_full_wrong, sweep_full_tie, sweep_full_strict = [], [], []
    for dt_ms in (80, 200, 500):
        dt_s = dt_ms / 1000.0
        for name, btns in [
            ("mid_up", [2, 3, 4, 5, 6]),
            ("mid_dn", [6, 5, 4, 3, 2]),
            ("full_up", [0, 1, 2, 3, 4, 5, 6, 7]),
            ("full_dn", [7, 6, 5, 4, 3, 2, 1, 0]),
        ]:
            em = _replay_gesture_batch(
                dec, init_state, init_pp, is_cold, btns, [dt_s] * len(btns), temperature, device, seed + dt_ms
            )
            st = dir_stats(em, btns)
            if name.startswith("mid"):
                sweep_mid_wrong.append(st["wrong_dir"])
                sweep_mid_tie.append(st["tie"])
                sweep_mid_strict.append(st["strict_correct"])
                sweep_mid_leap.append(st["leap_gt_12"])
            else:
                sweep_full_wrong.append(st["wrong_dir"])
                sweep_full_tie.append(st["tie"])
                sweep_full_strict.append(st["strict_correct"])
    report["sweeps_mid"] = {
        "wrong_dir": float(np.mean(sweep_mid_wrong)),
        "tie": float(np.mean(sweep_mid_tie)),
        "strict_correct": float(np.mean(sweep_mid_strict)),
        "leap_gt_12": float(np.mean(sweep_mid_leap)),
    }
    report["sweeps_full"] = {
        "wrong_dir": float(np.mean(sweep_full_wrong)),
        "tie": float(np.mean(sweep_full_tie)),
        "strict_correct": float(np.mean(sweep_full_strict)),
    }

    # 2. Adjacent trills (all 7 pairs) + 0<->7 trill at 80ms and 200ms
    adj_alt, adj_wrong, adj_tie = [], [], []
    for b in range(7):
        btns = [b, b + 1] * 8  # 16 notes
        for dt_s in (0.08, 0.20):
            em = _replay_gesture_batch(
                dec, init_state, init_pp, is_cold, btns, [dt_s] * len(btns), temperature, device, seed + 100 + b
            )
            st = dir_stats(em, btns)
            adj_alt.append(st["strict_correct"])
            adj_wrong.append(st["wrong_dir"])
            adj_tie.append(st["tie"])
    em_07 = _replay_gesture_batch(
        dec, init_state, init_pp, is_cold, [0, 7] * 8, [0.15] * 16, temperature, device, seed + 199
    )
    st_07 = dir_stats(em_07, [0, 7] * 8)
    report["trills_adjacent"] = {
        "alternation_rate": float(np.mean(adj_alt)),
        "wrong_dir": float(np.mean(adj_wrong)),
        "tie": float(np.mean(adj_tie)),
    }
    report["trill_0_7"] = st_07

    # 3. 32 repeated taps on each button 0..7 (measures intentional same-button pitch repetition)
    rep_same_by_btn = []
    rep_edge_by_btn = []
    for b in range(NUM_BUTTONS):
        btns = [b] * 32
        em = _replay_gesture_batch(
            dec, init_state, init_pp, is_cold, btns, [0.20] * 32, temperature, device, seed + 200 + b
        )
        same_rate = float((em[:, 1:] == em[:, :-1]).mean())
        edge_rate = float(((em <= 2) | (em >= 85)).mean())
        rep_same_by_btn.append(same_rate)
        rep_edge_by_btn.append(edge_rate)
    report["repeated_taps_32"] = {
        "mean_same_pitch_rate": float(np.mean(rep_same_by_btn)),
        "by_button": rep_same_by_btn,
        "edge_occ": float(np.mean(rep_edge_by_btn)),
    }

    # 4. Motif replay: 8 repeats of 4-button motif (edit distance between successive interval sequences)
    motif_dists = []
    for m_idx, motif in enumerate([[1, 3, 5, 4], [2, 5, 3, 6]]):
        btns = motif * 8
        em = _replay_gesture_batch(
            dec, init_state, init_pp, is_cold, btns, [0.20] * len(btns), temperature, device, seed + 300 + m_idx
        )
        # Compare interval sequence (length 3) of repeat r vs r+1
        for n_i in range(em.shape[0]):
            seqs = []
            for r in range(8):
                seg = em[n_i, r * 4 : (r + 1) * 4]
                seqs.append((seg[1:] - seg[:-1]).tolist())
            for r in range(7):
                motif_dists.append(_levenshtein(seqs[r], seqs[r + 1]))
    report["motif_8x4"] = {
        "mean_interval_edit_dist": float(np.mean(motif_dists)),
        "exact_interval_repeat_rate": float(np.mean([d == 0 for d in motif_dists])),
    }

    # 5. Uniform random mashing (64 taps) + pauses (0.5s, 2s, 5s)
    rng_m = np.random.default_rng(seed + 400)
    mash_btns = rng_m.integers(0, NUM_BUTTONS, size=64).tolist()
    mash_dts = [0.20] * 64
    for pos, pause in [(16, 0.5), (32, 2.0), (48, 5.0)]:
        mash_dts[pos] = pause
    em_mash = _replay_gesture_batch(
        dec, init_state, init_pp, is_cold, mash_btns, mash_dts, temperature, device, seed + 401
    )
    report["uniform_mash_with_pauses"] = dir_stats(em_mash, mash_btns)

    # 6. 3-button chords in ALL 6 arrival orders across 5, 15, 25, 35 ms spreads
    dup_by_spread: Dict[str, float] = {}
    all_dups = []
    for spread_ms in (5, 15, 25, 35):
        step_dt = (spread_ms / 1000.0) / 2.0  # 3 notes spanning spread_ms total
        spread_dups = []
        for base_chord in [(1, 4, 6), (2, 4, 7)]:
            for perm in itertools.permutations(base_chord):
                # Trigger 4 chords separated by 0.4s
                btns = list(perm) * 4
                dts = []
                for c_i in range(4):
                    dts.extend([0.40, step_dt, step_dt])
                em_ch = _replay_gesture_batch(
                    dec, init_state, init_pp, is_cold, btns, dts, temperature, device, seed + 500 + spread_ms
                )
                # Check duplicate pitches within each 3-note chord
                for c_i in range(4):
                    triad = em_ch[:, c_i * 3 : (c_i + 1) * 3]
                    has_dup = (
                        (triad[:, 0] == triad[:, 1])
                        | (triad[:, 1] == triad[:, 2])
                        | (triad[:, 0] == triad[:, 2])
                    )
                    spread_dups.append(float(has_dup.mean()))
        dup_by_spread[f"{spread_ms}ms"] = float(np.mean(spread_dups))
        if spread_ms <= 20:
            all_dups.append(dup_by_spread[f"{spread_ms}ms"])
    report["chords_3btn_all_6_orders"] = {
        "dup_rate_le_20ms": float(np.mean(all_dups)),
        "dup_rate_by_spread": dup_by_spread,
    }

    return report
