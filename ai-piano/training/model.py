"""Piano Genie discrete-bottleneck autoencoder (IQAE / Tanh-FSQ) + Counterfactual CDF Decoder + Velocity Head."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BUTTON_SCALARS,
    NUM_BUTTONS,
    NUM_PITCHES,
    NUM_VEL_BINS,
    PITCH_VOCAB,
    TIMING_VOCAB,
    gap_weight_from_dt,
)


class IQAEQuantizer(nn.Module):
    """1D Integer-Quantized Autoencoder bottleneck (Donahue et al. 2019).

    Maps raw scalar z_raw -> 8 ordered levels in [-1, 1] with explicit
    straight-through gradient through the ENTIRE clamp-and-round operation,
    plus quadratic range penalty max(|z_raw| - 1, 0)^2.
    """

    def __init__(self, num_levels: int = NUM_BUTTONS) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.half_span = (num_levels - 1) / 2.0  # 3.5 for 8 buttons

    def forward(self, z_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Map [-1, 1] linearly to [0, 7]
        u_raw = (z_raw + 1.0) * self.half_span
        u_hard = torch.round(torch.clamp(u_raw, 0.0, float(self.num_levels - 1)))
        # Straight-through through ENTIRE clamp-and-round: d(u_ste)/d(u_raw) = 1 everywhere
        u_ste = u_raw + (u_hard - u_raw).detach()
        q_norm_ste = u_ste / self.half_span - 1.0
        q_idx = u_hard.long()

        # Margin / range penalty on raw scalar
        margin_loss = torch.mean(F.relu(torch.abs(z_raw) - 1.0) ** 2)
        frac_oor = (torch.abs(z_raw) > 1.0).float().mean()
        return {
            "q_norm_ste": q_norm_ste,  # [-1, 1] forward, grad flows into encoder!
            "u_ste": u_ste,            # [0..7] forward, grad flows into encoder!
            "q_idx": q_idx,            # integer 0..7
            "margin_loss": margin_loss,
            "sat_metric": frac_oor,
        }


class TanhFSQQuantizer(nn.Module):
    """1D Finite Scalar Quantization (Mentzer et al. 2023) for even L=8 ordered buttons.

    Uses equal-width bins in tanh space:
      u_cont = (L/2 * (1 - eps)) * tanh(z_raw) + (L - 1) / 2
    For L=8: u_cont in (-0.496, 7.496), exact midpoint 3.5 at z_raw=0,
    so round(u_cont) produces {0..7} with uniform width 1.0 for every bin
    including endpoints 0 and 7, while retaining the tanh derivative in STE.
    """

    def __init__(self, num_levels: int = NUM_BUTTONS, eps: float = 1e-3) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.half_span = (num_levels - 1) / 2.0  # 3.5
        self.scale = (num_levels / 2.0) * (1.0 - eps)  # 3.996

    def forward(self, z_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        t = torch.tanh(z_raw)
        u_cont = self.scale * t + self.half_span
        u_hard = torch.round(u_cont).clamp(0.0, float(self.num_levels - 1))
        # Straight-through through round only; retains smooth tanh derivative
        u_ste = u_cont + (u_hard - u_cont).detach()
        q_norm_ste = u_ste / self.half_span - 1.0
        q_idx = u_hard.long()

        margin_loss = torch.zeros((), device=z_raw.device, dtype=z_raw.dtype)
        frac_sat = (torch.abs(t) > 0.95).float().mean()
        return {
            "q_norm_ste": q_norm_ste,
            "u_ste": u_ste,
            "q_idx": q_idx,
            "margin_loss": margin_loss,
            "sat_metric": frac_sat,
        }


class PianoEncoder(nn.Module):
    """Training-only bidirectional LSTM encoder mapping (pitch, timing) -> scalar z_raw."""

    def __init__(
        self,
        pitch_emb_dim: int = 32,
        timing_emb_dim: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.pitch_emb = nn.Embedding(NUM_PITCHES, pitch_emb_dim)
        self.timing_emb = nn.Embedding(TIMING_VOCAB, timing_emb_dim)
        self.bilstm = nn.LSTM(
            input_size=pitch_emb_dim + timing_emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(hidden_dim * 2, 1)
        # Small init so initial z_raw spans [-1, 1] cleanly without saturating
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.proj.bias)

    def forward(self, pitch: torch.Tensor, timing_id: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.pitch_emb(pitch), self.timing_emb(timing_id)], dim=-1)
        h, _ = self.bilstm(x)
        return self.proj(h).squeeze(-1)  # [B, T]


class PianoDecoder(nn.Module):
    """Browser-exported causal 2-layer LSTM decoder.

    Input at step t: [q_norm_t (1), prev_pitch_emb (32), timing_emb (16)] -> 49D
    Architecture: LSTM(H) -> LSTM(H) -> Linear(H, 88)
    Explicitly separates lstm1 and lstm2 so pre-keypress states (h1, c1, h2, c2)
    are trivially accessible for counterfactual CDF training and pure-JS parity.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        pitch_emb_dim: int = 32,
        timing_emb_dim: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pitch_emb_dim = pitch_emb_dim
        self.timing_emb_dim = timing_emb_dim
        self.input_dim = 1 + pitch_emb_dim + timing_emb_dim

        self.prev_pitch_emb = nn.Embedding(PITCH_VOCAB, pitch_emb_dim)
        self.timing_emb = nn.Embedding(TIMING_VOCAB, timing_emb_dim)
        self.lstm1 = nn.LSTM(self.input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, NUM_PITCHES)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        return z.clone(), z.clone(), z.clone(), z.clone()

    def forward_with_states(
        self,
        q_norm: torch.Tensor,      # [B, T] float
        prev_pitch: torch.Tensor,  # [B, T] long
        timing_id: torch.Tensor,   # [B, T] long
        return_pre_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Run full sequence causally using cuDNN nn.LSTM.

        If return_pre_states=True, returns exact per-step pre-keypress (h1, c1, h2, c2)
        at every step t=0..T-1 (used in eval_tier2_interventions).
        """
        B, T = q_norm.shape
        x = torch.cat(
            [
                q_norm.unsqueeze(-1),
                self.prev_pitch_emb(prev_pitch),
                self.timing_emb(timing_id),
            ],
            dim=-1,
        )  # [B, T, 49]

        if not return_pre_states:
            h1_seq, _ = self.lstm1(x)
            h2_seq, _ = self.lstm2(h1_seq)
            logits = self.head(h2_seq)
            return logits, h2_seq, None

        h1_seq, c1_seq = _lstm_scan_with_cells(x, self.lstm1)
        h2_seq, c2_seq = _lstm_scan_with_cells(h1_seq, self.lstm2)
        logits = self.head(h2_seq)

        zero = torch.zeros(B, 1, self.hidden_dim, device=x.device, dtype=h1_seq.dtype)
        h1_prev = torch.cat([zero, h1_seq[:, :-1, :]], dim=1)
        c1_prev = torch.cat([zero, c1_seq[:, :-1, :]], dim=1)
        h2_prev = torch.cat([zero, h2_seq[:, :-1, :]], dim=1)
        c2_prev = torch.cat([zero, c2_seq[:, :-1, :]], dim=1)
        return logits, h2_seq, (h1_prev, c1_prev, h2_prev, c2_prev)

    @torch.no_grad()
    def sample_pre_states_cudnn(
        self,
        q_norm: torch.Tensor,      # [B, T] float
        prev_pitch: torch.Tensor,  # [B, T] long
        timing_id: torch.Tensor,   # [B, T] long
        positions: list[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract exact detached pre-keypress (h1, c1, h2, c2) at sorted `positions`
        using segmented cuDNN nn.LSTM calls (~10x faster than Python-loop scan)."""
        B, T = q_norm.shape
        x = torch.cat(
            [
                q_norm.unsqueeze(-1),
                self.prev_pitch_emb(prev_pitch),
                self.timing_emb(timing_id),
            ],
            dim=-1,
        )
        device, dtype = x.device, x.dtype
        h1 = torch.zeros(1, B, self.hidden_dim, device=device, dtype=dtype)
        c1 = torch.zeros(1, B, self.hidden_dim, device=device, dtype=dtype)
        h2 = torch.zeros(1, B, self.hidden_dim, device=device, dtype=dtype)
        c2 = torch.zeros(1, B, self.hidden_dim, device=device, dtype=dtype)

        h1_out, c1_out, h2_out, c2_out = [], [], [], []
        cur = 0
        for pos in positions:
            if pos > cur:
                h1_seg, (h1, c1) = self.lstm1(x[:, cur:pos, :], (h1, c1))
                _, (h2, c2) = self.lstm2(h1_seg, (h2, c2))
                cur = pos
            h1_out.append(h1.squeeze(0))
            c1_out.append(c1.squeeze(0))
            h2_out.append(h2.squeeze(0))
            c2_out.append(c2.squeeze(0))
        return (
            torch.stack(h1_out, dim=1),  # [B, K, H]
            torch.stack(c1_out, dim=1),
            torch.stack(h2_out, dim=1),
            torch.stack(c2_out, dim=1),
        )

    def step(
        self,
        q_norm: torch.Tensor,      # [N] float
        prev_pitch: torch.Tensor,  # [N] long
        timing_id: torch.Tensor,   # [N] long
        state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Single-step causal decode for batch N (used for inference, eval, and counterfactual CDF)."""
        h1, c1, h2, c2 = state
        x = torch.cat(
            [
                q_norm.unsqueeze(-1),
                self.prev_pitch_emb(prev_pitch),
                self.timing_emb(timing_id),
            ],
            dim=-1,
        )  # [N, 49]
        h1_new, c1_new = _lstm_single_step(x, h1, c1, self.lstm1)
        h2_new, c2_new = _lstm_single_step(h1_new, h2, c2, self.lstm2)
        logits = self.head(h2_new)
        return logits, h2_new, (h1_new, c1_new, h2_new, c2_new)


def _lstm_single_step(
    x: torch.Tensor,
    h: torch.Tensor,
    c: torch.Tensor,
    lstm: nn.LSTM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch nn.LSTM single-step math using lstm's parameter tensors."""
    gates = F.linear(x, lstm.weight_ih_l0, lstm.bias_ih_l0) + F.linear(
        h, lstm.weight_hh_l0, lstm.bias_hh_l0
    )
    i, f, g, o = gates.chunk(4, dim=-1)
    c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    h_new = torch.sigmoid(o) * torch.tanh(c_new)
    return h_new, c_new


def _lstm_scan_with_cells(
    x: torch.Tensor, lstm: nn.LSTM
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact nn.LSTM forward returning both h_seq [B, T, H] and c_seq [B, T, H]."""
    B, T, _ = x.shape
    H = lstm.hidden_size
    # Precompute input projection for all T steps in a single batched GEMM
    x_proj = F.linear(x, lstm.weight_ih_l0, lstm.bias_ih_l0)  # [B, T, 4H]
    w_hh = lstm.weight_hh_l0
    b_hh = lstm.bias_hh_l0

    h = torch.zeros(B, H, device=x.device, dtype=x.dtype)
    c = torch.zeros(B, H, device=x.device, dtype=x.dtype)
    h_list = []
    c_list = []
    for t in range(T):
        gates = x_proj[:, t, :] + F.linear(h, w_hh, b_hh)
        i, f, g, o = gates.chunk(4, dim=-1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        h_list.append(h)
        c_list.append(c)
    return torch.stack(h_list, dim=1), torch.stack(c_list, dim=1)


class VelocityHead(nn.Module):
    """Optional detached velocity predictor: p(vel_bin | h2_t, emitted_pitch_t).

    Trained after selecting the pitch model on detached decoder hidden states
    so it never perturbs pitch behavior.
    """

    def __init__(self, hidden_dim: int = 192, pitch_emb_dim: int = 16, mlp_dim: int = 64) -> None:
        super().__init__()
        self.pitch_emb = nn.Embedding(NUM_PITCHES, pitch_emb_dim)
        self.fc1 = nn.Linear(hidden_dim + pitch_emb_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, NUM_VEL_BINS)

    def forward(self, h2: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h2, self.pitch_emb(pitch)], dim=-1)
        return self.fc2(F.relu(self.fc1(x)))


class PianoGenieAutoencoder(nn.Module):
    """End-to-end discrete-bottleneck autoencoder with counterfactual decoder ordering."""

    def __init__(
        self,
        quantizer_type: str = "iqae",
        enc_hidden: int = 128,
        dec_hidden: int = 192,
        pitch_emb_dim: int = 32,
        timing_emb_dim: int = 16,
    ) -> None:
        super().__init__()
        self.quantizer_type = quantizer_type
        self.encoder = PianoEncoder(
            pitch_emb_dim=pitch_emb_dim,
            timing_emb_dim=timing_emb_dim,
            hidden_dim=enc_hidden,
            num_layers=2,
        )
        if quantizer_type == "iqae":
            self.quantizer: nn.Module = IQAEQuantizer(NUM_BUTTONS)
        elif quantizer_type == "fsq":
            self.quantizer = TanhFSQQuantizer(NUM_BUTTONS)
        else:
            raise ValueError(f"Unknown quantizer_type: {quantizer_type}")

        self.decoder = PianoDecoder(
            hidden_dim=dec_hidden,
            pitch_emb_dim=pitch_emb_dim,
            timing_emb_dim=timing_emb_dim,
        )
        self.register_buffer(
            "button_scalars",
            torch.tensor(BUTTON_SCALARS, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "pitch_values",
            torch.arange(NUM_PITCHES, dtype=torch.float32),
            persistent=False,
        )

    def forward_and_loss(
        self,
        batch: Dict[str, torch.Tensor],
        w_margin: float = 1.0,
        w_contour: float = 1.0,
        w_repeat: float = 0.1,
        contour_margin: float = 0.5,
        w_cdf: float = 0.0,
        w_cdf_sep: float = 0.0,
        cdf_sep_margin: float = 1.0,
        cdf_samples_per_seq: int = 16,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pitch = batch["pitch"]               # [B, T]
        prev_pitch = batch["prev_pitch"]     # [B, T]
        timing_id = batch["timing_id"]       # [B, T]
        dt_prev = batch["dt_prev"]           # [B, T]
        is_chord_cont = batch["is_chord_cont"]  # [B, T] bool

        # 1. Encode -> quantize
        z_raw = self.encoder(pitch, timing_id)
        q_out = self.quantizer(z_raw)
        q_norm_ste = q_out["q_norm_ste"]  # [B, T]
        u_ste = q_out["u_ste"]            # [B, T] in [0..7]

        # 2. Decode causally (ALWAYS fast cuDNN!)
        need_cf = (w_cdf > 0.0) or (w_cdf_sep > 0.0)
        logits, _, _ = self.decoder.forward_with_states(
            q_norm_ste, prev_pitch, timing_id, return_pre_states=False
        )

        # 3. Reconstruction NLL (nats/note)
        nll = F.cross_entropy(logits.reshape(-1, NUM_PITCHES), pitch.reshape(-1))

        # 4. Encoder contour & repeat losses on actual button coordinates u_ste (0..7)
        dp = pitch[:, 1:] - pitch[:, :-1]               # [B, T-1]
        dq = u_ste[:, 1:] - u_ste[:, :-1]               # [B, T-1]
        melodic = (~is_chord_cont[:, 1:]).float()       # exclude within-chord pairs
        # Smooth long-gap downweighting: 1.0 for dt <= 0.5s, linear to 0.0 at dt >= 1.0s
        w_gap = torch.clamp((1.0 - dt_prev[:, 1:]) / 0.5, 0.0, 1.0)
        w_pair = melodic * w_gap

        nonzero_mask = (dp != 0).float() * w_pair
        zero_mask = (dp == 0).float() * w_pair

        sign_dp = torch.sign(dp.float())
        contour_pen = F.relu(contour_margin - sign_dp * dq) ** 2
        contour_loss = (contour_pen * nonzero_mask).sum() / (nonzero_mask.sum() + 1e-8)

        repeat_pen = dq ** 2
        repeat_loss = (repeat_pen * zero_mask).sum() / (zero_mask.sum() + 1e-8)

        margin_loss = q_out["margin_loss"]

        # 5. Counterfactual decoder CDF ordering loss (Astra §3, fast exact cuDNN pre-states)
        cdf_inv_loss = torch.zeros((), device=pitch.device, dtype=logits.dtype)
        cdf_sep_loss = torch.zeros((), device=pitch.device, dtype=logits.dtype)
        if need_cf:
            cdf_inv_loss, cdf_sep_loss = self._counterfactual_cdf_loss(
                q_norm=q_norm_ste.detach(),
                prev_pitch=prev_pitch,
                timing_id=timing_id,
                is_chord_cont=is_chord_cont,
                num_samples_per_seq=cdf_samples_per_seq,
                sep_margin=cdf_sep_margin,
            )

        total_loss = (
            nll
            + w_margin * margin_loss
            + w_contour * contour_loss
            + w_repeat * repeat_loss
            + w_cdf * cdf_inv_loss
            + w_cdf_sep * cdf_sep_loss
        )

        # Hard-code diagnostics (detached)
        with torch.no_grad():
            q_idx = q_out["q_idx"]
            dq_hard = (q_idx[:, 1:] - q_idx[:, :-1]).float()
            nz_bool = (dp != 0) & (~is_chord_cont[:, 1:]) & (dt_prev[:, 1:] <= 0.5)
            if nz_bool.any():
                prod = sign_dp[nz_bool] * dq_hard[nz_bool]
                enc_rev = (prod < 0).float().mean().item()
                enc_tie = (prod == 0).float().mean().item()
            else:
                enc_rev, enc_tie = 0.0, 0.0
            top1 = (logits.argmax(dim=-1) == pitch).float().mean().item()

        metrics = {
            "loss": float(total_loss.detach().item()),
            "nll_nats": float(nll.detach().item()),
            "nll_bits": float(nll.detach().item() / math.log(2.0)),
            "top1": top1,
            "margin": float(margin_loss.detach().item()),
            "contour": float(contour_loss.detach().item()),
            "repeat": float(repeat_loss.detach().item()),
            "cdf_inv": float(cdf_inv_loss.detach().item()),
            "cdf_sep": float(cdf_sep_loss.detach().item()),
            "sat_metric": float(q_out["sat_metric"].detach().item()),
            "enc_rev": enc_rev,
            "enc_tie": enc_tie,
        }
        return total_loss, metrics

    def _counterfactual_cdf_loss(
        self,
        q_norm: torch.Tensor,
        prev_pitch: torch.Tensor,
        timing_id: torch.Tensor,
        is_chord_cont: torch.Tensor,
        num_samples_per_seq: int = 8,
        sep_margin: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract exact detached pre-keypress decoder states at random-phase strided positions
        via cuDNN, filter to eligible melodic steps, evaluate all 8 buttons in parallel, and
        penalize first-order stochastic dominance (CDF) inversions across adjacent buttons (b, b+1)."""
        B, T = prev_pitch.shape
        device = prev_pitch.device

        K = max(1, min(num_samples_per_seq, T - 1))
        stride = max(1, (T - 1) // K)
        offset = int(torch.randint(1, stride + 1, (1,)).item())
        positions = list(range(offset, T, stride))[:K]

        h1_p, c1_p, h2_p, c2_p = self.decoder.sample_pre_states_cudnn(
            q_norm, prev_pitch, timing_id, positions
        )  # each [B, K_pos, H]

        pos_t = torch.tensor(positions, dtype=torch.long, device=device)
        pp_sel = prev_pitch[:, pos_t]            # [B, K_pos]
        tid_sel = timing_id[:, pos_t]            # [B, K_pos]
        elig = ~is_chord_cont[:, pos_t]          # [B, K_pos] melodic steps only

        valid = elig.reshape(-1)
        if not valid.any():
            zero = torch.zeros((), device=device, dtype=h1_p.dtype)
            return zero, zero

        h1_s = h1_p.reshape(-1, self.decoder.hidden_dim)[valid]
        c1_s = c1_p.reshape(-1, self.decoder.hidden_dim)[valid]
        h2_s = h2_p.reshape(-1, self.decoder.hidden_dim)[valid]
        c2_s = c2_p.reshape(-1, self.decoder.hidden_dim)[valid]
        pp_s = pp_sel.reshape(-1)[valid]
        tid_s = tid_sel.reshape(-1)[valid]
        N = pp_s.numel()

        # Expand across all 8 buttons -> [N * 8]
        h1_8 = h1_s.unsqueeze(1).expand(N, NUM_BUTTONS, -1).reshape(N * NUM_BUTTONS, -1)
        c1_8 = c1_s.unsqueeze(1).expand(N, NUM_BUTTONS, -1).reshape(N * NUM_BUTTONS, -1)
        h2_8 = h2_s.unsqueeze(1).expand(N, NUM_BUTTONS, -1).reshape(N * NUM_BUTTONS, -1)
        c2_8 = c2_s.unsqueeze(1).expand(N, NUM_BUTTONS, -1).reshape(N * NUM_BUTTONS, -1)
        pp_8 = pp_s.unsqueeze(1).expand(N, NUM_BUTTONS).reshape(N * NUM_BUTTONS)
        tid_8 = tid_s.unsqueeze(1).expand(N, NUM_BUTTONS).reshape(N * NUM_BUTTONS)
        btn_8 = self.button_scalars.unsqueeze(0).expand(N, NUM_BUTTONS).reshape(N * NUM_BUTTONS)

        logits_8, _, _ = self.decoder.step(btn_8, pp_8, tid_8, (h1_8, c1_8, h2_8, c2_8))
        logits_8 = logits_8.view(N, NUM_BUTTONS, NUM_PITCHES).float()

        probs = F.softmax(logits_8, dim=-1)  # [N, 8, 88]
        # CDF F_b(k) = P(pitch <= k | button b), for k=0..86
        cdf = torch.cumsum(probs, dim=-1)[..., :-1]  # [N, 8, 87]

        # First-order stochastic dominance: higher button (b+1) should have F_{b+1}(k) <= F_b(k)
        # Summing relu(F_{b+1}(k) - F_b(k)) over k gives exact 1-Wasserstein inversion in semitones!
        inv = F.relu(cdf[:, 1:, :] - cdf[:, :-1, :])  # [N, 7, 87]
        cdf_inv_loss = inv.sum(dim=-1).mean()

        # Mild expected-pitch separation floor on mid-register states to avoid identical-dist collapse
        exp_pitch = (probs * self.pitch_values.view(1, 1, NUM_PITCHES)).sum(dim=-1)  # [N, 8]
        adj_gap = exp_pitch[:, 1:] - exp_pitch[:, :-1]  # [N, 7]
        mid_reg = ((pp_s >= 12) & (pp_s <= 75)).float().unsqueeze(1)  # [N, 1]
        sep_pen = F.relu(sep_margin - adj_gap) ** 2
        cdf_sep_loss = (sep_pen * mid_reg).sum() / (mid_reg.sum() * (NUM_BUTTONS - 1) + 1e-8)

        return cdf_inv_loss, cdf_sep_loss


def self_test() -> None:
    """Verify exact 8-button bins, equal-width FSQ boundaries, exact scan==nn.LSTM parity,
    and non-zero encoder gradients from reconstruction loss alone."""
    torch.manual_seed(0)

    # 1. Quantizer bin tests
    iq = IQAEQuantizer(8)
    fsq = TanhFSQQuantizer(8)
    z_grid = torch.linspace(-2.0, 2.0, 401, requires_grad=True)
    for name, q in [("IQAE", iq), ("FSQ", fsq)]:
        out = q(z_grid)
        uniq = sorted(out["q_idx"].unique().tolist())
        assert uniq == list(range(8)), f"{name} missing bins: {uniq}"
        # Verify forward q_norm_ste matches exact BUTTON_SCALARS
        expected = torch.tensor(BUTTON_SCALARS)[out["q_idx"]]
        assert torch.allclose(out["q_norm_ste"], expected, atol=1e-6), f"{name} scalar mismatch"
        # Verify gradient flows back to z_grid through q_norm_ste
        loss = (out["q_norm_ste"] ** 2).sum()
        g = torch.autograd.grad(loss, z_grid, retain_graph=False)[0]
        assert g.abs().max().item() > 0.1, f"{name} zero gradient!"
        assert not torch.isnan(g).any(), f"{name} NaN gradient!"

    # 2. Verify FSQ symmetry at z=0 and equal bin widths in tanh space
    t_vals = torch.linspace(-0.999, 0.999, 8000)
    z_from_t = torch.atanh(t_vals)
    fsq_bins = fsq(z_from_t)["q_idx"]
    counts = [(fsq_bins == b).sum().item() for b in range(8)]
    assert min(counts) > 950 and max(counts) < 1050, f"FSQ unequal bin widths: {counts}"

    # 3. Verify _lstm_scan_with_cells matches nn.LSTM to < 1e-6
    dec = PianoDecoder(hidden_dim=64)
    B, T = 4, 32
    qn = torch.randn(B, T)
    pp = torch.randint(0, PITCH_VOCAB, (B, T))
    tid = torch.randint(0, TIMING_VOCAB, (B, T))
    l_fast, h_fast, _ = dec.forward_with_states(qn, pp, tid, return_pre_states=False)
    l_scan, h_scan, pre = dec.forward_with_states(qn, pp, tid, return_pre_states=True)
    assert (l_fast - l_scan).abs().max().item() < 1e-5, "LSTM scan mismatch!"

    # 3b. Verify segmented cuDNN pre-state extractor matches exact scan to < 1e-5
    pos = [1, 7, 15, 29]
    c_h1, c_c1, c_h2, c_c2 = dec.sample_pre_states_cudnn(qn, pp, tid, pos)
    assert (c_h1 - pre[0][:, pos, :]).abs().max().item() < 1e-5, "cuDNN pre h1 mismatch!"
    assert (c_c1 - pre[1][:, pos, :]).abs().max().item() < 1e-5, "cuDNN pre c1 mismatch!"
    assert (c_h2 - pre[2][:, pos, :]).abs().max().item() < 1e-5, "cuDNN pre h2 mismatch!"
    assert (c_c2 - pre[3][:, pos, :]).abs().max().item() < 1e-5, "cuDNN pre c2 mismatch!"

    # 4. Verify single-step matches full scan to < 1e-5
    st = dec.init_state(B, qn.device)
    step_logits = []
    for t in range(T):
        lt, _, st = dec.step(qn[:, t], pp[:, t], tid[:, t], st)
        step_logits.append(lt)
    l_step = torch.stack(step_logits, dim=1)
    assert (l_fast - l_step).abs().max().item() < 1e-5, "LSTM step mismatch!"

    # 5. Verify encoder receives non-zero gradient from reconstruction NLL ALONE (w_contour=0, w_margin=0)
    for qtype in ("iqae", "fsq"):
        ae = PianoGenieAutoencoder(quantizer_type=qtype, enc_hidden=32, dec_hidden=64)
        batch = {
            "pitch": torch.randint(0, NUM_PITCHES, (B, T)),
            "prev_pitch": pp,
            "timing_id": tid,
            "dt_prev": torch.rand(B, T) * 0.4,
            "is_chord_cont": torch.zeros(B, T, dtype=torch.bool),
        }
        loss, _ = ae.forward_and_loss(
            batch, w_margin=0.0, w_contour=0.0, w_repeat=0.0, w_cdf=0.0, w_cdf_sep=0.0
        )
        loss.backward()
        enc_grad_norm = sum(
            p.grad.norm().item() for p in ae.encoder.parameters() if p.grad is not None
        )
        assert enc_grad_norm > 1e-4, f"{qtype}: encoder got zero reconstruction gradient!"

    print("model.py self_test PASS")


if __name__ == "__main__":
    self_test()
