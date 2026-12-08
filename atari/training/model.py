"""Impala-CNN + Dueling Distributional C51 network with exact TF.js (atari/policy.js) parity.

Matches atari/policy.js layer-by-layer:
  - Input: uint8 [N, 4, 84, 84] (NCHW) -> float32 / 255
  - 3 Impala residual stages (conv0 -> MaxPool(3, 2, 'SAME') -> 2 residual blocks)
  - ReLU -> permute NCHW->NHWC -> flatten -> per-sample min-max renormalize [0, 1]
  - Dense(hidden_dim) -> ReLU
  - Dueling distributional head: value [N, 1, A_atoms] + advantage [N, num_actions, A_atoms]
  - Expected Q = sum_k softmax(logits)_k * support_values[k]

Spectral normalization can be applied to conv layers during training and is automatically
folded into the exported conv kernels when model.eval() is called.
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


def value_transform(x: torch.Tensor, eps: float = 0.001) -> torch.Tensor:
    """R2D2/Pohlen monotonic value transform h(x) = sign(x)*(sqrt(|x|+1)-1) + eps*x."""
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1.0) - 1.0) + eps * x


def inv_value_transform(z: torch.Tensor, eps: float = 0.001) -> torch.Tensor:
    """Exact inverse h^{-1}(z)."""
    az = torch.abs(z)
    inner = (torch.sqrt(1.0 + 4.0 * eps * (az + 1.0 + eps)) - 1.0) / (2.0 * eps)
    return torch.sign(z) * (inner * inner - 1.0)


def make_support_values(num_atoms: int = 51, z_min: float = 0.0, z_max: float = 260.0,
                        eps: float = 0.001) -> np.ndarray:
    """Create nonuniform raw-return support grid v_k = h^{-1}(z_k) in float32."""
    z = torch.linspace(z_min, z_max, num_atoms, dtype=torch.float64)
    v = inv_value_transform(z, eps=eps).to(torch.float32)
    return v.numpy()


def tf_same_maxpool3x3_s2(x: torch.Tensor) -> torch.Tensor:
    """Exact TensorFlow/JAX tf.maxPool(x, 3, 2, 'same') asymmetric padding."""
    h, w = x.shape[-2], x.shape[-1]
    pad_h = max(( (h + 1) // 2 - 1 ) * 2 + 3 - h, 0)
    pad_w = max(( (w + 1) // 2 - 1 ) * 2 + 3 - w, 0)
    pt, pb = pad_h // 2, pad_h - pad_h // 2
    pl, pr = pad_w // 2, pad_w - pad_w // 2
    if pad_h or pad_w:
        x = F.pad(x, (pl, pr, pt, pb), value=float("-inf"))
    return F.max_pool2d(x, kernel_size=3, stride=2, padding=0)


class ResidualStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_spectral_norm: bool = False):
        super().__init__()
        def mk(ic, oc):
            c = nn.Conv2d(ic, oc, kernel_size=3, stride=1, padding=1)
            return spectral_norm(c) if use_spectral_norm else c

        self.conv0 = mk(in_ch, out_ch)
        self.conv1 = mk(out_ch, out_ch)
        self.conv2 = mk(out_ch, out_ch)
        self.conv3 = mk(out_ch, out_ch)
        self.conv4 = mk(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = tf_same_maxpool3x3_s2(self.conv0(x))
        y = self.conv2(F.relu(self.conv1(F.relu(x))))
        x = x + y
        y = self.conv4(F.relu(self.conv3(F.relu(x))))
        return x + y


class ImpalaC51Net(nn.Module):
    def __init__(
        self,
        num_actions: int,
        support_values: np.ndarray,
        width_scale: int = 2,
        hidden_dim: int = 512,
        use_spectral_norm: bool = True,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.num_atoms = len(support_values)
        self.width_scale = width_scale
        self.hidden_dim = hidden_dim

        channels = [16 * width_scale, 32 * width_scale, 32 * width_scale]
        # BTR applies spectral norm on later conv stages (stages 1 & 2) for stability
        # without constraining early edge detectors.
        self.stage0 = ResidualStage(4, channels[0], use_spectral_norm=False)
        self.stage1 = ResidualStage(channels[0], channels[1], use_spectral_norm=use_spectral_norm)
        self.stage2 = ResidualStage(channels[1], channels[2], use_spectral_norm=use_spectral_norm)

        flat_dim = 11 * 11 * channels[2]  # 84 -> 42 -> 21 -> 11
        self.projection = nn.Linear(flat_dim, hidden_dim)
        self.advantage = nn.Linear(hidden_dim, num_actions * self.num_atoms)
        self.value = nn.Linear(hidden_dim, self.num_atoms)

        self.register_buffer("support", torch.tensor(support_values, dtype=torch.float32))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Zero-init head weights and peak initial value distribution near atom 0 so
        # initial E[v] starts near ~0 rather than the high uniform mean of a wide support.
        nn.init.zeros_(self.advantage.weight)
        nn.init.zeros_(self.advantage.bias)
        nn.init.zeros_(self.value.weight)
        with torch.no_grad():
            self.value.bias.copy_(torch.linspace(0.0, -30.0, self.num_atoms))

    def forward_logits(self, x_uint8_or_float: torch.Tensor) -> torch.Tensor:
        """Returns distributional logits [N, num_actions, num_atoms] in float32."""
        x = x_uint8_or_float.float().mul_(1.0 / 255.0) if x_uint8_or_float.dtype == torch.uint8 else x_uint8_or_float
        x = self.stage0(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = F.relu(x)
        # Permute NCHW -> NHWC before flattening so flattened order matches TF.js directly!
        x = x.permute(0, 2, 3, 1).contiguous().view(x.shape[0], -1)
        # Per-sample min-max renormalization to [0, 1] (matches atari/policy.js)
        lo = x.amin(dim=1, keepdim=True)
        hi = x.amax(dim=1, keepdim=True)
        x = (x - lo) / (hi - lo + 1e-5)
        x = F.relu(self.projection(x))
        adv = self.advantage(x).view(-1, self.num_actions, self.num_atoms)
        val = self.value(x).view(-1, 1, self.num_atoms)
        logits = val + (adv - adv.mean(dim=1, keepdim=True))
        return logits.float()

    def q_values(self, x_uint8_or_float: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(x_uint8_or_float)
        probs = F.softmax(logits, dim=-1)
        return (probs * self.support).sum(dim=-1)


@torch.no_grad()
def project_raw_c51(
    target_probs: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma_n: float,
    support: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact raw-return projection onto arbitrary strictly increasing support grid v_k.

    Preserves E[Y] = sum_k m_k v_k EXACTLY for every in-range target y = R + gamma^n (1-d) v_j.
    All inputs and computation are in FP32.
    Returns:
      proj: [B, K] projected target distribution
      overflow_mass: scalar fraction of target probability mass above support[-1] before clipping
    """
    # target_probs: [B, K], rewards: [B], dones: [B], support: [K]
    B, K = target_probs.shape
    v_min = support[0]
    v_max = support[-1]

    # Tz: [B, K]
    tz = rewards.unsqueeze(1) + gamma_n * (1.0 - dones.unsqueeze(1)) * support.unsqueeze(0)
    overflow_mass = (target_probs * (tz > v_max).float()).sum(dim=1).mean()
    tz = tz.clamp(min=v_min, max=v_max)

    # Find upper bracket index u in [1, K-1] such that support[u-1] <= tz <= support[u]
    # searchsorted(..., right=True) gives first index where support[idx] > tz.
    u = torch.searchsorted(support, tz, right=True).clamp(1, K - 1)
    l = u - 1

    v_l = support[l]
    v_u = support[u]
    denom = (v_u - v_l).clamp_min(1e-12)
    w_u = ((tz - v_l) / denom).clamp(0.0, 1.0)
    w_l = 1.0 - w_u

    proj = torch.zeros_like(target_probs)
    proj.scatter_add_(1, l, target_probs * w_l)
    proj.scatter_add_(1, u, target_probs * w_u)
    return proj, overflow_mass


@torch.no_grad()
def export_tfjs(
    model: ImpalaC51Net,
    out_dir: str,
    training_steps: int,
    test_states_nhwc: np.ndarray | None = None,
    dense_dtype: str = "f16",
) -> dict:
    """Export ImpalaC51Net to policy.json + policy.bin + test.json for atari/policy.js.

    Conv kernels: float16, layout [H, W, C_in, C_out] (TF.js conv2d).
    Dense kernels: float16 (default, ~4.5 MB, zero quantization loss) or int8 per-column,
    layout [In, Out] (TF.js matMul). Biases: float32.
    Because ImpalaC51Net already flattens in NHWC order, projection.weight.T directly matches TF.js!
    """
    model_eval = model.eval()
    device = next(model_eval.parameters()).device
    support_np = model_eval.support.detach().cpu().numpy().astype(np.float32)

    order = []
    for s in range(3):
        stage = getattr(model_eval, f"stage{s}")
        for c in range(5):
            conv = getattr(stage, f"conv{c}")
            # Calling conv.weight in eval() mode returns the spectral-norm folded weight [O, I, kH, kW]
            w = conv.weight.detach().cpu().numpy().astype(np.float32)
            # PyTorch [O, I, kH, kW] -> TF.js [kH, kW, I, O]
            w_tf = np.transpose(w, (2, 3, 1, 0)).copy()
            b = conv.bias.detach().cpu().numpy().astype(np.float32)
            order.append((f"stage{s}/conv{c}/kernel", w_tf, "f16", conv))
            order.append((f"stage{s}/conv{c}/bias", b, "f32", conv))

    for name in ("projection", "advantage", "value"):
        layer = getattr(model_eval, name)
        w = layer.weight.detach().cpu().numpy().astype(np.float32)
        # PyTorch Linear [Out, In] -> TF.js matMul [In, Out]
        w_tf = w.T.copy()
        b = layer.bias.detach().cpu().numpy().astype(np.float32)
        order.append((f"{name}/kernel", w_tf, dense_dtype, layer))
        order.append((f"{name}/bias", b, "f32", layer))

    os.makedirs(out_dir, exist_ok=True)
    blob = bytearray()
    tensors = []
    dequant_weights = {}

    for name, a, kind, _ in order:
        entry = {"name": name, "shape": list(a.shape), "dtype": kind, "offset": len(blob)}
        if kind == "f16":
            data = a.astype(np.float16)
            back = data.astype(np.float32)
        elif kind == "f32":
            data = a.astype(np.float32)
            back = data
        else:
            scale = np.maximum(np.abs(a).max(axis=0), 1e-12) / 127.0
            data = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
            back = data.astype(np.float32) * scale
            while len(blob) % 4:
                blob.append(0)
            entry["scaleOffset"] = len(blob)
            blob += scale.astype(np.float32).tobytes()
            entry["offset"] = len(blob)
        blob += data.tobytes()
        while len(blob) % 4:
            blob.append(0)
        dequant_weights[name] = back
        tensors.append(entry)

    with open(os.path.join(out_dir, "policy.bin"), "wb") as f:
        f.write(blob)

    meta = {
        "numActions": int(model_eval.num_actions),
        "numAtoms": int(model_eval.num_atoms),
        "vmax": float(support_np[-1]),
        "supportValues": support_np.tolist(),
        "trainingSteps": int(training_steps),
        "tensors": tensors,
    }
    with open(os.path.join(out_dir, "policy.json"), "w") as f:
        json.dump(meta, f)

    # Build a clean un-parametrized copy with exact dequantized weights for reference Q values
    if test_states_nhwc is None:
        test_states_nhwc = np.random.default_rng(0).integers(0, 256, (16, 84, 84, 4), dtype=np.uint8)
    states_nchw = torch.from_numpy(np.transpose(test_states_nhwc, (0, 3, 1, 2)).copy()).to(device)
    q32 = model_eval.q_values(states_nchw).cpu().numpy()

    qmodel = ImpalaC51Net(
        num_actions=model_eval.num_actions,
        support_values=support_np,
        width_scale=model_eval.width_scale,
        hidden_dim=model_eval.hidden_dim,
        use_spectral_norm=False,
    ).to(device).eval()
    for s in range(3):
        stage = getattr(qmodel, f"stage{s}")
        for c in range(5):
            conv = getattr(stage, f"conv{c}")
            w_pt = np.transpose(dequant_weights[f"stage{s}/conv{c}/kernel"], (3, 2, 0, 1)).copy()
            conv.weight.copy_(torch.from_numpy(w_pt).to(device))
            conv.bias.copy_(torch.from_numpy(dequant_weights[f"stage{s}/conv{c}/bias"]).to(device))
    for name in ("projection", "advantage", "value"):
        layer = getattr(qmodel, name)
        layer.weight.copy_(torch.from_numpy(dequant_weights[f"{name}/kernel"].T.copy()).to(device))
        layer.bias.copy_(torch.from_numpy(dequant_weights[f"{name}/bias"]).to(device))

    qx = qmodel.q_values(states_nchw).cpu().numpy()
    with open(os.path.join(out_dir, "test.json"), "w") as f:
        json.dump({
            "states": [s.reshape(-1).tolist() for s in test_states_nhwc],
            "q": qx.tolist(),
            "qFloat32": q32.tolist(),
        }, f)

    stats = {
        "mb": len(blob) / 1e6,
        "max_abs_diff": float(np.abs(qx - q32).max()),
        "argmax_agree": float(np.mean(qx.argmax(1) == q32.argmax(1))),
    }
    return stats
