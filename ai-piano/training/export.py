"""Export winning Piano Genie decoder + optional velocity head to pure-JS binary format,
run sealed test-split evaluation, generate golden parity traces, and export curated examples."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    BOS_PITCH,
    BUTTON_SCALARS,
    MIDI_MIN,
    NUM_BUTTONS,
    NUM_PITCHES,
    NUM_VEL_BINS,
    bin_to_velocity,
    compute_causal_timing,
    export_timing_spec,
)
from data import prepare_maestro_cache
from eval_suite import eval_tier1_encoded, eval_tier2_interventions, eval_tier3_gestures
from model import PianoDecoder, PianoGenieAutoencoder, VelocityHead


def pack_tensors_f32(tensors: Dict[str, np.ndarray], bin_path: Path) -> Dict[str, dict]:
    """Pack float32 tensors contiguously into a single binary file and return manifest metadata."""
    manifest: Dict[str, dict] = {}
    offset = 0
    with open(bin_path, "wb") as f:
        for name, arr in tensors.items():
            a = np.ascontiguousarray(arr, dtype=np.float32)
            raw = a.tobytes()
            f.write(raw)
            manifest[name] = {
                "shape": list(a.shape),
                "offset": offset,
                "length": int(a.size),
                "dtype": "float32",
            }
            offset += len(raw)
    return manifest


def _sample_with_uniform(logits: np.ndarray, temperature: float, u: float) -> int:
    """Exact sampling rule shared between Python reference and JS runtime."""
    if temperature <= 1e-6:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / temperature
    scaled = scaled - np.max(scaled)
    probs = np.exp(scaled)
    probs = probs / np.sum(probs)
    acc = 0.0
    for i in range(len(probs)):
        acc += probs[i]
        if u < acc:
            return i
    return len(probs) - 1


def _lstm_step_np(
    x: np.ndarray,
    h: np.ndarray,
    c: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float32 numpy reference matching the exported fused-bias JS LSTM cell."""
    H = h.shape[0]
    gates = (w_ih @ x) + (w_hh @ h) + b  # float32
    i = 1.0 / (1.0 + np.exp(-gates[0:H]))
    f = 1.0 / (1.0 + np.exp(-gates[H : 2 * H]))
    g = np.tanh(gates[2 * H : 3 * H])
    o = 1.0 / (1.0 + np.exp(-gates[3 * H : 4 * H]))
    c_new = (f * c + i * g).astype(np.float32)
    h_new = (o * np.tanh(c_new)).astype(np.float32)
    return h_new, c_new


def build_golden_traces(
    tensors: Dict[str, np.ndarray],
    has_velocity: bool,
    seed: int = 202605,
) -> dict:
    """Generate golden parity traces directly from the EXPORTED float32 tensors:
    1) Fixed-input per-step logits + both LSTM (h1, c1, h2, c2) states + velocity logits
    2) Long closed-loop traces with shared uniforms covering cold starts, exact ties,
       chord bursts (<20ms), timing-bucket boundaries (0.02s, 0.2s, 2.0s), and long rests (5s).
    """
    H = tensors["head_w"].shape[1]
    rng = np.random.default_rng(seed)

    def run_trace(buttons: List[int], times: List[float], temperature: float, uniforms: List[float]) -> dict:
        _, _, tids = compute_causal_timing(np.array(times, dtype=np.float64))
        h1 = np.zeros(H, dtype=np.float32)
        c1 = np.zeros(H, dtype=np.float32)
        h2 = np.zeros(H, dtype=np.float32)
        c2 = np.zeros(H, dtype=np.float32)
        prev_p = BOS_PITCH

        steps_out = []
        for idx in range(len(buttons)):
            b = int(buttons[idx])
            tid = int(tids[idx])
            q_s = np.float32(BUTTON_SCALARS[b])
            x = np.concatenate(
                [
                    np.array([q_s], dtype=np.float32),
                    tensors["prev_pitch_emb"][prev_p],
                    tensors["timing_emb"][tid],
                ]
            )
            h1, c1 = _lstm_step_np(x, h1, c1, tensors["lstm1_w_ih"], tensors["lstm1_w_hh"], tensors["lstm1_b"])
            h2, c2 = _lstm_step_np(h1, h2, c2, tensors["lstm2_w_ih"], tensors["lstm2_w_hh"], tensors["lstm2_b"])
            logits = (tensors["head_w"] @ h2 + tensors["head_b"]).astype(np.float32)
            emitted = _sample_with_uniform(logits, temperature, uniforms[idx])

            vel_bin = None
            vel_midi = None
            if has_velocity:
                vx = np.concatenate([h2, tensors["vel_pitch_emb"][emitted]])
                vh = np.maximum(0.0, tensors["vel_fc1_w"] @ vx + tensors["vel_fc1_b"])
                vlogits = (tensors["vel_fc2_w"] @ vh + tensors["vel_fc2_b"]).astype(np.float32)
                # Expected velocity from softmax at T=0.5 (smooth, musical dynamics)
                vprobs = np.exp((vlogits - vlogits.max()) / 0.5)
                vprobs /= vprobs.sum()
                vel_bin = int(np.argmax(vlogits))
                vel_midi = float(sum(vprobs[k] * bin_to_velocity(k) for k in range(NUM_VEL_BINS)))

            rec = {
                "button": b,
                "time": float(times[idx]),
                "timing_id": tid,
                "prev_pitch": int(prev_p),
                "emitted_pitch": int(emitted),
                "uniform": float(uniforms[idx]),
            }
            if has_velocity:
                rec["vel_bin"] = vel_bin
                rec["vel_midi"] = vel_midi
            if idx < 12:
                # Full numeric state snapshots for first 12 steps (tightest parity check)
                rec["logits"] = [float(v) for v in logits]
                rec["h1"] = [float(v) for v in h1]
                rec["c1"] = [float(v) for v in c1]
                rec["h2"] = [float(v) for v in h2]
                rec["c2"] = [float(v) for v in c2]
            else:
                # Compact checksum for long steps
                rec["logits_max"] = float(logits.max())
                rec["logits_argmax"] = int(np.argmax(logits))
                rec["h2_norm"] = float(np.linalg.norm(h2))
            steps_out.append(rec)
            prev_p = emitted

        return {
            "temperature": temperature,
            "steps": steps_out,
        }

    # Trace 1: Comprehensive edge cases (cold start, exact tie 0.000, chord burst 8ms+15ms,
    # bucket boundaries 20ms, 20.1ms, 50ms, 200ms, 500ms, 2.0s, 5.0s long rest, sweep, trill, repeat)
    edge_buttons = [
        3, 5, 7,             # 3-note chord burst (0, 0.008, 0.015)
        4, 4,                # exact timestamp tie (0.300, 0.300)
        0, 1, 2, 3, 4, 5, 6, 7,  # ascending sweep across boundaries
        6, 7, 6, 7, 6, 7,    # trill
        2, 2, 2, 2,          # repeated button
        5, 1, 7, 0,          # big jumps + long rests
    ]
    edge_dts = [
        0.0, 0.008, 0.007,
        0.285, 0.000,
        0.020, 0.0201, 0.050, 0.100, 0.200, 0.500, 1.999, 2.001,
        0.080, 0.080, 0.080, 0.080, 0.080, 0.080,
        0.250, 0.250, 0.250, 0.250,
        5.000, 0.150, 0.012, 3.500,
    ]
    edge_times = np.cumsum(edge_dts).tolist()
    edge_uniforms = rng.random(len(edge_buttons)).tolist()

    # Trace 2: Long 128-step closed-loop trace at T=0.25
    long_buttons = rng.integers(0, NUM_BUTTONS, size=128).tolist()
    long_dts = [0.0] + rng.choice([0.005, 0.015, 0.06, 0.15, 0.35, 0.8, 2.5], size=127).tolist()
    long_times = np.cumsum(long_dts).tolist()
    long_uniforms = rng.random(128).tolist()

    return {
        "traces": [
            {"name": "edge_cases_T025", **run_trace(edge_buttons, edge_times, 0.25, edge_uniforms)},
            {"name": "edge_cases_greedy", **run_trace(edge_buttons, edge_times, 0.0, edge_uniforms)},
            {"name": "long_128_T025", **run_trace(long_buttons, long_times, 0.25, long_uniforms)},
        ]
    }


@torch.no_grad()
def build_showcase_examples(
    model: PianoGenieAutoencoder,
    pieces: List[dict],
    device: torch.device,
    num_examples: int = 5,
    excerpt_len: int = 96,
) -> List[dict]:
    """Encode curated held-out validation excerpts to 8 buttons so users can A/B
    Original MAESTRO performance vs live 8-Button Autoencoder Reconstruction in the browser!"""
    model.eval()
    preferred_composers = ["Chopin", "Debussy", "Liszt", "Bach", "Beethoven", "Rachmaninoff", "Mozart", "Schubert"]
    chosen_pieces = []
    used_composers = set()

    for comp in preferred_composers:
        for p in pieces:
            if comp.lower() in p["composer"].lower() and len(p["pitches"]) >= excerpt_len + 200:
                if comp not in used_composers:
                    chosen_pieces.append(p)
                    used_composers.add(comp)
                    break
        if len(chosen_pieces) >= num_examples:
            break

    examples = []
    for piece in chosen_pieces:
        # Pick a lively excerpt ~15% into the piece
        start = min(len(piece["pitches"]) - excerpt_len, max(64, len(piece["pitches"]) // 6))
        end = start + excerpt_len
        times = piece["times"][start:end] - piece["times"][start]
        pitches = piece["pitches"][start:end].astype(np.int64)
        velocities = piece["velocities"][start:end].astype(np.int64)
        _, _, tids = compute_causal_timing(times)

        p_t = torch.from_numpy(pitches).unsqueeze(0).to(device)
        tid_t = torch.from_numpy(tids).unsqueeze(0).to(device)
        q_idx = model.quantizer(model.encoder(p_t, tid_t))["q_idx"].squeeze(0).cpu().numpy()

        # Also measure teacher-forced top-1 accuracy on this excerpt
        prev_p = np.empty(excerpt_len, dtype=np.int64)
        prev_p[0] = BOS_PITCH
        prev_p[1:] = pitches[:-1]
        q_norm = torch.tensor(BUTTON_SCALARS[q_idx], dtype=torch.float32, device=device).unsqueeze(0)
        logits, _, _ = model.decoder.forward_with_states(
            q_norm,
            torch.from_numpy(prev_p).unsqueeze(0).to(device),
            tid_t,
            return_pre_states=False,
        )
        acc = float((logits.squeeze(0).argmax(dim=-1).cpu().numpy() == pitches).mean())

        examples.append(
            {
                "composer": piece["composer"],
                "title": piece["title"],
                "times": [round(float(t), 4) for t in times],
                "original_midi": [int(p + MIDI_MIN) for p in pitches],
                "original_vel": [int(v) for v in velocities],
                "buttons": [int(b) for b in q_idx],
                "teacher_forced_top1": round(acc, 3),
            }
        )
    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--vel-ckpt", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, default="/content/ai_piano/data")
    ap.add_argument("--cache-dir", type=str, default="/content/ai_piano/cache")
    ap.add_argument("--run-sealed-test", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cargs = ckpt["args"]
    model = PianoGenieAutoencoder(
        quantizer_type=cargs["quantizer"],
        enc_hidden=cargs["enc_hidden"],
        dec_hidden=cargs["dec_hidden"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dec = model.decoder
    tensors: Dict[str, np.ndarray] = {
        "prev_pitch_emb": dec.prev_pitch_emb.weight.detach().cpu().numpy(),
        "timing_emb": dec.timing_emb.weight.detach().cpu().numpy(),
        "lstm1_w_ih": dec.lstm1.weight_ih_l0.detach().cpu().numpy(),
        "lstm1_w_hh": dec.lstm1.weight_hh_l0.detach().cpu().numpy(),
        "lstm1_b": (dec.lstm1.bias_ih_l0 + dec.lstm1.bias_hh_l0).detach().cpu().numpy(),
        "lstm2_w_ih": dec.lstm2.weight_ih_l0.detach().cpu().numpy(),
        "lstm2_w_hh": dec.lstm2.weight_hh_l0.detach().cpu().numpy(),
        "lstm2_b": (dec.lstm2.bias_ih_l0 + dec.lstm2.bias_hh_l0).detach().cpu().numpy(),
        "head_w": dec.head.weight.detach().cpu().numpy(),
        "head_b": dec.head.bias.detach().cpu().numpy(),
    }

    has_velocity = False
    vel_metrics = None
    if args.vel_ckpt and Path(args.vel_ckpt).exists():
        vckpt = torch.load(args.vel_ckpt, map_location=device, weights_only=False)
        vhead = VelocityHead(hidden_dim=cargs["dec_hidden"]).to(device)
        vhead.load_state_dict(vckpt["vel_head_state"])
        vhead.eval()
        tensors["vel_pitch_emb"] = vhead.pitch_emb.weight.detach().cpu().numpy()
        tensors["vel_fc1_w"] = vhead.fc1.weight.detach().cpu().numpy()
        tensors["vel_fc1_b"] = vhead.fc1.bias.detach().cpu().numpy()
        tensors["vel_fc2_w"] = vhead.fc2.weight.detach().cpu().numpy()
        tensors["vel_fc2_b"] = vhead.fc2.bias.detach().cpu().numpy()
        has_velocity = True
        vel_metrics = {"val_nll": vckpt["val_nll"], "val_mae": vckpt["val_mae"]}

    bin_path = out_dir / "decoder.bin"
    manifest = pack_tensors_f32(tensors, bin_path)
    meta = {
        "format": "piano-genie-lstm-f32-v1",
        "run_name": cargs.get("run_name", "unknown"),
        "quantizer": cargs["quantizer"],
        "hidden_dim": cargs["dec_hidden"],
        "pitch_emb_dim": dec.pitch_emb_dim,
        "timing_emb_dim": dec.timing_emb_dim,
        "input_dim": dec.input_dim,
        "has_velocity_head": has_velocity,
        "vel_metrics": vel_metrics,
        "timing": export_timing_spec(),
        "tensors": manifest,
        "bin_bytes": bin_path.stat().st_size,
    }
    with open(out_dir / "decoder.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Exported {bin_path} ({bin_path.stat().st_size / 1e6:.2f} MB) + decoder.json")

    golden = build_golden_traces(tensors, has_velocity=has_velocity)
    with open(out_dir / "golden_traces.json", "w", encoding="utf-8") as f:
        json.dump(golden, f)
    print(f"Exported golden_traces.json ({len(golden['traces'])} traces)")

    cache_paths = prepare_maestro_cache(args.data_dir, args.cache_dir)
    val_pieces = torch.load(cache_paths["validation"], weights_only=False)
    examples = build_showcase_examples(model, val_pieces, device, num_examples=6, excerpt_len=96)
    with open(out_dir / "examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)
    print(f"Exported examples.json ({len(examples)} curated MAESTRO validation excerpts)")

    if args.run_sealed_test:
        print("\n=== Running SEALED MAESTRO v3.0.0 TEST SPLIT Evaluation ===", flush=True)
        test_pieces = torch.load(cache_paths["test"], weights_only=False)
        t1 = eval_tier1_encoded(model, test_pieces, device)
        t2 = eval_tier2_interventions(model, test_pieces, device, num_states=10000, temperatures=(1.0, 0.5, 0.25, 0.0))
        t3 = {
            f"{temp:.2f}": eval_tier3_gestures(model, test_pieces, device, temperature=temp, num_prefixes=100)
            for temp in (0.0, 0.25, 0.5)
        }
        test_report = {"split": "test", "tier1": t1, "tier2": t2, "tier3": t3}
        with open(out_dir / "sealed_test_eval.json", "w", encoding="utf-8") as f:
            json.dump(test_report, f, indent=2)
        print(f"SEALED TEST Tier 1: NLL={t1['nll_bits_all']:.3f}b (ppl={t1['perplexity_all']:.2f}) top1={t1['top1_all']:.3f} enc_rev={t1['enc_rev_rate']:.4f} H={t1['btn_entropy_bits']:.3f}b")
        print(f"SEALED TEST Tier 2 @0.25: adj_inv={t2['by_temp']['0.25']['adj_median_inv_rate']:.4f} 1W_inv={t2['by_temp']['0.25']['cdf_1w_inversion_semitones']:.3f} span07={t2['by_temp']['0.25']['span_0_to_7_median']:.1f}")
        print(f"SEALED TEST Tier 3 @0.25: mid_wrong={t3['0.25']['sweeps_mid']['wrong_dir']:.4f} mid_strict={t3['0.25']['sweeps_mid']['strict_correct']:.3f} trill_alt={t3['0.25']['trills_adjacent']['alternation_rate']:.3f} chord_dup={t3['0.25']['chords_3btn_all_6_orders']['dup_rate_le_20ms']:.4f}")


if __name__ == "__main__":
    main()
