"""Training script for Piano Genie autoencoder ablations and detached velocity head."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import NUM_VEL_BINS, bin_to_velocity, self_test as common_self_test
from data import MaestroCropDataset, prepare_maestro_cache
from eval_suite import eval_tier1_encoded, eval_tier2_interventions, eval_tier3_gestures
from model import PianoGenieAutoencoder, VelocityHead, self_test as model_self_test


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def train_autoencoder(args: argparse.Namespace) -> None:
    common_self_test()
    model_self_test()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Run: {args.run_name} | device={device} | quantizer={args.quantizer} "
          f"| dec_hidden={args.dec_hidden} | w_cdf={args.w_cdf} w_cdf_sep={args.w_cdf_sep} ===")

    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_paths = prepare_maestro_cache(args.data_dir, args.cache_dir)
    train_pieces = torch.load(cache_paths["train"], weights_only=False)
    val_pieces = torch.load(cache_paths["validation"], weights_only=False)

    train_ds = MaestroCropDataset(
        train_pieces,
        seq_len=args.seq_len,
        augment=True,
        samples_per_epoch=args.steps * args.batch_size,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,  # dataset already draws i.i.d. weighted random crops
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = PianoGenieAutoencoder(
        quantizer_type=args.quantizer,
        enc_hidden=args.enc_hidden,
        dec_hidden=args.dec_hidden,
    ).to(device)

    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    print(f"Params: encoder={n_enc:,}, decoder={n_dec:,} ({n_dec * 4 / 1e6:.2f} MB fp32)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98)
    )
    use_amp = (device.type == "cuda") and args.amp
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    history = []
    best_val_score = float("inf")
    best_ckpt_path = out_dir / "best.pt"
    t0 = time.time()
    running: Dict[str, float] = {}
    running_n = 0

    model.train()
    for step, batch in enumerate(train_loader):
        if step >= args.steps:
            break

        lr = get_lr(step, args.steps, args.warmup_steps, args.lr, args.lr * 0.05)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        # Linearly ramp counterfactual CDF loss over first cdf_warmup_steps
        cf_scale = 1.0
        if args.cdf_warmup_steps > 0 and step < args.cdf_warmup_steps:
            cf_scale = step / float(args.cdf_warmup_steps)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            loss, metrics = model.forward_and_loss(
                batch,
                w_margin=args.w_margin,
                w_contour=args.w_contour,
                w_repeat=args.w_repeat,
                contour_margin=args.contour_margin,
                w_cdf=args.w_cdf * cf_scale,
                w_cdf_sep=args.w_cdf_sep * cf_scale,
                cdf_sep_margin=args.cdf_sep_margin,
                cdf_samples_per_seq=args.cdf_samples_per_seq,
            )

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        for k, v in metrics.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if (step + 1) % args.log_every == 0:
            avg = {k: v / running_n for k, v in running.items()}
            elapsed = time.time() - t0
            notes_per_sec = (step + 1) * args.batch_size * args.seq_len / max(1e-3, elapsed)
            print(
                f"step {step+1:5d}/{args.steps} | lr={lr:.2e} | "
                f"nll={avg['nll_bits']:.3f}b top1={avg['top1']:.3f} | "
                f"cnt={avg['contour']:.3f} rev={avg['enc_rev']:.3f} tie={avg['enc_tie']:.3f} | "
                f"cdf={avg['cdf_inv']:.3f} sep={avg['cdf_sep']:.3f} sat={avg['sat_metric']:.3f} | "
                f"{notes_per_sec/1e3:.1f}k notes/s ({elapsed:.0f}s)",
                flush=True,
            )
            running.clear()
            running_n = 0

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            t1 = eval_tier1_encoded(model, val_pieces, device, max_pieces=40)
            t2 = eval_tier2_interventions(
                model, val_pieces[:40], device, num_states=2000, temperatures=(1.0, 0.25)
            )
            t2_25 = t2["by_temp"]["0.25"]
            print(
                f"  [VAL step {step+1}] bits={t1['nll_bits_all']:.3f} (mel={t1['nll_bits_melodic']:.3f} "
                f"chd={t1['nll_bits_chord']:.3f}) top1={t1['top1_all']:.3f} "
                f"enc_rev={t1['enc_rev_rate']:.4f} H_btn={t1['btn_entropy_bits']:.2f}b "
                f"end_occ={t1['endpoint_occ']:.3f} | "
                f"T2@0.25: inv={t2_25['adj_median_inv_rate']:.4f} tie={t2_25['adj_median_tie_rate']:.3f} "
                f"1W_inv={t2_25['cdf_1w_inversion_semitones']:.3f} span07={t2_25['span_0_to_7_median']:.1f}",
                flush=True,
            )
            rec = {"step": step + 1, "tier1_fast": t1, "tier2_fast": t2}
            history.append(rec)

            # Save checkpoint if val NLL improves (or at final step)
            # We always save latest AND best-NLL; final selection uses full 3-tier eval!
            if t1["nll_bits_all"] < best_val_score:
                best_val_score = t1["nll_bits_all"]
                torch.save(
                    {
                        "args": vars(args),
                        "step": step + 1,
                        "model_state": model.state_dict(),
                        "val_tier1_fast": t1,
                    },
                    best_ckpt_path,
                )
            model.train()

    # Save final checkpoint
    final_ckpt_path = out_dir / "final.pt"
    torch.save(
        {
            "args": vars(args),
            "step": args.steps,
            "model_state": model.state_dict(),
        },
        final_ckpt_path,
    )

    # Full 3-tier evaluation on FULL official validation split!
    print(f"\n=== Running FULL 3-tier validation suite for {args.run_name} ===", flush=True)
    tier1_full = eval_tier1_encoded(model, val_pieces, device)
    tier2_full = eval_tier2_interventions(
        model, val_pieces, device, num_states=10000, temperatures=(1.0, 0.5, 0.25, 0.0)
    )
    tier3_by_temp = {}
    for temp in (0.0, 0.25, 0.5, 0.8):
        tier3_by_temp[f"{temp:.2f}"] = eval_tier3_gestures(
            model, val_pieces, device, temperature=temp, num_prefixes=100
        )

    full_report = {
        "run_name": args.run_name,
        "args": vars(args),
        "n_enc_params": n_enc,
        "n_dec_params": n_dec,
        "train_seconds": time.time() - t0,
        "tier1_val": tier1_full,
        "tier2_val": tier2_full,
        "tier3_val": tier3_by_temp,
        "history": history,
    }
    report_path = out_dir / "eval_val.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # Print crisp summary table
    t3_25 = tier3_by_temp["0.25"]
    t2_25 = tier2_full["by_temp"]["0.25"]
    print(f"\n--- SUMMARY: {args.run_name} ---")
    print(
        f"Tier 1 (Val {tier1_full['n_pieces']} pieces): "
        f"NLL={tier1_full['nll_bits_all']:.3f} bits (ppl={tier1_full['perplexity_all']:.2f}, "
        f"mel={tier1_full['nll_bits_melodic']:.3f}, chd={tier1_full['nll_bits_chord']:.3f}) | "
        f"top1={tier1_full['top1_all']:.3f} top5={tier1_full['top5_all']:.3f} | "
        f"enc_rev={tier1_full['enc_rev_rate']:.4f} enc_tie={tier1_full['enc_tie_rate']:.4f} "
        f"rep_agree={tier1_full['enc_repeat_agree']:.3f}"
    )
    print(
        f"  Buttons: H={tier1_full['btn_entropy_bits']:.3f}/3.0 bits | "
        f"freqs={[round(x, 3) for x in tier1_full['btn_freqs']]} | "
        f"mean_p={[round(x, 1) for x in tier1_full['btn_mean_pitch']]}"
    )
    print(
        f"Tier 2 (10k interventions @ T=0.25): "
        f"adj_inv={t2_25['adj_median_inv_rate']:.4f} adj_tie={t2_25['adj_median_tie_rate']:.3f} "
        f"1W_inv={t2_25['cdf_1w_inversion_semitones']:.3f}st span07={t2_25['span_0_to_7_median']:.1f}st | "
        f"adj_med_diffs={[round(x, 1) for x in t2_25['adj_median_diffs']]}"
    )
    print(
        f"Tier 3 (Closed-loop gestures @ T=0.25): "
        f"mid_sweep wrong={t3_25['sweeps_mid']['wrong_dir']:.4f} strict={t3_25['sweeps_mid']['strict_correct']:.3f} "
        f"tie={t3_25['sweeps_mid']['tie']:.3f} | "
        f"adj_trill alt={t3_25['trills_adjacent']['alternation_rate']:.3f} | "
        f"rep32 same={t3_25['repeated_taps_32']['mean_same_pitch_rate']:.3f} | "
        f"motif_edit={t3_25['motif_8x4']['mean_interval_edit_dist']:.2f} | "
        f"chord3_dup<=20ms={t3_25['chords_3btn_all_6_orders']['dup_rate_le_20ms']:.4f}"
    )
    print(f"Saved report -> {report_path}\n", flush=True)


def train_velocity_head(args: argparse.Namespace) -> None:
    """Train detached p(velocity_bin | h2_t, emitted_pitch_t) on top of a frozen pitch model."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.train_velocity_from, map_location=device, weights_only=False)
    ckpt_args = ckpt["args"]

    model = PianoGenieAutoencoder(
        quantizer_type=ckpt_args["quantizer"],
        enc_hidden=ckpt_args["enc_hidden"],
        dec_hidden=ckpt_args["dec_hidden"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    vel_head = VelocityHead(hidden_dim=ckpt_args["dec_hidden"]).to(device)
    cache_paths = prepare_maestro_cache(args.data_dir, args.cache_dir)
    train_pieces = torch.load(cache_paths["train"], weights_only=False)
    val_pieces = torch.load(cache_paths["validation"], weights_only=False)

    train_ds = MaestroCropDataset(
        train_pieces, seq_len=128, augment=True, samples_per_epoch=args.vel_steps * args.batch_size
    )
    val_ds = MaestroCropDataset(val_pieces, seq_len=128, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers)

    opt = torch.optim.AdamW(vel_head.parameters(), lr=2e-3, weight_decay=1e-4)
    print(f"Training detached VelocityHead ({sum(p.numel() for p in vel_head.parameters()):,} params) ...")

    for step, batch in enumerate(train_loader):
        if step >= args.vel_steps:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            q_out = model.quantizer(model.encoder(batch["pitch"], batch["timing_id"]))
            _, h2_seq, _ = model.decoder.forward_with_states(
                q_out["q_norm_ste"], batch["prev_pitch"], batch["timing_id"], return_pre_states=False
            )
        logits_v = vel_head(h2_seq.detach(), batch["pitch"])
        loss = F.cross_entropy(logits_v.reshape(-1, NUM_VEL_BINS), batch["vel_bin"].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 250 == 0:
            print(f"  vel step {step+1}/{args.vel_steps} | nll={loss.item():.3f}", flush=True)

    # Evaluate on val split
    vel_head.eval()
    total_nll, total_mae, total_n = 0.0, 0.0, 0
    bin_centers = torch.tensor(
        [bin_to_velocity(b) for b in range(NUM_VEL_BINS)], dtype=torch.float32, device=device
    )
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            q_out = model.quantizer(model.encoder(batch["pitch"], batch["timing_id"]))
            _, h2_seq, _ = model.decoder.forward_with_states(
                q_out["q_norm_ste"], batch["prev_pitch"], batch["timing_id"], return_pre_states=False
            )
            logits_v = vel_head(h2_seq, batch["pitch"])
            nll = F.cross_entropy(logits_v.reshape(-1, NUM_VEL_BINS), batch["vel_bin"].reshape(-1), reduction="sum")
            probs = F.softmax(logits_v, dim=-1)
            pred_vel = (probs * bin_centers.view(1, 1, -1)).sum(dim=-1)
            true_vel = bin_centers[batch["vel_bin"]]
            total_nll += nll.item()
            total_mae += (pred_vel - true_vel).abs().sum().item()
            total_n += batch["vel_bin"].numel()

    val_nll = total_nll / total_n
    val_mae = total_mae / total_n
    print(f"VelocityHead VAL: nll={val_nll:.3f} nats ({val_nll/math.log(2):.3f} bits), MAE={val_mae:.2f} MIDI units")

    out_path = Path(args.train_velocity_from).parent / "velocity_head.pt"
    torch.save(
        {"vel_head_state": vel_head.state_dict(), "val_nll": val_nll, "val_mae": val_mae},
        out_path,
    )
    print(f"Saved VelocityHead -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, default="A_iqae_base")
    p.add_argument("--data-dir", type=str, default="/content/ai_piano/data")
    p.add_argument("--cache-dir", type=str, default="/content/ai_piano/cache")
    p.add_argument("--out-dir", type=str, default="/content/ai_piano/runs")
    p.add_argument("--quantizer", type=str, choices=["iqae", "fsq"], default="iqae")
    p.add_argument("--enc-hidden", type=int, default=128)
    p.add_argument("--dec-hidden", type=int, default=192)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-margin", type=float, default=1.0)
    p.add_argument("--w-contour", type=float, default=1.0)
    p.add_argument("--w-repeat", type=float, default=0.1)
    p.add_argument("--contour-margin", type=float, default=0.5)
    p.add_argument("--w-cdf", type=float, default=0.0)
    p.add_argument("--w-cdf-sep", type=float, default=0.0)
    p.add_argument("--cdf-sep-margin", type=float, default=1.0)
    p.add_argument("--cdf-samples-per-seq", type=int, default=16)
    p.add_argument("--cdf-warmup-steps", type=int, default=500)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)
    p.add_argument("--train-velocity-from", type=str, default="")
    p.add_argument("--vel-steps", type=int, default=1500)
    args = p.parse_args()

    if args.train_velocity_from:
        train_velocity_head(args)
    else:
        train_autoencoder(args)


if __name__ == "__main__":
    main()
