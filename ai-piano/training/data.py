"""MAESTRO v3.0.0 download, MIDI parsing, caching, and causal PyTorch datasets."""

from __future__ import annotations

import csv
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from common import (
    BOS_PITCH,
    CHORD_WINDOW_SEC,
    MIDI_MAX,
    MIDI_MIN,
    NUM_PITCHES,
    compute_causal_timing,
    velocity_to_bin,
)

MAESTRO_MIDI_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
)


def download_maestro(data_dir: str | Path) -> Path:
    """Download and extract MAESTRO v3.0.0 MIDI-only dataset if not already present."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    maestro_root = data_dir / "maestro-v3.0.0"
    csv_path = maestro_root / "maestro-v3.0.0.csv"
    if csv_path.exists():
        return maestro_root

    zip_path = data_dir / "maestro-v3.0.0-midi.zip"
    if not zip_path.exists():
        print(f"Downloading MAESTRO v3.0.0 MIDI zip to {zip_path} ...")
        urllib.request.urlretrieve(MAESTRO_MIDI_URL, zip_path)
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    assert csv_path.exists(), f"Expected {csv_path} after extraction"
    return maestro_root


def parse_midi_notes(midi_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse note-on events (onset_sec, pitch_0_87, velocity_1_127) with exact tempo tracking.

    Preserves measured onset order without sorting a near-onset window by pitch.
    """
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = mid.ticks_per_beat
    merged = mido.merge_tracks(mid.tracks)

    tempo = 500000  # default 120 BPM
    cur_sec = 0.0
    times: List[float] = []
    pitches: List[int] = []
    velocities: List[int] = []

    for msg in merged:
        if msg.time > 0:
            cur_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            if MIDI_MIN <= msg.note <= MIDI_MAX:
                times.append(cur_sec)
                pitches.append(msg.note - MIDI_MIN)
                velocities.append(msg.velocity)

    if not times:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint8),
        )

    times_arr = np.asarray(times, dtype=np.float64)
    pitches_arr = np.asarray(pitches, dtype=np.uint8)
    vel_arr = np.asarray(velocities, dtype=np.uint8)

    # Ensure non-decreasing timestamp order (stable sort preserves file order on ties)
    order = np.argsort(times_arr, kind="mergesort")
    times_arr = times_arr[order]
    pitches_arr = pitches_arr[order]
    vel_arr = vel_arr[order]
    # Shift piece start to t=0
    times_arr = times_arr - times_arr[0]
    return times_arr, pitches_arr, vel_arr


def permute_exact_ties(
    times: np.ndarray,
    pitches: np.ndarray,
    velocities: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly permute indices within exact timestamp ties (t_i == t_j)."""
    n = len(times)
    if n <= 1:
        return times, pitches, velocities
    # Fast check: are there any exact ties?
    eq = times[1:] == times[:-1]
    if not np.any(eq):
        return times, pitches, velocities

    idx = np.arange(n)
    i = 0
    while i < n - 1:
        if eq[i]:
            j = i + 1
            while j < n - 1 and eq[j]:
                j += 1
            # Tie group is [i .. j] inclusive
            sub = idx[i : j + 1].copy()
            rng.shuffle(sub)
            idx[i : j + 1] = sub
            i = j + 1
        else:
            i += 1
    return times[idx], pitches[idx], velocities[idx]


def prepare_maestro_cache(
    data_dir: str | Path,
    cache_dir: str | Path,
    val_seed: int = 12345,
) -> Dict[str, Path]:
    """Parse all MAESTRO v3.0.0 MIDI splits once and save fast .pt caches.

    Validation and test splits get a fixed seeded tie permutation so evaluation is
    strictly reproducible. Train split stores raw parsed sequences and shuffles
    exact ties fresh on every crop.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: cache_dir / f"maestro_{s}.pt" for s in ("train", "validation", "test")}
    if all(p.exists() for p in paths.values()):
        return paths

    maestro_root = download_maestro(data_dir)
    csv_path = maestro_root / "maestro-v3.0.0.csv"

    splits: Dict[str, List[dict]] = {"train": [], "validation": [], "test": []}
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    rng_fixed = np.random.default_rng(val_seed)
    print(f"Parsing {len(rows)} MAESTRO v3.0.0 MIDI files ...")
    for idx, row in enumerate(rows):
        split = row["split"]
        midi_path = maestro_root / row["midi_filename"]
        times, pitches, velocities = parse_midi_notes(midi_path)
        if len(pitches) < 32:
            continue
        if split in ("validation", "test"):
            times, pitches, velocities = permute_exact_ties(times, pitches, velocities, rng_fixed)
        splits[split].append(
            {
                "id": row["midi_filename"],
                "composer": row["canonical_composer"],
                "title": row["canonical_title"],
                "times": times,
                "pitches": pitches,
                "velocities": velocities,
            }
        )
        if (idx + 1) % 250 == 0:
            print(f"  parsed {idx + 1}/{len(rows)}")

    for split, items in splits.items():
        total_notes = sum(len(it["pitches"]) for it in items)
        print(f"Split {split:10s}: {len(items):4d} pieces, {total_notes:,} notes")
        torch.save(items, paths[split])
    return paths


class MaestroCropDataset(Dataset):
    """Random/fixed length crops over MAESTRO performances with causal timing & legal augmentation."""

    def __init__(
        self,
        pieces: List[dict],
        seq_len: int = 128,
        augment: bool = True,
        samples_per_epoch: Optional[int] = None,
        max_transpose: int = 6,
        tempo_jitter: float = 0.05,
        chord_window_sec: float = CHORD_WINDOW_SEC,
        seed: int = 42,
    ) -> None:
        self.pieces = [p for p in pieces if len(p["pitches"]) >= seq_len]
        self.seq_len = seq_len
        self.augment = augment
        self.max_transpose = max_transpose
        self.tempo_jitter = tempo_jitter
        self.chord_window_sec = chord_window_sec
        self.seed = seed

        lengths = np.array([len(p["pitches"]) - seq_len + 1 for p in self.pieces], dtype=np.float64)
        self.piece_probs = lengths / lengths.sum()
        self.cum_probs = np.cumsum(self.piece_probs)
        self.cum_probs[-1] = 1.0

        if samples_per_epoch is not None:
            self.num_samples = samples_per_epoch
        elif augment:
            # ~1 crop per 64 notes per epoch -> ~85k crops/epoch on train
            total_notes = sum(len(p["pitches"]) for p in self.pieces)
            self.num_samples = max(4096, total_notes // (seq_len // 2))
        else:
            # Deterministic non-overlapping crops for fast val loss
            self.fixed_crops: List[Tuple[int, int]] = []
            for pi, p in enumerate(self.pieces):
                n = len(p["pitches"])
                for start in range(0, n - seq_len + 1, seq_len):
                    self.fixed_crops.append((pi, start))
            self.num_samples = len(self.fixed_crops)

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.augment:
            # Use PyTorch worker/process entropy combined with idx
            return np.random.default_rng(torch.randint(0, 2**63 - 1, (1,)).item())
        return np.random.default_rng(self.seed + idx)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = self._get_rng(idx)
        if self.augment:
            u = rng.random()
            pi = int(np.searchsorted(self.cum_probs, u))
            piece = self.pieces[pi]
            max_start = len(piece["pitches"]) - self.seq_len
            start = int(rng.integers(0, max_start + 1))
        else:
            pi, start = self.fixed_crops[idx]
            piece = self.pieces[pi]

        end = start + self.seq_len
        times = piece["times"][start:end].copy()
        pitches = piece["pitches"][start:end].astype(np.int64).copy()
        velocities = piece["velocities"][start:end].copy()

        # Shift crop start to 0
        times = times - times[0]

        if self.augment:
            # 1. Randomize exact timestamp ties fresh per crop
            times, pitches, velocities = permute_exact_ties(times, pitches, velocities, rng)

            # 2. Legal pitch transposition keeping EVERY note inside 0..87 (MIDI 21..108)
            if self.max_transpose > 0:
                min_p = int(pitches.min())
                max_p = int(pitches.max())
                lo_shift = max(-self.max_transpose, -min_p)
                hi_shift = min(self.max_transpose, (NUM_PITCHES - 1) - max_p)
                if lo_shift < hi_shift:
                    shift = int(rng.integers(lo_shift, hi_shift + 1))
                    pitches = pitches + shift

            # 3. Slight global tempo jitter (0.95x..1.05x) BEFORE computing causal timing
            if self.tempo_jitter > 0.0:
                scale = float(rng.uniform(1.0 - self.tempo_jitter, 1.0 + self.tempo_jitter))
                times = times * scale

        dt_prev, is_chord_cont, timing_id = compute_causal_timing(
            times, chord_window_sec=self.chord_window_sec
        )

        prev_pitches = np.empty(self.seq_len, dtype=np.int64)
        prev_pitches[0] = BOS_PITCH
        prev_pitches[1:] = pitches[:-1]

        vel_bins = velocity_to_bin(velocities)

        return {
            "pitch": torch.from_numpy(pitches),
            "prev_pitch": torch.from_numpy(prev_pitches),
            "timing_id": torch.from_numpy(timing_id),
            "dt_prev": torch.from_numpy(dt_prev),
            "is_chord_cont": torch.from_numpy(is_chord_cont.astype(np.bool_)),
            "vel_bin": torch.from_numpy(vel_bins),
        }
