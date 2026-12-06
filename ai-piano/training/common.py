"""Shared constants, causal timing transform, and helper utilities for Piano Genie."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# Piano geometry
MIDI_MIN = 21   # A0
MIDI_MAX = 108  # C8
NUM_PITCHES = 88
BOS_PITCH = 88  # Previous-pitch embedding token for sequence start
PITCH_VOCAB = 89

# Discrete controller geometry
NUM_BUTTONS = 8
BUTTON_SCALARS = np.array([b / 3.5 - 1.0 for b in range(NUM_BUTTONS)], dtype=np.float32)

# Causal timing geometry (mirrored bit-for-bit in JS)
CHORD_WINDOW_SEC = 0.020  # 20 ms from the FIRST event of the current chord group
NUM_DT_BUCKETS = 32
# Bucket 0: BOS
# Bucket 1: dt_prev <= 0.020 s (fast/chord onset)
# Buckets 2..30: 29 log-spaced bins covering (0.020, 2.0] s
# Bucket 31: dt_prev > 2.0 s (overflow / long rest)
DT_MIN_SEC = 0.020
DT_MAX_SEC = 2.0
DT_EDGES = np.geomspace(DT_MIN_SEC, DT_MAX_SEC, 30, dtype=np.float64)  # length 30 -> 29 intervals
# Combine dt_bucket (0..31) with causal chord-continuation flag (0 or 1):
# timing_id = 0 for BOS; for t > 0, timing_id = dt_bucket * 2 + is_chord_cont (in 2..63)
TIMING_VOCAB = NUM_DT_BUCKETS * 2  # 64

# Velocity quantization for optional detached velocity head
NUM_VEL_BINS = 32


def dt_to_bucket(dt_prev: float) -> int:
    """Map elapsed time since previous event (seconds) to bucket in [1..31]."""
    if dt_prev <= DT_MIN_SEC:
        return 1
    if dt_prev > DT_MAX_SEC:
        return NUM_DT_BUCKETS - 1
    # Binary search matching JS implementation exactly
    # DT_EDGES[0] == 0.020, DT_EDGES[29] == 2.0
    # Return b in [2..30] such that DT_EDGES[b-2] < dt_prev <= DT_EDGES[b-1]
    lo = 0
    hi = len(DT_EDGES) - 1  # 29
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if dt_prev <= DT_EDGES[mid]:
            hi = mid
        else:
            lo = mid
    return lo + 2


def compute_causal_timing(
    times: np.ndarray,
    chord_window_sec: float = CHORD_WINDOW_SEC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal timing features for an ordered sequence of onset times (seconds).

    Causal contract (identical in Python & JS):
      - Event 0: dt_prev = 0.0, is_chord_cont = 0, timing_id = 0 (BOS), group_start = times[0]
      - Event t > 0:
          dt_prev = max(0.0, times[t] - times[t-1])
          if (times[t] - group_start) <= chord_window_sec:
              is_chord_cont = 1   (group_start stays anchored to first event!)
          else:
              is_chord_cont = 0
              group_start = times[t]
          timing_id = dt_to_bucket(dt_prev) * 2 + is_chord_cont

    Returns:
        dt_prev: float32 array [T]
        is_chord_cont: uint8 array [T] (0 or 1)
        timing_id: int64 array [T] (in 0..63)
    """
    n = len(times)
    dt_prev = np.zeros(n, dtype=np.float32)
    is_chord_cont = np.zeros(n, dtype=np.uint8)
    timing_id = np.zeros(n, dtype=np.int64)
    if n == 0:
        return dt_prev, is_chord_cont, timing_id

    group_start = float(times[0])
    for i in range(1, n):
        t_i = float(times[i])
        dt = max(0.0, t_i - float(times[i - 1]))
        dt_prev[i] = dt
        if (t_i - group_start) <= chord_window_sec:
            cc = 1
        else:
            cc = 0
            group_start = t_i
        is_chord_cont[i] = cc
        b = dt_to_bucket(dt)
        timing_id[i] = b * 2 + cc
    return dt_prev, is_chord_cont, timing_id


def button_idx_to_scalar(idx: int) -> float:
    return idx / 3.5 - 1.0


def velocity_to_bin(vel: np.ndarray) -> np.ndarray:
    """Map MIDI velocity [1..127] to bin [0..31]."""
    v = np.clip(vel.astype(np.int64), 1, 127)
    return np.clip(((v - 1) * NUM_VEL_BINS) // 127, 0, NUM_VEL_BINS - 1)


def bin_to_velocity(b: int) -> int:
    """Representative MIDI velocity for bin [0..31]."""
    return int(round(1 + (b + 0.5) * 127.0 / NUM_VEL_BINS))


def gap_weight_from_dt(dt_prev: np.ndarray, fade_start: float = 0.5, fade_end: float = 1.0) -> np.ndarray:
    """Smoothly downweight melodic contour pairs across long gaps (0.5s -> 1.0s)."""
    return np.clip((fade_end - dt_prev) / max(1e-6, fade_end - fade_start), 0.0, 1.0).astype(np.float32)


def export_timing_spec() -> dict:
    """JSON-serializable timing constants so JS matches Python bit-for-bit."""
    return {
        "midi_min": MIDI_MIN,
        "midi_max": MIDI_MAX,
        "num_pitches": NUM_PITCHES,
        "bos_pitch": BOS_PITCH,
        "num_buttons": NUM_BUTTONS,
        "button_scalars": [float(x) for x in BUTTON_SCALARS],
        "chord_window_sec": CHORD_WINDOW_SEC,
        "num_dt_buckets": NUM_DT_BUCKETS,
        "dt_min_sec": DT_MIN_SEC,
        "dt_max_sec": DT_MAX_SEC,
        "dt_edges": [float(x) for x in DT_EDGES],
        "timing_vocab": TIMING_VOCAB,
        "num_vel_bins": NUM_VEL_BINS,
    }


def self_test() -> None:
    # Check edge cases for dt_to_bucket
    assert dt_to_bucket(0.0) == 1
    assert dt_to_bucket(0.020) == 1
    assert dt_to_bucket(0.020001) == 2
    assert dt_to_bucket(2.0) == 30
    assert dt_to_bucket(2.0001) == 31
    assert dt_to_bucket(10.0) == 31

    # Verify anchored chord group doesn't chain a fast 16th-note run into one giant chord
    # 15 ms steps: 0.000, 0.015 (cc=1), 0.030 (cc=0, new group_start=0.030), 0.045 (cc=1)
    times = np.array([0.000, 0.015, 0.030, 0.045, 0.250, 3.000], dtype=np.float64)
    dt, cc, tid = compute_causal_timing(times)
    assert list(cc) == [0, 1, 0, 1, 0, 0], f"Unexpected cc: {cc}"
    assert tid[0] == 0
    assert tid[1] == 1 * 2 + 1
    assert tid[2] == 1 * 2 + 0
    assert tid[5] == 31 * 2 + 0
    assert math.isclose(button_idx_to_scalar(0), -1.0, abs_tol=1e-6)
    assert math.isclose(button_idx_to_scalar(7), 1.0, abs_tol=1e-6)


if __name__ == "__main__":
    self_test()
    print("common.py self_test PASS")
