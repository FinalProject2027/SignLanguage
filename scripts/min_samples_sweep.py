"""Sweep the detector's min_samples setting.

min_samples is the shortest signing burst the detector accepts as a
sentence. Shorter bursts are thrown away as "stray waves". This script
shows how many clips get their hand samples to the model for different
values, with rest_samples fixed.

Run from the project root:
    python scripts/min_samples_sweep.py
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backend.sign_boundary import SignBoundaryDetector  # noqa: E402
from src.backend.realtime_pipeline import DEFAULT_BUFFER_SIZE  # noqa: E402

SPLIT = "test"
N_CLIPS = 5000
TAIL = 15
BUFFER = DEFAULT_BUFFER_SIZE
REST = 5
SAMPLE_PERIOD_S = 0.2085
MIN_VALUES = [3, 4, 5, 6, 8]

ONE = np.ones(1, np.float32)
ZERO = np.zeros(1, np.float32)


def present_mask(left, right):
    return (np.abs(left).sum(axis=(1, 2)) > 0) | (np.abs(right).sum(axis=(1, 2)) > 0)


def coverage_for(present, min_samples):
    det = SignBoundaryDetector(rest_samples=REST, min_samples=min_samples)
    covered = np.zeros(len(present), dtype=bool)
    for i in range(len(present) + TAIL):
        on = bool(present[i]) if i < len(present) else False
        if det.update(ONE if on else ZERO, ZERO):
            have = min(i + 1, BUFFER)
            offset = i + 1 - have
            end = have - det.last_tail
            start = max(0, end - det.last_length)
            covered[offset + start: offset + end] = True
    return float((present & covered).sum() / present.sum())


files = sorted(glob.glob(f"data/processed/{SPLIT}/*.npz"))[:N_CLIPS]
if not files:
    sys.exit("No .npz files found. Run this from the project root.")

clips = []
for f in files:
    d = np.load(f, allow_pickle=True)
    if int(d["frame_count"]) < 10:
        continue
    p = present_mask(d["left_hand"], d["right_hand"])
    if p.any():
        clips.append(p)

print(f"split: {SPLIT} | clips used: {len(clips)} | rest_samples fixed at {REST}")
print()
print("min_samples | shortest sentence | all reached | >=90% reached | <90% reached | nothing reached")
print("------------|-------------------|-------------|---------------|--------------|----------------")
for m in MIN_VALUES:
    covs = np.array([coverage_for(p, m) for p in clips])
    print(f"{m:>11} | {m * SAMPLE_PERIOD_S:>15.2f} s | {(covs >= 0.999).mean():>11.1%} | "
          f"{((covs >= 0.9) & (covs < 0.999)).mean():>13.1%} | {(covs < 0.9).mean():>12.1%} | "
          f"{(covs == 0).mean():>15.1%}")