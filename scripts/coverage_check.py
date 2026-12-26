"""Coverage check for the sign-boundary detector.

The replay test only counts sentences cut in half. This script asks a
different question: of all the samples where a hand was visible, how many
actually end up in the sentence handed to the model?

Samples can be lost when
  * a short burst of hand movement at the start is followed by a long
    pause (the detector throws it away as a "stray wave"), or
  * a sentence is longer than the buffer (its beginning is dropped).

Each clip is streamed through the detector like a live camera would, then
followed by TAIL empty samples. Spans of samples handed to the model are
worked out exactly as RealtimePipeline does it.

Run from the project root:
    python scripts/coverage_check.py
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backend.sign_boundary import SignBoundaryDetector  # noqa: E402
from src.backend.realtime_pipeline import DEFAULT_BUFFER_SIZE  # noqa: E402

SPLIT = "test"            # "train", "validation" or "test"
N_CLIPS = 5000            # upper limit on clips to use
TAIL = 15                 # empty samples appended after each clip
BUFFER = DEFAULT_BUFFER_SIZE
SAMPLE_PERIOD_S = 0.2085
REST_VALUES = [4, 5, 6, 8]
SHOW_AT = 5               # rest_samples value for the worst-clips list
N_WORST = 5

ONE = np.ones(1, np.float32)
ZERO = np.zeros(1, np.float32)


def present_mask(left, right):
    return (np.abs(left).sum(axis=(1, 2)) > 0) | (np.abs(right).sum(axis=(1, 2)) > 0)


def spans_sent_to_model(present, rest):
    """(start, end) sample ranges the model would receive for this clip."""
    det = SignBoundaryDetector(rest_samples=rest)
    spans = []
    for i in range(len(present) + TAIL):
        on = bool(present[i]) if i < len(present) else False
        if det.update(ONE if on else ZERO, ZERO):
            have = min(i + 1, BUFFER)          # samples the buffer holds
            offset = i + 1 - have
            end = have - det.last_tail
            start = max(0, end - det.last_length)
            spans.append((offset + start, offset + end))
    return spans


def coverage(present, spans):
    covered = np.zeros(len(present), dtype=bool)
    for s, e in spans:
        covered[s:e] = True
    return float((present & covered).sum() / present.sum())


def rle(mask, limit=14):
    """Run-length text: 0x3 1x4 means 3 empty samples, then 4 with a hand."""
    runs, i = [], 0
    while i < len(mask):
        j = i
        while j < len(mask) and mask[j] == mask[i]:
            j += 1
        runs.append(f"{int(mask[i])}x{j - i}")
        i = j
    return " ".join(runs[:limit]) + (" ..." if len(runs) > limit else "")


files = sorted(glob.glob(f"data/processed/{SPLIT}/*.npz"))[:N_CLIPS]
if not files:
    sys.exit("No .npz files found. Run this from the project root.")

clips = []
for f in files:
    d = np.load(f, allow_pickle=True)
    if int(d["frame_count"]) < 10:
        continue
    p = present_mask(d["left_hand"], d["right_hand"])
    if not p.any():
        continue
    clips.append((Path(f).name, p))

print(f"split: {SPLIT} | clips used: {len(clips)} | buffer: {BUFFER} samples")
print()
print("rest_samples | wait after signing | all hand samples reached model | >=90% reached | <90% reached | median coverage")
print("-------------|--------------------|---------------------------------|----------------|--------------|----------------")

worst = []
for rest in REST_VALUES:
    covs = []
    for name, p in clips:
        spans = spans_sent_to_model(p, rest)
        c = coverage(p, spans) if spans else 0.0
        covs.append(c)
        if rest == SHOW_AT:
            worst.append((c, name, spans, p))
    covs = np.array(covs)
    full = (covs >= 0.999).mean()
    ok90 = ((covs >= 0.9) & (covs < 0.999)).mean()
    low = (covs < 0.9).mean()
    print(f"{rest:>12} | {rest * SAMPLE_PERIOD_S:>16.2f} s | {full:>31.1%} | {ok90:>14.1%} | "
          f"{low:>12.1%} | {np.median(covs):>14.1%}")

print()
print(f"Worst {N_WORST} clips at rest_samples={SHOW_AT}")
print("(1xN = N samples with a hand, 0xN = N samples without; spans are the sample ranges sent to the model)")
for c, name, spans, p in sorted(worst, key=lambda x: x[0])[:N_WORST]:
    print(f"- {name}: coverage {c:.0%}, spans {spans}")
    print(f"    {rle(p)}")