"""Run the real ONNX model on real clips (no camera needed).

Prints the reference sentence and the model's prediction for a few clips,
and the time spent in each stage (prepare input / model / decode).

Run from the project root:
    python scripts/predict_clips.py "C:\\path\\full_model.onnx"
Optional:  --config full|hands|hands_pose   --split validation   --n 10
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backend.onnx_predictor import OnnxSignPredictor  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("onnx_path")
parser.add_argument("--config", default="full", choices=["full", "hands", "hands_pose"])
parser.add_argument("--split", default="validation")
parser.add_argument("--n", type=int, default=10)
args = parser.parse_args()

files = sorted(glob.glob(f"data/processed/{args.split}/*.npz"))
if not files:
    sys.exit(f"No .npz files in data/processed/{args.split}. Run from the project root.")

predictor = OnnxSignPredictor(args.onnx_path, config=args.config)
print(f"model input length: {predictor.n_frames} samples | config: {args.config}\n")

timings = []
for path in files[: args.n]:
    d = np.load(path, allow_pickle=True)
    arrays = {k: d[k] for k in ("left_hand", "right_hand", "pose", "face")}
    text = predictor(arrays)
    timings.append(predictor.last_timing_ms)
    print(f"clip: {Path(path).name} ({len(arrays['pose'])} samples)")
    print(f"  reference : {d['text']}")
    print(f"  prediction: {text}")

print("\nstage         | mean (ms) | max (ms)")
print("--------------|-----------|---------")
for stage in ("prepare", "model", "decode", "total"):
    v = np.array([t[stage] for t in timings])
    print(f"{stage:<13} | {v.mean():>9.1f} | {v.max():>8.1f}")