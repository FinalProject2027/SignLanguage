"""Measure the real "post-finalization + TTS" latency (no camera needed).

For each test sentence this does what the live system does after the
detector fires:
    t_capture  sentence finalized (the trigger)
    model      real ONNX model on a real clip           -> t_infer
    cleanup    Member 3's TextPostProcessor             -> t_smooth
    speech     Member 3's TTS engine, timed             -> t_playback
               (the moment the speech engine reports that speech started)
The rows go to a CSV through Member 3's TelemetryCollector; then run
    python scripts/telemetry_summary.py <that csv>

Your speakers will play each sentence, so turn the volume to a comfortable level.

Run from the project root:
    python scripts/measure_post_tts.py "C:\\path\\full_model.onnx"
Optional:  --n 20  --config full  --split validation
           --fixed-text "Thank you very much for coming to the show today"
           --log outputs/post_tts_telemetry.csv
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.onnx_predictor import OnnxSignPredictor  # noqa: E402
from src.backend.timed_tts import TimedTTSEngine  # noqa: E402
from src.backend.processor import TextPostProcessor  # noqa: E402
from src.backend.telemetry import TelemetryCollector  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("onnx_path")
parser.add_argument("--n", type=int, default=20)
parser.add_argument("--config", default="full", choices=["full", "hands", "hands_pose"])
parser.add_argument("--split", default="validation")
parser.add_argument("--fixed-text", default="Thank you very much for coming to the show today")
parser.add_argument("--log", default="outputs/post_tts_telemetry.csv")
args = parser.parse_args()

files = sorted(glob.glob(f"data/processed/{args.split}/*.npz"))
if not files:
    sys.exit(f"No .npz files in data/processed/{args.split}. Run from the project root.")

log_path = ROOT / args.log
log_path.parent.mkdir(parents=True, exist_ok=True)
if log_path.exists():
    log_path.unlink()                     # each run starts a fresh file

predictor = OnnxSignPredictor(args.onnx_path, config=args.config)
post = TextPostProcessor()
telemetry = TelemetryCollector(log_filepath=str(log_path))
tts = TimedTTSEngine()
tts.start_worker()


def wait_for(meta, key, seconds):
    t0 = time.perf_counter()
    while key not in meta and time.perf_counter() - t0 < seconds:
        time.sleep(0.005)
    return key in meta


# Warm-up: the first utterance includes speech-engine start-up, so it is not logged.
warm = {}
tts.speak_async("Ready.", warm)
if not wait_for(warm, "t_finished", 15):
    tts.stop_worker()
    sys.exit("The speech engine did not respond within 15 s. Check your audio device.")

print(f"speaking {args.n} sentences (fixed text: {bool(args.fixed_text)})...\n")
for i in range(args.n):
    d = np.load(files[i % len(files)], allow_pickle=True)
    arrays = {k: d[k] for k in ("left_hand", "right_hand", "pose", "face")}

    t_capture = time.perf_counter()                 # sentence finalized
    text = predictor(arrays)
    t_infer = time.perf_counter()
    smoothed = post.process_sequence(args.fixed_text or text)
    t_smooth = time.perf_counter()
    meta = {}
    tts.speak_async(smoothed, meta)

    if not wait_for(meta, "t_finished", 40):          # also lets it finish before the next one
        print(f"sentence {i + 1}: speech did not finish within 40 s - skipped")
        continue
    if "t_playback" not in meta:
        tts.stop_worker()
        sys.exit("This voice sent no word events, so the start of the audio cannot be timed. "
                 "Try another voice, or tell Member 4.")

    telemetry.record_event(str(i + 1), {
        "t_capture": t_capture, "t_infer": t_infer, "t_smooth": t_smooth,
        "t_synth": meta.get("t_dequeued", t_smooth), "t_playback": meta["t_playback"],
    }, smoothed)
    row = telemetry.data[-1]
    print(f"sentence {i + 1}: model {row[7]:.1f} ms | text ready -> audio {row[8]:.1f} ms "
          f"| trigger -> audio {row[9]:.1f} ms")
    time.sleep(0.3)

tts.stop_worker()
print(f"\nsaved: {log_path}")
print(f"next:  python scripts/telemetry_summary.py {args.log}")