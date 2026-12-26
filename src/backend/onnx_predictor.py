"""ONNX predictor (Member 4, Person B): turns one finished sentence into text.

Matches the team's training code (train_dataset.py, train_loop.py):
  * per sample, the landmark arrays are flattened as (T, points*3) and joined:
    left hand 63 + right hand 63 + pose 75 + face 120 = 321 ("full");
    "hands" uses the first two (126), "hands_pose" the first three (201)
  * the sentence is zero-padded at the END, or cut to its FIRST samples, to
    the model's input length
  * the model returns scores shaped (1, 50, 5000); the text is the
    highest-scoring token at each of the 50 positions, decoded by the BPE
    tokenizer with special tokens ([PAD], [SOS], [EOS]) skipped

Use it as the pipeline's model function:
    predictor = OnnxSignPredictor(r"C:\\path\\full_model.onnx")
    pipeline = RealtimePipeline(predictor)
"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER = ROOT / "models" / "how2sign_bpe.json"
CONFIGS = {
    "hands": ("left_hand", "right_hand"),
    "hands_pose": ("left_hand", "right_hand", "pose"),
    "full": ("left_hand", "right_hand", "pose", "face"),
}
FEATURES = {"hands": 126, "hands_pose": 201, "full": 321}


class OnnxSignPredictor:
    def __init__(self, onnx_path, config="full", tokenizer_path=DEFAULT_TOKENIZER,
                 default_frames=150):
        self.config = config
        self.keys = CONFIGS[config]
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        frames, features = inp.shape[1], inp.shape[2]
        if isinstance(features, int) and features != FEATURES[config]:
            raise ValueError(
                f"The model expects {features} features per sample, but config "
                f"'{config}' gives {FEATURES[config]}. Pick the matching config.")
        # fixed length models (e.g. 60) keep it; variable length ones use 150
        self.n_frames = frames if isinstance(frames, int) else default_frames
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.last_timing_ms = {}

    def build_input(self, arrays):
        """Dict of (T, points, 3) arrays -> one (1, n_frames, features) array."""
        t = len(arrays[self.keys[0]])
        feats = np.concatenate(
            [np.asarray(arrays[k]).reshape(t, -1) for k in self.keys], axis=1
        ).astype(np.float32)
        if t < self.n_frames:
            pad = np.zeros((self.n_frames - t, feats.shape[1]), dtype=np.float32)
            feats = np.vstack([feats, pad])
        else:
            feats = feats[: self.n_frames]
        return feats[None, :, :]

    def __call__(self, arrays):
        t0 = time.perf_counter()
        x = self.build_input(arrays)
        t1 = time.perf_counter()
        scores = self.session.run(None, {self.input_name: x})[0]   # (1, 50, vocab)
        t2 = time.perf_counter()
        ids = np.argmax(scores[0], axis=-1).tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        t3 = time.perf_counter()
        self.last_timing_ms = {
            "prepare": (t1 - t0) * 1000.0,
            "model": (t2 - t1) * 1000.0,
            "decode": (t3 - t2) * 1000.0,
            "total": (t3 - t0) * 1000.0,
        }
        return text