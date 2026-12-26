"""Time .onnx models: one forward pass on one 60-sample sentence.

Run from the project root:
    python scripts/benchmark_onnx.py "path\to\a.onnx" "path\to\b.onnx"
Random numbers are fed in, so this measures SPEED, not accuracy.
"""
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

RUNS, WARMUP, TARGET_MS = 100, 10, 150.0   # target from the project blueprint

print("model | input shape | mean (ms) | median (ms) | p95 (ms) | max (ms) | < 150 ms (mean)")
print("------|-------------|-----------|-------------|----------|----------|----------------")
for path in sys.argv[1:]:
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]   # batch size 1
    x = np.random.randn(*shape).astype(np.float32)
    for _ in range(WARMUP):
        sess.run(None, {inp.name: x})
    ms = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        ms.append((time.perf_counter() - t0) * 1000.0)
    ms = np.array(ms)
    verdict = "PASS" if ms.mean() < TARGET_MS else "FAIL"
    print(f"{Path(path).stem} | {tuple(shape)} | {ms.mean():.1f} | {np.median(ms):.1f} | "
          f"{np.percentile(ms, 95):.1f} | {ms.max():.1f} | {verdict}")