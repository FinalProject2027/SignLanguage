"""Summarize a telemetry CSV (written by TelemetryCollector) as a performance table.

Run from the project root:
    python scripts/telemetry_summary.py path\\to\\benchmark_telemetry.csv

Columns used: L_inf_ms (trigger -> model done), L_tts_ms (cleaned text ready
-> audio starts), L_post_ms (trigger -> audio starts).
Targets from the project blueprint: inference < 150 ms, post-finalization
+ TTS < 600 ms.
"""
import csv
import sys

import numpy as np

METRICS = [
    ("L_inf_ms", "Model inference latency", 150.0),
    ("L_tts_ms", "Text ready -> audio starts", None),
    ("L_post_ms", "Post-finalization + TTS latency", 600.0),
]

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/telemetry_summary.py path\\to\\telemetry.csv")

with open(sys.argv[1], newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
if not rows:
    sys.exit("The CSV has no data rows.")

print(f"rows: {len(rows)}" + ("   (very few rows: treat the numbers with care)" if len(rows) < 20 else ""))
print()
print("metric                           | target   | mean (ms) | median (ms) | p95 (ms) | max (ms) | mean ok | p95 ok")
print("---------------------------------|----------|-----------|-------------|----------|----------|---------|-------")
warnings = []
for col, label, target in METRICS:
    if col not in rows[0]:
        print(f"{label:<32} | column {col} not found")
        continue
    v = np.array([float(r[col]) for r in rows])
    if (v < 0).any():
        warnings.append(f"{col}: {int((v < 0).sum())} negative value(s) - timestamps are on different clocks or one was missing")
    if (v > 60000).any():
        warnings.append(f"{col}: {int((v > 60000).sum())} value(s) over 60 s - a timestamp was probably missing (it defaults to 0)")
    if len(v) > 1 and np.ptp(v) == 0:
        warnings.append(f"{col}: every row has the same value - this may be simulated data")
    tgt = f"< {target:.0f} ms" if target else "-"
    ok_mean = "-" if not target else ("PASS" if v.mean() < target else "FAIL")
    ok_p95 = "-" if not target else ("PASS" if np.percentile(v, 95) < target else "FAIL")
    print(f"{label:<32} | {tgt:<8} | {v.mean():>9.1f} | {np.median(v):>11.1f} | "
          f"{np.percentile(v, 95):>8.1f} | {v.max():>8.1f} | {ok_mean:<7} | {ok_p95}")

if warnings:
    print("\nCheck before using these numbers:")
    for w in warnings:
        print("  -", w)