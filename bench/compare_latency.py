"""Verify paired outputs and summarize synchronized wall and CUDA event samples."""

import json
import math
from pathlib import Path
import statistics
import sys

SOURCE, ROWS, DIGEST = "revision", "rows", "output_sha256"
DIMENSIONS = ("m", "n", "k")
RATE, PEAK = "calls_s", "peak_bytes"


def describe(values):
    values = sorted(values)
    return [round(values[math.ceil(p * len(values) / 100) - 1], 3)
            for p in (50, 95, 99, 99.9)]


def report(root):
    groups = {}
    for seed in range(17, 23):
        results = [json.loads((root / f"{arm}{seed}.json").read_text()) for arm in ("before", "after")]
        for key in ("seed", "torch", "cuda", "gpu", "python", SOURCE):
            if results[0][key] != results[1][key]:
                raise ValueError(f"paired environment differs on {key}")
        if results[0]["seed"] != seed:
            raise ValueError("wrong replay seed")
        for a, b in zip(*(r[ROWS] for r in results), strict=True):
            case = tuple(a[k] for k in DIMENSIONS)
            if case != tuple(b[k] for k in DIMENSIONS) or a[DIGEST] != b[DIGEST]:
                raise ValueError(f"changed output on {case}, seed {seed}")
            if len(a["samples_us"]) != len(b["samples_us"]):
                raise ValueError("different measurement counts")
            groups.setdefault(case, []).append((a, b))
    # The same number of launches at each M. The mixed workload rate
    # is the harmonic mean over those equally weighted call counts.
    for n in (3072, 6144):
        cells = [pairs for case, pairs in groups.items() if case[1] == n]
        print("mixed M, N", n)
        for arm in (0, 1):
            rates = [len(cells) / sum(1 / cell[i][arm][RATE] for cell in cells)
                     for i in range(len(cells[0]))]
            wall, device = zip(*(sample for cell in cells for pair in cell
                                 for sample in pair[arm]["samples_us"]))
            print(len(wall), "wall us", describe(wall), "event us", describe(device),
                  "calls/s", round(statistics.mean(rates)), "+/-", round(statistics.stdev(rates)))
    for case, pairs in groups.items():
        print(case)
        for runs in zip(*pairs):
            wall, device = zip(*(sample for row in runs for sample in row["samples_us"]))
            rates = [row[RATE] for row in runs]
            print(len(wall), "wall us", describe(wall), "event us", describe(device),
                  "rate", round(statistics.mean(rates)), "+/-", round(statistics.stdev(rates)),
                  "peak B", max(row[PEAK] for row in runs))
        print("paired ratios", [round(b[RATE] / a[RATE], 3) for a, b in pairs])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
