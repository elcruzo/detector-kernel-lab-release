"""Verify coverage and summarize fixed-shape YOLO decode timings."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.directory / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
    else:
        with gzip.open(str(report_path) + ".gz", "rt") as handle:
            report = json.load(handle)
    path = args.directory / "samples.csv"
    if not path.exists():
        path = path.with_suffix(".csv.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    seen = set()
    groups = defaultdict(list)
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["case"], row["candidate"])
            identity = (*key, int(row["repeat"]), int(row["sample"]))
            value = float(row["ms"])
            if identity in seen or not np.isfinite(value) or value <= 0:
                raise ValueError("Invalid or duplicate timing")
            seen.add(identity)
            groups[key].append((int(row["repeat"]), value))
    expected = {
        (case["case"], candidate, repeat, sample)
        for case in report["checks"]
        for candidate in ("reference", "selective")
        for repeat in range(report["repeats"])
        for sample in range(report["samples_per_repeat"])
    }
    if seen != expected:
        raise ValueError("Incomplete sample coverage")
    result = {"samples": len(seen), "groups": []}
    for (case, candidate), values in sorted(groups.items()):
        result["groups"].append(
            {
                "case": case,
                "candidate": candidate,
                "ms": dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile([v for _, v in values], [50, 95, 99]).tolist(),
                    )
                ),
                "repeat_p50_ms": [
                    float(np.median([v for r, v in values if r == repeat]))
                    for repeat in range(report["repeats"])
                ],
            }
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(seen)} samples")


if __name__ == "__main__":
    main()
