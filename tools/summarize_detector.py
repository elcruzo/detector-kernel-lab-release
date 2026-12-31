"""Verify and summarize SSD benchmark samples."""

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
    groups = defaultdict(list)
    seen = set()
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                int(row.get("case", row.get("size"))),
                row["boundary"],
                row["candidate"],
            )
            identity = (*key, int(row["repeat"]), int(row["sample"]))
            value = float(row["ms"])
            if identity in seen or not np.isfinite(value) or value <= 0:
                raise ValueError("Invalid or duplicate timing")
            seen.add(identity)
            groups[key].append((int(row["repeat"]), value))
    if "checks" in report:
        cases = [c["case"] for c in report["checks"]]
        boundaries, candidates = (
            ("postprocess", "complete"),
            report.get("candidates", ("original", "vectorized")),
        )
        repeats, samples = report["repeats"], report["samples_per_repeat"]
    else:
        cases = [c["size"] for c in report["cases"]]
        boundaries = ("preprocess", "complete")
        candidates = (
            "torch_resize",
            "torch_specialized",
            "metal_direct",
            "metal_specialized",
        )
        repeats, samples = report["repeats"], report["samples_per_repeat"]
    expected = {
        (case, boundary, candidate, repeat, sample)
        for case in cases
        for boundary in boundaries
        for candidate in candidates
        for repeat in range(repeats)
        for sample in range(samples)
    }
    if seen != expected:
        raise ValueError("Incomplete sample coverage")
    result = {"samples": len(seen), "groups": []}
    for key, values in sorted(groups.items()):
        data = [v for _, v in values]
        result["groups"].append(
            {
                "case": key[0],
                "boundary": key[1],
                "candidate": key[2],
                "ms": dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile(data, [50, 95, 99]).tolist(),
                    )
                ),
                "repeat_p50_ms": [
                    float(np.median([v for r, v in values if r == repeat]))
                    for repeat in range(repeats)
                ],
            }
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(seen)} samples")


if __name__ == "__main__":
    main()
