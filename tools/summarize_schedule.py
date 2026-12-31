"""Verify and summarize Metal submission timings."""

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
    identities = set()
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["case"], row["mode"], int(row["count"])
            identity = (*key, int(row["repeat"]), int(row["sample"]))
            values = [float(row["wall_ms"]), float(row["gpu_span_ms"])]
            if (
                identity in identities
                or not np.isfinite(values).all()
                or min(values) <= 0
            ):
                raise ValueError("Invalid or duplicate sample")
            identities.add(identity)
            groups[key].append(values)
    modes = report.get(
        "modes",
        ["serial", "queued", "batch", "native_serial", "native_queued", "native_batch"],
    )
    cases = report.get("cases", ["hd", "4k"])
    counts = report.get("counts", [1, 8, 32, 128])
    expected = {
        (case, mode, count, repeat, sample)
        for case in cases
        for mode in modes
        for count in counts
        for repeat in range(report["repeats"])
        for sample in range(report["samples_per_repeat"])
    }
    if identities != expected:
        raise ValueError("Incomplete sample coverage")
    result = {"samples": len(identities), "groups": []}
    for (case, mode, count), values in sorted(groups.items()):
        data = np.asarray(values) * 1000 / count
        result["groups"].append(
            {
                "case": case,
                "mode": mode,
                "count": count,
                "wall_us_per_frame": dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile(data[:, 0], [50, 95, 99]).tolist(),
                    )
                ),
                "gpu_span_us_per_frame": dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile(data[:, 1], [50, 95, 99]).tolist(),
                    )
                ),
            }
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(identities)} samples")


if __name__ == "__main__":
    main()
