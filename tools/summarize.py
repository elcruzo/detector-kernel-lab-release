"""Verify raw timing coverage and summarize a fixed threadgroup size."""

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
    parser.add_argument("--group", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.directory / "report.json"
    if not report_path.exists():
        report_path = report_path.with_suffix(".json.gz")
    open_report = gzip.open if report_path.suffix == ".gz" else open
    with open_report(report_path, "rt") as handle:
        report = json.load(handle)
    path = args.directory / "samples.csv"
    if not path.exists():
        path = path.with_suffix(".csv.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    groups = defaultdict(list)
    seen = set()
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["case"], row["dtype"], row["variant"], int(row["group"]))
            identity = (*key, int(row["repeat"]), int(row["sample"]))
            values = [float(row[k]) for k in ("wall_ms", "gpu_ms")]
            if identity in seen or not np.isfinite(values).all() or min(values) <= 0:
                raise ValueError("Duplicate or invalid timing")
            seen.add(identity)
            groups[key].append((int(row["repeat"]), *values))
    expected = {
        (c["case"], c["dtype"], v, g, r, s)
        for c in report["cases"]
        for v in c["checks"]
        for g in report["groups"]
        for r in range(report["repeats"])
        for s in range(report["samples_per_repeat"])
    }
    if seen != expected:
        raise ValueError("Incomplete or unexpected sample coverage")
    result = {"samples": len(seen), "group": args.group, "cases": []}
    for case in report["cases"]:
        entry = {"case": case["case"], "dtype": case["dtype"], "variants": {}}
        baseline = groups[case["case"], case["dtype"], "direct", args.group]
        for variant, check in case["checks"].items():
            values = groups[case["case"], case["dtype"], variant, args.group]
            metrics = {
                "passed": check["passed"],
                "max_abs_error": check["max_abs_error"],
            }
            for index, field in ((1, "wall_ms"), (2, "gpu_ms")):
                data = [v[index] for v in values]
                stats = dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile(data, [50, 95, 99]).tolist(),
                    )
                )
                stats["reduction_vs_direct_pct"] = 100 * (
                    1 - stats["p50"] / np.median([v[index] for v in baseline])
                )
                stats["paired_repeat_reduction_pct"] = [
                    100
                    * (
                        1
                        - np.median([v[index] for v in values if v[0] == r])
                        / np.median([v[index] for v in baseline if v[0] == r])
                    )
                    for r in range(report["repeats"])
                ]
                metrics[field] = stats
                recorded = next(
                    t
                    for t in case["timings"]
                    if t["variant"] == variant and t["group"] == args.group
                )
                for q in ("p50", "p95", "p99"):
                    if abs(stats[q] - recorded[field][q]) > 1e-9:
                        raise ValueError("Summary does not match raw samples")
            entry["variants"][variant] = metrics
        result["cases"].append(entry)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(seen)} samples")


if __name__ == "__main__":
    main()
