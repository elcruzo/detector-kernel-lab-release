"""Verify sample coverage and summarize the fixed TensorRT graph experiment."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np


def summarize(root):
    report_path = root / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
    else:
        with gzip.open(root / "report.json.gz", "rt") as handle:
            report = json.load(handle)
    if (
        report["status"] != "passed"
        or len(report["checks"]) != 6
        or len({c["fixture"] for c in report["checks"]}) != 6
    ):
        raise ValueError("A complete successful six-fixture validation is required")
    if not all(
        c["all_candidates_exact"] and c["updated_input_exact"] for c in report["checks"]
    ):
        raise ValueError("Numerical checks did not pass")
    fixtures = {
        c["fixture"] for c in report["checks"] if c["fixture"].endswith("1080p")
    }
    candidates = set(report["candidates"])
    base_candidates = {
        "public",
        "fixed_serial",
        "fixed_queued",
        "graph",
        "graph_selective",
    }
    if len(fixtures) != 2 or candidates not in (
        base_candidates,
        base_candidates | {"graph_indexed"},
        base_candidates | {"graph_indexed", "graph_fused", "graph_fused_capture"},
        base_candidates
        | {
            "graph_indexed",
            "graph_fused",
            "graph_fused_capture",
            "graph_fused_offsets",
        },
        base_candidates
        | {
            "graph_indexed",
            "graph_fused",
            "graph_fused_capture",
            "graph_fused_offsets",
            "graph_fused_finish",
        },
    ):
        raise ValueError("Unexpected fixtures or candidates")
    expected = {
        (f, c, b, s)
        for f in fixtures
        for c in candidates
        for b in range(report["blocks"])
        for s in range(report["samples"])
    }
    samples_path = root / "samples.csv"
    if not samples_path.exists():
        samples_path = root / "samples.csv.gz"
    opener = gzip.open if samples_path.suffix == ".gz" else open
    with opener(samples_path, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen, groups = set(), {}
    for row in rows:
        key = (row["fixture"], row["candidate"], int(row["block"]), int(row["sample"]))
        if key in seen or key not in expected:
            raise ValueError(f"Duplicate or unexpected sample: {key}")
        seen.add(key)
        values = [float(row["host_ms"]), float(row["gpu_span_ms"])]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Invalid timing sample")
        groups.setdefault(key[:2], []).append((key[2], *values))
    if seen != expected:
        raise ValueError(f"Missing {len(expected - seen)} samples")
    result = {
        "samples": len(rows),
        "scope": report["scope"],
        "timing_condition": report.get("timing_condition", "not_recorded"),
        "clean_timing": report.get("clean_timing"),
        "fixtures": {},
    }
    for fixture in sorted(fixtures):
        result["fixtures"][fixture] = {}
        baseline = np.median([r[1] for r in groups[(fixture, "public")]])
        for candidate in sorted(candidates):
            values = np.asarray(groups[(fixture, candidate)])
            host = np.percentile(values[:, 1], [50, 95, 99])
            result["fixtures"][fixture][candidate] = {
                "host_p50_p95_p99_ms": host.tolist(),
                "gpu_span_p50_p95_p99_ms": np.percentile(
                    values[:, 2], [50, 95, 99]
                ).tolist(),
                "host_p50_speedup_vs_public": float(baseline / host[0]),
                "block_host_p50_ms": [
                    float(np.median(values[values[:, 0] == b, 1]))
                    for b in range(report["blocks"])
                ],
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summarize(args.root), indent=2) + "\n")
