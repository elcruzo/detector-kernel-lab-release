"""Measure resident GPU preprocessing kernels and check every candidate."""

import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np

from .backends import create
from .geometry import Geometry, reference
from .source import VARIANTS

CASES = {
    "hd-to-640": (1080, 1920, 640, 640),
    "4k-to-640": (2160, 3840, 640, 640),
    "720p-to-640": (720, 1280, 640, 640),
    "odd-to-640": (1081, 1921, 640, 640),
    "identity": (640, 640, 640, 640),
    "upsample": (480, 640, 800, 800),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("metal", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "both"), default="both"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--groups", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        min(args.repeats, args.samples, args.warmup, *args.groups) < 1
        or max(args.groups) > 1024
        or any(n % 32 for n in args.groups)
    ):
        parser.error(
            "Counts must be positive and groups must be multiples of 32 up to 1024"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    report = {
        "platform": platform.platform(),
        "numpy": np.__version__,
        "backend": args.backend,
        "repeats": args.repeats,
        "samples_per_repeat": args.samples,
        "warmup": args.warmup,
        "groups": args.groups,
        "seed": args.seed,
        "cases": [],
        "scope": "Resident input and preallocated output. GPU time and synchronized host wall time. No inference.",
    }
    dtypes = ("float16", "float32") if args.dtype == "both" else (args.dtype,)
    with (args.output / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case",
                "dtype",
                "variant",
                "group",
                "repeat",
                "sample",
                "wall_ms",
                "gpu_ms",
            ],
        )
        writer.writeheader()
        for case in args.cases:
            g = Geometry.make(*CASES[case])
            frame = rng.integers(0, 256, (g.ih, g.iw, 3), dtype=np.uint8)
            variants = [v for v in VARIANTS if g.supports(v)]
            for dtype in dtypes:
                started = time.perf_counter()
                backend = create(args.backend, frame, g, dtype)
                setup_ms = (time.perf_counter() - started) * 1000
                expected = reference(frame, g, dtype).astype(np.float32)
                tolerance = 0.0005 if dtype == "float16" else 0.0002
                checks = {}
                for variant in variants:
                    backend.run(variant, args.groups[0])
                    actual = backend.read().astype(np.float32)
                    error = float(np.max(np.abs(actual - expected)))
                    checks[variant] = {
                        "max_abs_error": error,
                        "passed": error <= tolerance,
                    }
                rows = []
                configs = [(v, t) for v in variants for t in args.groups]
                for repeat in range(args.repeats):
                    order = list(configs)
                    order_rng.shuffle(order)
                    for variant, group in order:
                        for _ in range(args.warmup):
                            backend.run(variant, group)
                        for sample in range(args.samples):
                            wall, gpu = backend.run(variant, group)
                            row = {
                                "case": case,
                                "dtype": dtype,
                                "variant": variant,
                                "group": group,
                                "repeat": repeat,
                                "sample": sample,
                                "wall_ms": wall,
                                "gpu_ms": gpu,
                            }
                            writer.writerow(row)
                            rows.append(row)
                    f.flush()
                summaries = []
                for variant, group in configs:
                    selected = [
                        r
                        for r in rows
                        if r["variant"] == variant and r["group"] == group
                    ]
                    item = {
                        "variant": variant,
                        "group": group,
                        "passed": checks[variant]["passed"],
                    }
                    for field in ("wall_ms", "gpu_ms"):
                        item[field] = dict(
                            zip(
                                ("p50", "p95", "p99"),
                                np.percentile(
                                    [r[field] for r in selected], [50, 95, 99]
                                ).tolist(),
                            )
                        )
                        item[field]["repeat_p50"] = [
                            float(
                                np.median(
                                    [r[field] for r in selected if r["repeat"] == rep]
                                )
                            )
                            for rep in range(args.repeats)
                        ]
                    summaries.append(item)
                report["cases"].append(
                    {
                        "case": case,
                        "dtype": dtype,
                        "geometry": g.__dict__,
                        "aligned": g.aligned,
                        "device": backend.info(),
                        "setup_ms": setup_ms,
                        "tolerance": tolerance,
                        "checks": checks,
                        "timings": summaries,
                    }
                )
                (args.output / "report.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
                print(case, dtype, checks, flush=True)
                del backend, expected


if __name__ == "__main__":
    main()
