"""Benchmark fixed-shape YOLO decoding on synthetic dense outputs."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

from .yolo_decode import reference_decode, selective_decode


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    if min(args.repeats, args.samples) < 1:
        parser.error("Counts must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(822)
    order = random.Random(918)
    sync = {
        "mps": torch.mps.synchronize,
        "cuda": torch.cuda.synchronize,
        "cpu": lambda: None,
    }[args.device]
    rows, checks = [], []
    with torch.inference_mode():
        for dtype in (torch.float16, torch.float32):
            for active in (0, 12, 1000):
                dense = torch.rand((1, 84, 8400), generator=generator)
                dense[:, :4] *= 640
                dense[:, 4:] *= 0.49
                selected = torch.randperm(8400, generator=generator)[:active]
                classes = torch.randint(80, (active,), generator=generator)
                dense[0, classes + 4, selected] = 0.5 + 0.5 * torch.rand(
                    active, generator=generator
                )
                digest = hashlib.sha256(dense.numpy().tobytes()).hexdigest()
                dense = dense.to(device=args.device, dtype=dtype)
                expected, actual = reference_decode(dense), selective_decode(dense)
                for field in expected:
                    torch.testing.assert_close(
                        actual[field], expected[field], rtol=0, atol=0
                    )
                case = f"{str(dtype).split('.')[-1]}-{active}"
                checks.append(
                    {
                        "case": case,
                        "active": active,
                        "output_count": len(expected["scores"]),
                        "input_sha256_fp32": digest,
                        "passed": True,
                    }
                )
                for repeat in range(args.repeats):
                    candidates = [
                        ("reference", reference_decode),
                        ("selective", selective_decode),
                    ]
                    order.shuffle(candidates)
                    for name, fn in candidates:
                        for _ in range(3):
                            fn(dense)
                        sync()
                        for sample in range(args.samples):
                            sync()
                            start = time.perf_counter_ns()
                            fn(dense)
                            sync()
                            rows.append(
                                {
                                    "case": case,
                                    "candidate": name,
                                    "repeat": repeat,
                                    "sample": sample,
                                    "ms": (time.perf_counter_ns() - start) / 1e6,
                                }
                            )
    with (args.output / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "device": args.device,
                "torch": torch.__version__,
                "repeats": args.repeats,
                "samples_per_repeat": args.samples,
                "checks": checks,
                "scope": "Synthetic fixed-shape YOLO outputs, resident decode including NMS.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
