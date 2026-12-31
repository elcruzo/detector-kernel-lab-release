"""Check saved FP32 model outputs directly against TensorRT outputs on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flex-source", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    sys.path.insert(0, str(args.flex_source.resolve() / "scripts"))
    import numpy as np
    import torch
    from yolo_common import compare_dense, compare_detections, decode, LIMITS

    torch.set_num_threads(4)
    paths = sorted(args.controls.glob("*-controls.npz"))
    expected = {
        "astronaut",
        "astronaut-padded",
        "chelsea",
        "chelsea-padded",
        "astronaut-1080p",
        "chelsea-1080p",
    }
    if {p.stem.removesuffix("-controls") for p in paths} != expected:
        raise ValueError("Require all six original fixture controls")
    parent = json.loads((args.controls / "results.json").read_text())
    report = {
        "status": "passed",
        "limits": LIMITS,
        "cases": [],
        "engine_sha256": parent["engine_sha256"],
        "model_precision": parent.get("model_precision", "Original all-FP16 model"),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Direct FP32 PyTorch versus TensorRT on retained oracle inputs. Original dense and detection tolerances. CPU analysis, no timing.",
    }
    for path in paths:
        with np.load(path) as data:
            reference = torch.from_numpy(data["fp32_dense"])
            actual = torch.from_numpy(data["tensorrt_dense"])
            row = {
                "fixture": path.stem.removesuffix("-controls"),
                "input_tensor_sha256": hashlib.sha256(
                    data["tensor"].tobytes()
                ).hexdigest(),
                "score_max_abs_error": float(
                    (reference[:, 4:].float() - actual[:, 4:].float()).abs().max()
                ),
            }
            for name, check in [
                ("dense", lambda: compare_dense(reference, actual, cross_engine=True)),
                (
                    "detections",
                    lambda: compare_detections(decode(reference), decode(actual)),
                ),
            ]:
                try:
                    row[name] = {"passed": True, "result": check()}
                except AssertionError as exc:
                    row[name] = {"passed": False, "error": str(exc)}
                    report["status"] = "failed"
            report["cases"].append(row)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
