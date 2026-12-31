"""Run YOLO validation with an FP32 first module and FP16 I/O."""

import copy
import hashlib
import json
import os
from pathlib import Path
import sys


def main():

    if len(sys.argv) < 3 or sys.argv[1] != "--flex-source":
        raise SystemExit(
            "Usage: yolo_first_fp32 --flex-source PATH --output PATH [YOLO runner options]"
        )
    flex_source = Path(sys.argv[2]).resolve()
    arguments = sys.argv[3:]
    if "--output" not in arguments:
        raise SystemExit("--output is required")
    output_index = arguments.index("--output") + 1
    if output_index >= len(arguments):
        raise SystemExit("--output requires a path")
    output = Path(arguments[output_index]).resolve()
    if output.exists():
        raise SystemExit("Use a fresh output directory; existing reports are preserved")
    config = output.parent / (output.name + "-config")
    for key, suffix in [
        ("YOLO_CONFIG_DIR", "ultralytics"),
        ("MPLCONFIGDIR", "matplotlib"),
    ]:
        path = config / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    sys.path.insert(0, str(flex_source / "scripts"))
    import torch
    import yolo_gpu

    class FirstFP32(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner.float()
            for key in ("f", "i", "type", "np"):
                if hasattr(inner, key):
                    setattr(self, key, getattr(inner, key))

        def forward(self, image):
            return self.inner(image.float()).half()

    class MixedDense(yolo_gpu.Dense):
        def half(self):

            first = copy.deepcopy(self.model.model[0]).float()
            super().half()
            self.model.model[0] = FirstFP32(first)
            return self

    yolo_gpu.Dense = MixedDense
    sys.argv = ["yolo_gpu.py", *arguments]
    os.chdir(flex_source)
    try:
        yolo_gpu.main()
    finally:
        report_path = output / "results.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            sources = {}
            for name, value in report.get("sources", {}).items():
                path = Path(name)
                if path.is_absolute():
                    path = (
                        path.relative_to(flex_source)
                        if path.is_relative_to(flex_source)
                        else Path(path.name)
                    )
                sources[str(path)] = value
            report["sources"] = sources
            report["model_precision"] = (
                "FP32 first convolution/activation with original FP32 weights; all later modules FP16; FP16 input and output"
            )
            report["precision_wrapper_sha256"] = hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest()
            report["scope"] = (
                "Resident single-frame mixed-precision TensorRT network with FP16 I/O and TorchVision CUDA NMS; synchronous fresh outputs"
            )
            report["validation_changes"] = (
                "Model precision only. Original numerical limits, fixtures, candidates and comparison functions unchanged."
            )
            report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
