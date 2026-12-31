"""Compare YOLO precision modes against retained FP32 controls."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flex-source", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix-sweep",
        action="store_true",
        help="Test each FP32 prefix, with the remaining modules in FP16",
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["YOLO_CONFIG_DIR"] = str(args.output / "config" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(args.output / "config" / "matplotlib")
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True)
    sys.path.insert(0, str(args.flex_source.resolve() / "scripts"))
    import numpy as np
    import torch
    from yolo_common import (
        Dense,
        load_model,
        compare_dense,
        compare_detections,
        decode,
        LIMITS,
    )

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original_reduction = (
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    )
    base = Dense(load_model(args.weights)).eval()
    controls = sorted(args.controls.glob("*-controls.npz"))
    if len(controls) != 6:
        raise ValueError("Expected six retained fixture controls")

    class FloatHead(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner.float()
            for key in ("f", "i", "type", "np"):
                if hasattr(inner, key):
                    setattr(self, key, getattr(inner, key))
            for key in ("anchors", "strides", "stride"):
                value = getattr(inner, key, None)
                if isinstance(value, torch.Tensor):
                    setattr(
                        inner,
                        key,
                        value.to(
                            device=next(inner.parameters()).device, dtype=torch.float32
                        ),
                    )

        def forward(self, images):
            output = self.inner([image.float() for image in images])
            return (output[0] if isinstance(output, tuple) else output).half()

    class PrecisionLayer(torch.nn.Module):
        def __init__(self, inner, dtype):
            super().__init__()
            self.inner = inner.to(device="cuda", dtype=dtype)
            self.dtype = dtype
            for key in ("f", "i", "type", "np"):
                if hasattr(inner, key):
                    setattr(self, key, getattr(inner, key))
            for key in ("anchors", "strides", "stride"):
                value = getattr(inner, key, None)
                if isinstance(value, torch.Tensor):
                    setattr(inner, key, value.to(device="cuda", dtype=dtype))

        def forward(self, values):
            def cast(value):
                if isinstance(value, torch.Tensor):
                    return value.to(self.dtype) if value.is_floating_point() else value
                if isinstance(value, (list, tuple)):
                    return type(value)(cast(item) for item in value)
                return value

            return self.inner(cast(values))

    module_count = len(base.model.model)
    configurations = (
        [(f"fp32_prefix_{n}", n) for n in range(module_count + 1)]
        if args.prefix_sweep
        else [
            (name, None)
            for name in (
                "fp16_default",
                "fp16_no_reduced",
                "fp16_backbone_fp32_head",
                "fp32_with_fp16_io",
            )
        ]
    )

    report = {
        "status": "running",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "limits": LIMITS,
        "modes": {},
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prefix_module_count": module_count,
        "scope": "CUDA model precision diagnostics on saved oracle inputs. No timing or dataset accuracy claim.",
    }
    try:
        with torch.inference_mode():
            for mode, prefix in configurations:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                    mode == "fp16_default"
                )
                model = copy.deepcopy(base).eval()
                if prefix is not None:
                    for index, layer in enumerate(model.model.model):
                        model.model.model[index] = PrecisionLayer(
                            layer, torch.float32 if index < prefix else torch.float16
                        )
                else:
                    model.cuda()
                    if mode != "fp32_with_fp16_io":
                        model.half()
                if mode == "fp16_backbone_fp32_head":
                    head = copy.deepcopy(base.model.model[-1]).cuda().eval()
                    model.model.model[-1] = FloatHead(head)
                checks = []
                report["modes"][mode] = checks
                for path in controls:
                    with np.load(path) as data:
                        image = torch.from_numpy(data["tensor"]).cuda()
                        expected = torch.from_numpy(data["fp32_dense"]).cuda()
                        actual = model(
                            image.float() if mode == "fp32_with_fp16_io" else image
                        ).half()
                        row = {"fixture": path.stem.removesuffix("-controls")}
                        for key, check in [
                            (
                                "dense",
                                lambda: compare_dense(
                                    expected, actual, cross_engine=True
                                ),
                            ),
                            (
                                "detections",
                                lambda: compare_detections(
                                    decode(expected), decode(actual)
                                ),
                            ),
                        ]:
                            try:
                                row[key] = {"passed": True, "result": check()}
                            except AssertionError as exc:
                                row[key] = {"passed": False, "error": str(exc)}
                        row["score_max_abs_error"] = float(
                            (expected[:, 4:].float() - actual[:, 4:].float())
                            .abs()
                            .max()
                        )
                        if row["fixture"] == "astronaut":
                            row["person_proposal_8229"] = float(actual[0, 4, 8229])
                        downloaded = actual.cpu().numpy()
                        row["dense_sha256"] = hashlib.sha256(
                            downloaded.tobytes()
                        ).hexdigest()
                        if not args.prefix_sweep:
                            np.savez_compressed(
                                args.output / (mode + "-" + row["fixture"] + ".npz"),
                                dense=downloaded,
                            )
                        if prefix == 0:
                            torch.testing.assert_close(
                                actual,
                                torch.from_numpy(data["fp16_dense"]).cuda(),
                                rtol=0,
                                atol=0,
                            )
                        checks.append(row)
                        print(
                            mode,
                            row["fixture"],
                            "dense",
                            row["dense"]["passed"],
                            "detections",
                            row["detections"]["passed"],
                            flush=True,
                        )
                del model
                torch.cuda.synchronize()
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = repr(exc)
        raise
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
            original_reduction
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
