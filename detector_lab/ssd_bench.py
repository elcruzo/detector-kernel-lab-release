"""Compare SSD postprocessing and full inference with the torchvision implementation."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np

from .ssd_postprocess import vectorized_postprocess
from .torch_detector import WEIGHTS_SHA256


def hybrid_postprocess(model, heads, anchors, image_shapes):
    return vectorized_postprocess(model, heads, anchors, image_shapes, cpu_nms=True)


def strict_postprocess(model, heads, anchors, image_shapes):
    return vectorized_postprocess(model, heads, anchors, image_shapes, strict_ties=True)


def cpu_postprocess(model, heads, anchors, image_shapes):
    device = heads["cls_logits"].device
    cpu_heads = {name: tensor.cpu() for name, tensor in heads.items()}
    results = vectorized_postprocess(
        model, cpu_heads, [a.cpu() for a in anchors], image_shapes
    )
    return [
        {name: tensor.to(device) for name, tensor in result.items()}
        for result in results
    ]


def main():
    import torch
    import torchvision
    from PIL import Image, ImageOps
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=829)
    parser.add_argument("--cpu-nms", action="store_true")
    parser.add_argument("--strict-ties", action="store_true")
    parser.add_argument("--cpu-postprocess", action="store_true")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if min(args.repeats, args.samples) < 1:
        parser.error("Counts must be positive")
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        parser.error("Unexpected SSDLite weights")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None).eval()
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.to(args.device)
    original = model.postprocess_detections
    fast = MethodType(vectorized_postprocess, model)
    candidates = [("original", original), ("vectorized", fast)]
    if args.cpu_nms:
        candidates.append(("hybrid", MethodType(hybrid_postprocess, model)))
    if args.strict_ties:
        candidates.append(("strict", MethodType(strict_postprocess, model)))
    if args.cpu_postprocess:
        candidates.append(("cpu_postprocess", MethodType(cpu_postprocess, model)))
    image = Image.open(args.image).convert("RGB")
    mirror = ImageOps.mirror(image)
    rng = np.random.default_rng(57)
    arrays = [
        np.asarray(image.resize((320, 320), Image.Resampling.BILINEAR)).copy(),
        np.asarray(mirror.resize((320, 320), Image.Resampling.BILINEAR)).copy(),
        rng.integers(0, 256, (320, 320, 3), dtype=np.uint8),
    ]
    images = [
        torch.from_numpy(a).permute(2, 0, 1).float().div_(255).to(args.device)
        for a in arrays
    ]
    sync = {
        "mps": torch.mps.synchronize,
        "cuda": torch.cuda.synchronize,
        "cpu": lambda: None,
    }[args.device]
    order = random.Random(args.seed)
    report = {
        "device": args.device,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "candidates": [name for name, _ in candidates],
        "hybrid_checks": [],
        "strict_checks": [],
        "cpu_postprocess_checks": [],
        "weights_sha256": WEIGHTS_SHA256,
        "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "repeats": args.repeats,
        "samples_per_repeat": args.samples,
        "checks": [],
        "scope": "Fixed SSDLite outputs and full inference on resident 320-square images.",
    }
    rows = []
    with torch.inference_mode():
        for case, image_tensor in enumerate(images):
            transformed, _ = model.transform([image_tensor], None)
            features = list(model.backbone(transformed.tensors).values())
            heads = model.head(features)
            anchors = model.anchor_generator(transformed, features)
            expected = original(heads, anchors, transformed.image_sizes)[0]
            actual = fast(heads, anchors, transformed.image_sizes)[0]
            check = {
                "case": case,
                "count_reference": len(expected["scores"]),
                "count_vectorized": len(actual["scores"]),
            }
            same_count = len(expected["scores"]) == len(actual["scores"])
            check["labels_equal"] = same_count and bool(
                torch.equal(expected["labels"], actual["labels"])
            )
            for field in ("boxes", "scores"):
                check[field + "_max_abs"] = (
                    float((expected[field] - actual[field]).abs().max().cpu())
                    if same_count and expected[field].numel()
                    else (0.0 if same_count else None)
                )
            check["passed"] = (
                check["labels_equal"]
                and check["boxes_max_abs"] is not None
                and check["boxes_max_abs"] <= 0.001
                and check["scores_max_abs"] <= 1e-6
            )
            report["checks"].append(check)
            if not check["passed"]:
                raise ValueError(f"Vectorized comparison failed: {check}")
            for name, fn in candidates[2:]:
                result = fn(heads, anchors, transformed.image_sizes)[0]
                same_count = len(expected["scores"]) == len(result["scores"])
                hcheck = {
                    "case": case,
                    "count": len(result["scores"]),
                    "labels_equal": same_count
                    and bool(torch.equal(expected["labels"], result["labels"])),
                }
                for field in ("boxes", "scores"):
                    hcheck[field + "_max_abs"] = (
                        float((expected[field] - result[field]).abs().max().cpu())
                        if same_count and expected[field].numel()
                        else (0.0 if same_count else None)
                    )
                hcheck["passed"] = (
                    hcheck["labels_equal"]
                    and hcheck["boxes_max_abs"] is not None
                    and hcheck["boxes_max_abs"] <= 0.001
                    and hcheck["scores_max_abs"] <= 1e-6
                )
                report[name + "_checks"].append(hcheck)
                if not hcheck["passed"]:
                    raise ValueError(f"{name} comparison failed: {hcheck}")
            for boundary in ("postprocess", "complete"):

                def execute(
                    implementation,
                    boundary=boundary,
                    heads=heads,
                    anchors=anchors,
                    shapes=transformed.image_sizes,
                    image_tensor=image_tensor,
                ):
                    if boundary == "postprocess":
                        return implementation(heads, anchors, shapes)
                    model.postprocess_detections = implementation
                    return model([image_tensor])

                for repeat in range(args.repeats):
                    block_order = list(candidates)
                    order.shuffle(block_order)
                    for name, fn in block_order:
                        for _ in range(3):
                            execute(fn)
                        sync()
                        for sample in range(args.samples):
                            sync()
                            start = time.perf_counter_ns()
                            execute(fn)
                            sync()
                            rows.append(
                                {
                                    "case": case,
                                    "boundary": boundary,
                                    "candidate": name,
                                    "repeat": repeat,
                                    "sample": sample,
                                    "ms": (time.perf_counter_ns() - start) / 1e6,
                                }
                            )
            model.postprocess_detections = original
    with (args.output / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["checks"], indent=2))


if __name__ == "__main__":
    main()
