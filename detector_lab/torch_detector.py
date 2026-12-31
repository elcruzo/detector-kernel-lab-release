"""Measure preprocessing through a real SSDLite detector on Apple MPS."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from .backends import Metal
from .geometry import Geometry

WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def main():
    import torch
    import torch.nn.functional as F
    import torchvision
    from PIL import Image
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("Apple MPS is required")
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
    model.to("mps")
    image = Image.open(args.image).convert("RGB")
    rng = random.Random(730)
    report = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "repeats": args.repeats,
        "samples_per_repeat": args.samples,
        "weights_sha256": WEIGHTS_SHA256,
        "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "scope": "Square images, SSDLite on MPS. Metal output crosses a shared CPU view and copies to MPS.",
        "cases": [],
    }
    rows = []
    with torch.inference_mode():
        for size in (960, 1280, 1023):
            rgb = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
            frame = np.ascontiguousarray(rgb[..., ::-1])
            resident = torch.from_numpy(frame).to("mps")
            g = Geometry.make(size, size, 320, 320)
            metal = Metal(frame, g, "float32")
            view = metal.buffers[1].contents().as_buffer(metal.nbytes)
            shared = torch.frombuffer(view, dtype=torch.float32).reshape(1, 3, 320, 320)
            variant = (
                "aligned_grid" if g.aligned else "even_grid" if g.even else "table_grid"
            )

            def resize(resident=resident):
                x = resident.permute(2, 0, 1)[None].float()
                return (
                    F.interpolate(
                        x, size=(320, 320), mode="bilinear", align_corners=False
                    )
                    .flip(1)
                    .mul_(1 / 255)
                    .contiguous()
                )

            def specialized(resident=resident, g=g):
                if g.aligned:
                    step = g.iw // g.rw
                    x = resident[step // 2 :: step, step // 2 :: step].flip(-1).float()
                elif g.even:
                    step = g.iw // g.rw
                    a = step // 2 - 1
                    x = (
                        resident[a::step, a::step].float()
                        + resident[a::step, a + 1 :: step].float()
                        + resident[a + 1 :: step, a::step].float()
                        + resident[a + 1 :: step, a + 1 :: step].float()
                    ) * 0.25
                    x = x.flip(-1)
                else:
                    return resize()
                return x.permute(2, 0, 1)[None].mul_(1 / 255).contiguous()

            def metal_path(name, metal=metal, shared=shared):
                metal.run(name, 128)
                return shared.to("mps")

            candidates = {
                "torch_resize": resize,
                "torch_specialized": specialized,
                "metal_direct": lambda: metal_path("direct"),
                "metal_specialized": lambda variant=variant, metal_path=metal_path: (
                    metal_path(variant)
                ),
            }
            baseline = resize()
            baseline_prediction = model([baseline[0]])[0]
            checks = {}
            for name, fn in candidates.items():
                tensor = fn()
                error = float((tensor - baseline).abs().max().cpu())
                prediction = model([tensor[0]])[0]
                labels = prediction["labels"][:20].cpu()
                ref_labels = baseline_prediction["labels"][:20].cpu()
                same = bool(torch.equal(labels, ref_labels))
                score_error = float(
                    (
                        prediction["scores"][:20].cpu()
                        - baseline_prediction["scores"][:20].cpu()
                    )
                    .abs()
                    .max()
                )
                box_error = float(
                    (
                        prediction["boxes"][:20].cpu()
                        - baseline_prediction["boxes"][:20].cpu()
                    )
                    .abs()
                    .max()
                )
                checks[name] = {
                    "tensor_max_abs": error,
                    "top20_labels_equal": same,
                    "top20_score_max_abs": score_error,
                    "top20_box_max_abs": box_error,
                    "passed": error <= 0.0002
                    and same
                    and score_error <= 0.001
                    and box_error <= 0.1,
                }
                if not checks[name]["passed"]:
                    raise ValueError(
                        f"Preprocessing comparison failed for {size} {name}: {checks[name]}"
                    )
            torch.mps.synchronize()
            for repeat in range(args.repeats):
                order = list(candidates)
                rng.shuffle(order)
                for name in order:
                    fn = candidates[name]
                    for _ in range(3):
                        model([fn()[0]])
                    torch.mps.synchronize()
                    for boundary in ("preprocess", "complete"):
                        for sample in range(args.samples):
                            torch.mps.synchronize()
                            start = time.perf_counter_ns()
                            tensor = fn()
                            if boundary == "complete":
                                prediction = model([tensor[0]])
                            torch.mps.synchronize()
                            ms = (time.perf_counter_ns() - start) / 1e6
                            rows.append(
                                {
                                    "size": size,
                                    "candidate": name,
                                    "boundary": boundary,
                                    "repeat": repeat,
                                    "sample": sample,
                                    "ms": ms,
                                }
                            )
            report["cases"].append(
                {"size": size, "metal_variant": variant, "checks": checks}
            )
            print(size, checks, flush=True)
    with (args.output / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
