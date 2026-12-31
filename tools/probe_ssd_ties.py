"""Probe candidate ordering with quantized and tied SSD scores on CPU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


def main():
    import torch
    from torchvision.models.detection.ssd import SSD

    from detector_lab.ssd_postprocess import vectorized_postprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(91)
    model = SimpleNamespace(
        box_coder=SimpleNamespace(decode_single=lambda boxes, anchors: boxes),
        topk_candidates=5,
        score_thresh=0.1,
        nms_thresh=0.5,
        detections_per_img=12,
    )
    mismatches = strict_mismatches = 0
    for _ in range(args.cases):
        boxes = torch.rand(1, 20, 4)
        boxes[..., 2:] += boxes[..., :2]
        heads = {
            "bbox_regression": boxes,
            "cls_logits": torch.randint(0, 4, (1, 20, 6)).float(),
        }
        anchors, shapes = [torch.zeros(20, 4)], [(2, 2)]
        a = SSD.postprocess_detections(model, heads, anchors, shapes)[0]
        b = vectorized_postprocess(model, heads, anchors, shapes)[0]
        if any(
            not torch.equal(a[key], b[key]) for key in ("boxes", "scores", "labels")
        ):
            mismatches += 1
        strict = vectorized_postprocess(
            model, heads, anchors, shapes, strict_ties=True
        )[0]
        if any(
            not torch.equal(a[key], strict[key])
            for key in ("boxes", "scores", "labels")
        ):
            strict_mismatches += 1
    args.output.write_text(
        json.dumps(
            {
                "cases": args.cases,
                "mismatches": mismatches,
                "strict_mismatches": strict_mismatches,
                "scope": "Quantized logits with frequent ties. Exact ordered output comparison.",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"{mismatches}/{args.cases} ordered outputs differed, {strict_mismatches} with fallback"
    )


if __name__ == "__main__":
    main()
