"""Check fused CUDA intermediates against all six saved TensorRT outputs."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    import numpy as np
    import torch
    from detector_lab.yolo_decode import reference_decode
    from detector_lab.yolo_fused import FusedCandidates

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    paths = sorted(args.controls.glob("*-controls.npz"))
    expected_names = {
        "astronaut",
        "astronaut-padded",
        "astronaut-1080p",
        "chelsea",
        "chelsea-padded",
        "chelsea-1080p",
    }
    if {path.stem.removesuffix("-controls") for path in paths} != expected_names:
        raise ValueError("Require all six original fixture controls")
    parent = json.loads((args.controls / "results.json").read_text())
    root = Path(__file__).resolve().parents[1]
    report = {
        "status": "failed",
        "timing": False,
        "gpu": torch.cuda.get_device_name(),
        "engine_sha256": parent["engine_sha256"],
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in (
                "tools/check_yolo_candidates.py",
                "detector_lab/yolo_fused.py",
                "detector_lab/kernels/yolo_candidates.cu",
            )
        },
        "checks": [],
    }
    torch.set_num_threads(4)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for path in paths:
            with np.load(path) as data:
                dense_array = data["tensorrt_dense"]
                dense = torch.from_numpy(dense_array).cuda()
            if not torch.isfinite(dense).all():
                raise ValueError("Nonfinite network output")
            fused = FusedCandidates(dense)
            fused.extract()
            fused.prepare_offsets()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fused.extract()
                fused.prepare_offsets()
            graph.replay()
            rows = dense[0].T.float()
            scores, labels = rows[:, 4:].max(dim=1)
            xywh = rows[:, :4]
            boxes = torch.cat(
                (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1
            )
            if not torch.isfinite(boxes).all():
                raise ValueError("Nonfinite box arithmetic")
            mask = scores >= 0.5
            for got, want in (
                (fused.boxes, boxes),
                (fused.scores, scores),
                (fused.labels, labels),
                (fused.mask, mask),
            ):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            indices = torch.where(mask)[0]
            if indices.numel():
                kept_boxes = boxes.index_select(0, indices)
                offsets = labels.index_select(0, indices).float() * (
                    kept_boxes.max() + 1
                )
                torch.testing.assert_close(
                    fused.offset_boxes.index_select(0, indices),
                    kept_boxes + offsets[:, None],
                    rtol=0,
                    atol=0,
                )
            expected = reference_decode(dense)
            for actual in (
                fused.finish(),
                fused.finish(use_offsets=True),
                fused.finish_fused(),
            ):
                for key in expected:
                    torch.testing.assert_close(
                        actual[key], expected[key], rtol=0, atol=0
                    )
            stream.synchronize()
            report["checks"].append(
                {
                    "fixture": path.stem.removesuffix("-controls"),
                    "dense_sha256": hashlib.sha256(dense_array.tobytes()).hexdigest(),
                    "eligible_candidates": indices.numel(),
                    "candidate_values_exact": True,
                    "offset_boxes_exact": True,
                    "ordered_detections_exact": True,
                    "detections": expected["scores"].numel(),
                }
            )
    report["status"] = "passed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
