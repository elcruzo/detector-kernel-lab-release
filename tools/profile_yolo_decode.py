"""Profile saved YOLO output with explicit waits between decoder stages."""

import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    import numpy as np
    import torch
    from torchvision.ops import batched_nms, nms
    from detector_lab.yolo_decode import indexed_decode
    from detector_lab.yolo_fused import FusedCandidates

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fused-offsets", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    torch.set_num_threads(4)
    parent = json.loads((args.controls / "results.json").read_text())
    report = {
        "status": "failed",
        "timing_condition": "contended_profile",
        "clean_timing": False,
        "scope": "Saved same-engine dense output; isolated decoder stages include a wait after each stage. Profiler operations are collected separately. Neither measurement is end-to-end pipeline latency.",
        "candidate": "fused_offsets" if args.fused_offsets else "indexed",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "engine_sha256": parent["engine_sha256"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "fixtures": {},
    }
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for name in ("astronaut-1080p", "chelsea-1080p"):
            with np.load(args.controls / (name + "-controls.npz")) as data:
                dense = torch.from_numpy(data["tensorrt_dense"]).cuda()
            fused = FusedCandidates(dense) if args.fused_offsets else None
            if fused:
                fused.extract()
                fused.prepare_offsets()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    fused.extract()
                    fused.prepare_offsets()

                def decode():
                    graph.replay()
                    return fused.finish(use_offsets=True)
            else:

                def decode():
                    return indexed_decode(dense)

            expected = indexed_decode(dense)
            for _ in range(30):
                decode()
            stream.synchronize()
            keys = (
                "fused_extract_and_offsets" if fused else "float_and_class_max",
                "candidate_indices",
                "candidate_gathers" if fused else "gather_and_boxes",
                "nms",
                "output_gather",
            )
            samples = {key: [] for key in keys}

            def elapsed(key, start):
                stream.synchronize()
                samples[key].append((time.perf_counter_ns() - start) / 1e6)

            for _ in range(100):
                start = time.perf_counter_ns()
                if fused:
                    graph.replay()
                    scores, labels, boxes = fused.scores, fused.labels, fused.boxes
                else:
                    rows = dense[0].T.float()
                    scores, labels = rows[:, 4:].max(dim=1)
                elapsed(keys[0], start)
                start = time.perf_counter_ns()
                indices = torch.where(fused.mask if fused else scores >= 0.5)[0]
                elapsed(keys[1], start)
                start = time.perf_counter_ns()
                cs = scores.index_select(0, indices)
                cl = labels.index_select(0, indices)
                if fused:
                    kept_boxes = boxes.index_select(0, indices)
                    offset_boxes = fused.offset_boxes.index_select(0, indices)
                else:
                    xywh = rows[:, :4].index_select(0, indices)
                    kept_boxes = torch.cat(
                        (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2),
                        dim=1,
                    )
                elapsed(keys[2], start)
                start = time.perf_counter_ns()
                if fused and indices.numel() <= 4000:
                    selected = nms(offset_boxes, cs, 0.7)[:300]
                else:
                    selected = batched_nms(kept_boxes, cs, cl, 0.7)[:300]
                elapsed(keys[3], start)
                start = time.perf_counter_ns()
                actual = {
                    "boxes": kept_boxes[selected],
                    "scores": cs[selected],
                    "labels": cl[selected],
                }
                elapsed(keys[4], start)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profiler:
                for _ in range(20):
                    decode()
                stream.synchronize()
            operations = [
                {
                    "op": event.key,
                    "calls": event.count,
                    "self_cpu_us": event.self_cpu_time_total,
                    "self_gpu_us": getattr(event, "self_device_time_total", 0),
                }
                for event in profiler.key_averages()
            ]
            report["fixtures"][name] = {
                "candidates": indices.numel(),
                "dense_sha256": hashlib.sha256(
                    dense.cpu().numpy().tobytes()
                ).hexdigest(),
                "stages_p50_p95_p99_ms": {
                    key: np.percentile(values, [50, 95, 99]).tolist()
                    for key, values in samples.items()
                },
                "top_cpu_operations": sorted(
                    operations, key=lambda row: row["self_cpu_us"], reverse=True
                )[:25],
                "top_gpu_operations": sorted(
                    operations, key=lambda row: row["self_gpu_us"], reverse=True
                )[:25],
                "detections_exact": True,
            }
    report["status"] = "passed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
