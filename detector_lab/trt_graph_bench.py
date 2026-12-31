"""Compare serial, queued and captured YOLO inference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flex-source", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--timing-condition",
        choices=("not_recorded", "contended_full"),
        default="not_recorded",
    )
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    if min(args.blocks, args.samples) < 1:
        parser.error("Counts must be positive")
    sys.path.insert(0, str(args.flex_source.resolve() / "scripts"))
    import cupy as cp
    import numpy as np
    import torch
    from cpg.cuda import _kernel, _launch_metadata
    from cpg.reference import numpy_reference
    from yolo_common import cases, pipeline, decode, detection_record
    from yolo_gpu import Consumer
    from .yolo_decode import indexed_decode, selective_decode
    from .yolo_fused import FusedCandidates

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    report = {
        "status": "failed",
        "checks": [],
        "blocks": args.blocks,
        "samples": args.samples,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cupy": cp.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fused_source_sha256": {
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in ("yolo_fused.py", "kernels/yolo_candidates.cu")
        },
        "decode_sha256": hashlib.sha256(
            Path(__file__).with_name("yolo_decode.py").read_bytes()
        ).hexdigest(),
        "timing_condition": args.timing_condition,
        "clean_timing": False if args.timing_condition == "contended_full" else None,
        "flex_revision": subprocess.check_output(
            ["git", "-C", str(args.flex_source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "scope": "Serial resident inputs; preprocessing, network, CUDA NMS and final wait. No camera upload or concurrent consumers.",
        "candidates": {
            "public": "Synchronous CPG and original TensorRT Consumer; fresh output allocations",
            "fixed_serial": "Same raw CPG kernel, fixed buffers, wait after preprocessing and network",
            "fixed_queued": "Same fixed buffers and kernels with only final wait",
            "graph": "Capture preprocessing and TensorRT; original decode outside graph",
            "graph_selective": "Same capture with selective FP16 decode outside graph",
            "graph_indexed": "Same capture with one candidate-index calculation outside graph",
            "graph_fused": "Original capture plus fused CUDA candidate extraction; original NMS",
            "graph_fused_capture": "Capture preprocessing, TensorRT and fused candidate extraction; original NMS",
            "graph_fused_offsets": "Capture preprocessing, TensorRT, candidate extraction and class offsets; original torchvision NMS kernel",
            "graph_fused_finish": "Same offset capture, original torchvision NMS and one final CUDA gather",
        },
    }
    rows = []
    try:
        pipe = pipeline()
        consumer = Consumer(args.engine)
        stream = torch.cuda.Stream()
        order = random.Random(1975)

        with (
            torch.inference_mode(),
            torch.cuda.stream(stream),
            cp.cuda.ExternalStream(
                stream.cuda_stream, device_id=torch.cuda.current_device()
            ),
        ):
            for name, rgb, expectation, provenance in cases():
                host = np.ascontiguousarray(rgb[..., ::-1])
                frame = cp.asarray(host)
                expected, geometry = numpy_reference(pipe, host)
                shape, dtype, count, constants = _launch_metadata(pipe, frame.shape)
                tensor = cp.empty(shape, dtype=dtype)
                head = torch.empty((1, 84, 8400), device="cuda", dtype=consumer.dtype)
                fixed_context = consumer.engine.create_execution_context()
                graph_context = consumer.engine.create_execution_context()
                fused_context = consumer.engine.create_execution_context()
                offset_context = consumer.engine.create_execution_context()
                fused = FusedCandidates(head)
                for context in (
                    fixed_context,
                    graph_context,
                    fused_context,
                    offset_context,
                ):
                    if context is None:
                        raise RuntimeError("Execution context creation failed")
                    if not context.set_tensor_address("image", tensor.data.ptr):
                        raise RuntimeError("Input binding failed")
                    if not context.set_tensor_address("predictions", head.data_ptr()):
                        raise RuntimeError("Output binding failed")
                kernel = _kernel(dtype)
                launch_args = (
                    frame,
                    tensor,
                    *(np.int64(s) for s in frame.strides),
                    *constants,
                )

                def preprocess():
                    kernel(((count + 255) // 256,), (256,), launch_args)

                def enqueue(context):
                    if not context.execute_async_v3(stream.cuda_stream):
                        raise RuntimeError("TensorRT enqueue failed")

                for _ in range(3):
                    preprocess()
                    enqueue(fixed_context)
                    enqueue(graph_context)
                    enqueue(fused_context)
                    enqueue(offset_context)
                    fused.extract()
                    fused.prepare_offsets()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    preprocess()
                    enqueue(graph_context)
                fused_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fused_graph, stream=stream):
                    preprocess()
                    enqueue(fused_context)
                    fused.extract()
                offset_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(offset_graph, stream=stream):
                    preprocess()
                    enqueue(offset_context)
                    fused.extract()
                    fused.prepare_offsets()
                graph.replay()
                stream.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(tensor), expected)
                captured_head = head.clone()
                reference_head = consumer(pipe(frame))
                torch.testing.assert_close(
                    captured_head, reference_head, rtol=0, atol=0
                )
                fused_graph.replay()
                stream.synchronize()
                torch.testing.assert_close(head, reference_head, rtol=0, atol=0)
                np.testing.assert_array_equal(cp.asnumpy(tensor), expected)
                offset_graph.replay()
                stream.synchronize()
                torch.testing.assert_close(head, reference_head, rtol=0, atol=0)
                np.testing.assert_array_equal(cp.asnumpy(tensor), expected)
                reference = decode(reference_head)
                detection_record(reference, geometry, expectation)

                def fixed(serial=False, captured=False, selective=False):
                    if captured:
                        graph.replay()
                    else:
                        preprocess()
                        if serial:
                            stream.synchronize()
                        enqueue(fixed_context)
                        if serial:
                            stream.synchronize()
                    return selective_decode(head) if selective else decode(head)

                def public():
                    return decode(consumer(pipe(frame)))

                runners = {
                    "public": public,
                    "fixed_serial": lambda: fixed(serial=True),
                    "fixed_queued": lambda: fixed(),
                    "graph": lambda: fixed(captured=True),
                    "graph_selective": lambda: fixed(captured=True, selective=True),
                    "graph_indexed": lambda: (graph.replay(), indexed_decode(head))[1],
                    "graph_fused": lambda: (graph.replay(), fused.decode())[1],
                    "graph_fused_capture": lambda: (
                        fused_graph.replay(),
                        fused.finish(),
                    )[1],
                    "graph_fused_offsets": lambda: (
                        offset_graph.replay(),
                        fused.finish(use_offsets=True),
                    )[1],
                    "graph_fused_finish": lambda: (
                        offset_graph.replay(),
                        fused.finish_fused(),
                    )[1],
                }

                def run(candidate):
                    return runners[candidate]()

                for candidate in runners:
                    actual = run(candidate)
                    stream.synchronize()
                    for field in reference:
                        torch.testing.assert_close(
                            actual[field], reference[field], rtol=0, atol=0
                        )

                cp.copyto(frame, cp.asarray(host[::-1].copy()))
                changed_expected, _ = numpy_reference(pipe, host[::-1].copy())
                graph.replay()
                stream.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(tensor), changed_expected)
                changed_head = head.clone()
                changed_reference = consumer(pipe(frame))
                torch.testing.assert_close(
                    changed_head, changed_reference, rtol=0, atol=0
                )
                fused_graph.replay()
                stream.synchronize()
                torch.testing.assert_close(head, changed_reference, rtol=0, atol=0)
                changed_actual = fused.finish()
                changed_detections = decode(changed_reference)
                stream.synchronize()
                for field in changed_detections:
                    torch.testing.assert_close(
                        changed_actual[field], changed_detections[field], rtol=0, atol=0
                    )
                offset_graph.replay()
                stream.synchronize()
                torch.testing.assert_close(head, changed_reference, rtol=0, atol=0)
                offset_actual = fused.finish(use_offsets=True)
                stream.synchronize()
                for field in changed_detections:
                    torch.testing.assert_close(
                        offset_actual[field], changed_detections[field], rtol=0, atol=0
                    )
                final_actual = fused.finish_fused()
                stream.synchronize()
                for field in changed_detections:
                    torch.testing.assert_close(
                        final_actual[field], changed_detections[field], rtol=0, atol=0
                    )
                cp.copyto(frame, cp.asarray(host))
                stream.synchronize()
                report["checks"].append(
                    {
                        "fixture": name,
                        "input_sha256": hashlib.sha256(host.tobytes()).hexdigest(),
                        "all_candidates_exact": True,
                        "updated_input_exact": True,
                        "detections": len(reference["scores"]),
                    }
                )
                print("validated", name, flush=True)
                if args.validate_only or not name.endswith("1080p"):
                    continue
                events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                for block in range(args.blocks):
                    candidates = list(runners)
                    order.shuffle(candidates)
                    for candidate in candidates:
                        for _ in range(30):
                            run(candidate)
                        stream.synchronize()
                        for sample in range(args.samples):
                            start = time.perf_counter_ns()
                            events[0].record()
                            actual = run(candidate)
                            events[1].record()
                            stream.synchronize()
                            host_ms = (time.perf_counter_ns() - start) / 1e6
                            rows.append(
                                {
                                    "fixture": name,
                                    "candidate": candidate,
                                    "block": block,
                                    "sample": sample,
                                    "host_ms": host_ms,
                                    "gpu_span_ms": events[0].elapsed_time(events[1]),
                                }
                            )
                    print("timed", name, block, flush=True)
        report["status"] = "passed"
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if rows:
            with (args.output / "samples.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
