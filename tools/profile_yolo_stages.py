"""Profile isolated captured stages and the complete resident YOLO path."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flex-source", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fused-finish", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    sys.path.insert(0, str(args.flex_source.resolve() / "scripts"))
    import cupy as cp
    import numpy as np
    import torch
    from cpg.cuda import _kernel, _launch_metadata
    from cpg.reference import numpy_reference
    from detector_lab.yolo_fused import FusedCandidates
    from yolo_common import cases, pipeline, decode
    from yolo_gpu import Consumer

    torch.set_num_threads(4)
    pipe = pipeline()
    consumer = Consumer(args.engine)
    stream = torch.cuda.Stream()
    report = {
        "status": "failed",
        "candidate": "fused_finish" if args.fused_finish else "fused_offsets",
        "timing_condition": "contended_profile",
        "clean_timing": False,
        "scope": "Isolated captures for preprocessing, TensorRT and candidate extraction, isolated dynamic finish, and complete graph plus finish. Each sample includes a final wait; CUDA event spans may contain host submission gaps. Stage medians are not additive.",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "fixtures": {},
    }
    with (
        torch.inference_mode(),
        torch.cuda.stream(stream),
        cp.cuda.ExternalStream(
            stream.cuda_stream, device_id=torch.cuda.current_device()
        ),
    ):
        for name, rgb, _, _ in cases():
            if not name.endswith("1080p"):
                continue
            host = np.ascontiguousarray(rgb[..., ::-1])
            frame = cp.asarray(host)
            expected_tensor, _ = numpy_reference(pipe, host)
            shape, dtype, count, constants = _launch_metadata(pipe, frame.shape)
            tensor = cp.empty(shape, dtype=dtype)
            head = torch.empty((1, 84, 8400), device="cuda", dtype=consumer.dtype)
            contexts = [consumer.engine.create_execution_context() for _ in range(2)]
            for context in contexts:
                if (
                    context is None
                    or not context.set_tensor_address("image", tensor.data.ptr)
                    or not context.set_tensor_address("predictions", head.data_ptr())
                ):
                    raise RuntimeError("TensorRT binding failed")
            fused = FusedCandidates(head)
            kernel = _kernel(dtype)
            launch_args = (
                frame,
                tensor,
                *(np.int64(stride) for stride in frame.strides),
                *constants,
            )

            def preprocess():
                kernel(((count + 255) // 256,), (256,), launch_args)

            def enqueue(context):
                if not context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("TensorRT enqueue failed")

            for _ in range(3):
                preprocess()
                for context in contexts:
                    enqueue(context)
                fused.extract()
                fused.prepare_offsets()
            stream.synchronize()
            prep_graph, network_graph, extract_graph, whole_graph = [
                torch.cuda.CUDAGraph() for _ in range(4)
            ]
            with torch.cuda.graph(prep_graph, stream=stream):
                preprocess()
            with torch.cuda.graph(network_graph, stream=stream):
                enqueue(contexts[0])
            with torch.cuda.graph(extract_graph, stream=stream):
                fused.extract()
                fused.prepare_offsets()
            with torch.cuda.graph(whole_graph, stream=stream):
                preprocess()
                enqueue(contexts[1])
                fused.extract()
                fused.prepare_offsets()
            reference_head = consumer(pipe(frame))
            reference = decode(reference_head)
            whole_graph.replay()
            actual = (
                fused.finish_fused()
                if args.fused_finish
                else fused.finish(use_offsets=True)
            )
            stream.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(tensor), expected_tensor)
            torch.testing.assert_close(head, reference_head, rtol=0, atol=0)
            for field in reference:
                torch.testing.assert_close(
                    actual[field], reference[field], rtol=0, atol=0
                )

            def finish():
                return (
                    fused.finish_fused()
                    if args.fused_finish
                    else fused.finish(use_offsets=True)
                )

            def complete():
                whole_graph.replay()
                return finish()

            runners = {
                "preprocess_graph": prep_graph.replay,
                "network_graph": network_graph.replay,
                "candidate_graph": extract_graph.replay,
                "dynamic_finish": finish,
                "complete": complete,
            }
            results = {}
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for candidate, run in runners.items():
                for _ in range(30):
                    run()
                stream.synchronize()
                rows = []
                for _ in range(200):
                    start = time.perf_counter_ns()
                    events[0].record()
                    run()
                    events[1].record()
                    stream.synchronize()
                    rows.append(
                        (
                            (time.perf_counter_ns() - start) / 1e6,
                            events[0].elapsed_time(events[1]),
                        )
                    )
                values = np.asarray(rows)
                results[candidate] = {
                    "samples": len(rows),
                    "host_p50_p95_p99_ms": np.percentile(
                        values[:, 0], [50, 95, 99]
                    ).tolist(),
                    "gpu_span_p50_p95_p99_ms": np.percentile(
                        values[:, 1], [50, 95, 99]
                    ).tolist(),
                }
            report["fixtures"][name] = {
                "detections_exact": True,
                "dense_exact": True,
                "preprocessing_exact": True,
                "stages": results,
            }
    report["status"] = "passed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
