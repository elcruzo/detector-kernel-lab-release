"""Measure Metal submission strategies with resident, reusable frame slots."""

import argparse
import csv
import ctypes
import json
import random
import time
from pathlib import Path

import numpy as np

from .backends import Metal
from .geometry import Geometry, reference


class Schedule:
    def __init__(
        self, geometry, dtype="float16", slots=4, seed=45, native_library=None
    ):
        self.geometry = geometry
        self.dtype = np.dtype(dtype)
        rng = np.random.default_rng(seed)
        self.frames = [
            rng.integers(0, 256, (geometry.ih, geometry.iw, 3), dtype=np.uint8)
            for _ in range(slots)
        ]
        self.backend = Metal(self.frames[0], geometry, dtype)
        b = self.backend
        self.slots = [(b.buffers[0], b.buffers[1])]
        for frame in self.frames[1:]:
            output = b.device.newBufferWithLength_options_(
                b.nbytes, b.m.MTLResourceStorageModeShared
            )
            if output is None:
                raise RuntimeError("Metal output allocation failed")
            self.slots.append((b._upload(frame.tobytes()), output))
        self.expected = [reference(frame, geometry, dtype) for frame in self.frames]
        self.native = None
        if native_library:
            import objc

            self.native = ctypes.CDLL(str(native_library.resolve()))
            self.native.submit_frames.argtypes = (
                [ctypes.c_void_p] * 5
                + [ctypes.c_int] * 6
                + [ctypes.POINTER(ctypes.c_double)]
            )
            self.native.submit_frames.restype = ctypes.c_int
            ptr = objc.pyobjc_id
            array = ctypes.c_void_p * len(self.slots)
            self.inputs = array(*(ptr(src) for src, _ in self.slots))
            self.outputs = array(*(ptr(dst) for _, dst in self.slots))
            self.shared = (ctypes.c_void_p * 3)(*(ptr(obj) for obj in b.buffers[2:]))
            self.queue_ptr = ptr(b.queue)
            self.pipeline_ptrs = {name: ptr(p) for name, p in b.pipelines.items()}

    def encode(self, encoder, index, variant, group, bind_shared=True):
        b, g = self.backend, self.geometry
        if bind_shared:
            encoder.setComputePipelineState_(b.pipelines[variant])
            for i, buffer in enumerate(b.buffers[2:], start=2):
                encoder.setBuffer_offset_atIndex_(buffer, 0, i)
        src, dst = self.slots[index % len(self.slots)]
        for i, buffer in enumerate((src, dst)):
            encoder.setBuffer_offset_atIndex_(buffer, 0, i)
        encoder.dispatchThreads_threadsPerThreadgroup_(
            b.m.MTLSizeMake(g.ow, g.oh, 1), b.m.MTLSizeMake(32, group // 32, 1)
        )

    def run(self, mode, count, variant, group=128):
        if not self.geometry.supports(variant) or not variant.endswith("_grid"):
            raise ValueError("Expected a supported grid variant")
        if mode.startswith("native_"):
            if not self.native:
                raise ValueError("Native helper is not loaded")
            native_mode = {"native_serial": 0, "native_queued": 1, "native_batch": 2}[
                mode
            ]
            gpu = ctypes.c_double()
            start = time.perf_counter_ns()
            status = self.native.submit_frames(
                self.queue_ptr,
                self.pipeline_ptrs[variant],
                self.inputs,
                self.outputs,
                self.shared,
                len(self.slots),
                count,
                self.geometry.ow,
                self.geometry.oh,
                group,
                native_mode,
                ctypes.byref(gpu),
            )
            wall = (time.perf_counter_ns() - start) / 1e6
            if status:
                raise RuntimeError(f"Native submission failed with status {status}")
            return wall, gpu.value
        if mode not in ("serial", "queued", "batch") or count < 1:
            raise ValueError("Invalid schedule")
        if group < 32 or group % 32:
            raise ValueError("Group size must be a multiple of 32")
        b = self.backend
        if group > b.pipelines[variant].maxTotalThreadsPerThreadgroup():
            raise ValueError("Threadgroup exceeds pipeline limit")
        commands = []
        start = time.perf_counter_ns()
        if mode == "batch":
            command = b.queue.commandBuffer()
            encoder = command.computeCommandEncoder()
            for i in range(count):
                self.encode(encoder, i, variant, group, bind_shared=i == 0)
            encoder.endEncoding()
            command.commit()
            commands.append(command)
        else:
            for i in range(count):
                command = b.queue.commandBuffer()
                encoder = command.computeCommandEncoder()
                self.encode(encoder, i, variant, group)
                encoder.endEncoding()
                command.commit()
                commands.append(command)
                if mode == "serial":
                    command.waitUntilCompleted()
        commands[-1].waitUntilCompleted()
        wall = (time.perf_counter_ns() - start) / 1e6
        if any(c.status() == b.m.MTLCommandBufferStatusError for c in commands):
            raise RuntimeError("Metal command buffer failed")
        gpu_span = (commands[-1].GPUEndTime() - commands[0].GPUStartTime()) * 1000
        if gpu_span <= 0:
            raise RuntimeError("Metal timestamps unavailable")
        return wall, gpu_span

    def validate(self, count):
        for index in range(min(count, len(self.slots))):
            data = self.slots[index][1].contents().as_buffer(self.backend.nbytes)
            actual = np.frombuffer(data, dtype=self.dtype).reshape(
                self.expected[index].shape
            )
            error = np.max(
                np.abs(
                    actual.astype(np.float32) - self.expected[index].astype(np.float32)
                )
            )
            if error > (0.0005 if self.dtype == np.float16 else 0.0002):
                raise ValueError(f"Incorrect output in slot {index}: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--native-library", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.samples) < 1:
        parser.error("Counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    rows = []
    for case, g, variant in (
        ("hd", Geometry.make(1080, 1920, 640, 640), "aligned_grid"),
        ("4k", Geometry.make(2160, 3840, 640, 640), "table_grid"),
    ):
        schedule = Schedule(g, native_library=args.native_library)
        modes = ["serial", "queued", "batch"]
        if args.native_library:
            modes += ["native_serial", "native_queued", "native_batch"]
        configs = [(mode, n) for mode in modes for n in (1, 8, 32, 128)]
        for repeat in range(args.repeats):
            rng.shuffle(configs)
            for mode, count in configs:
                schedule.run(mode, count, variant)
                schedule.validate(count)
                for sample in range(args.samples):
                    wall, gpu = schedule.run(mode, count, variant)
                    rows.append(
                        {
                            "case": case,
                            "variant": variant,
                            "mode": mode,
                            "count": count,
                            "repeat": repeat,
                            "sample": sample,
                            "wall_ms": wall,
                            "gpu_span_ms": gpu,
                        }
                    )
                schedule.validate(count)
        del schedule
    with (args.output / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "device": "Metal",
                "slots": 4,
                "group": 128,
                "modes": modes,
                "counts": [1, 8, 32, 128],
                "cases": ["hd", "4k"],
                "repeats": args.repeats,
                "samples_per_repeat": args.samples,
                "scope": "Resident frames, no inference. GPU span includes gaps between command buffers.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
