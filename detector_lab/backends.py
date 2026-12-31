"""GPU backends with resident input and output buffers."""

import time

import numpy as np

from .geometry import axis
from .source import VARIANTS, source


class Metal:
    name = "metal"

    def __init__(self, frame, geometry, dtype):
        import Metal as m

        self.m = m
        self.device = m.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("No Metal device")
        self.queue = self.device.newCommandQueue()
        options = m.MTLCompileOptions.alloc().init()
        options.setFastMathEnabled_(False)
        library, error = self.device.newLibraryWithSource_options_error_(
            source("metal", dtype), options, None
        )
        if library is None:
            raise RuntimeError(str(error))
        self.pipelines = {}
        for name in VARIANTS:
            function = library.newFunctionWithName_(name)
            if function is None:
                raise RuntimeError("Missing Metal function " + name)
            pipeline, error = self.device.newComputePipelineStateWithFunction_error_(
                function, None
            )
            if pipeline is None:
                raise RuntimeError(str(error))
            self.pipelines[name] = pipeline
        self.geometry = geometry
        self.dtype = np.dtype(dtype)
        self.nbytes = 3 * geometry.oh * geometry.ow * self.dtype.itemsize
        self.buffers = [
            self._upload(frame.tobytes()),
            self.device.newBufferWithLength_options_(
                self.nbytes, m.MTLResourceStorageModeShared
            ),
            self._upload(axis(geometry.iw, geometry.rw).tobytes()),
            self._upload(axis(geometry.ih, geometry.rh).tobytes()),
            self._upload(geometry.packed()),
        ]
        if any(buffer is None for buffer in self.buffers):
            raise RuntimeError("Metal buffer allocation failed")

    def _upload(self, data):
        return self.device.newBufferWithBytes_length_options_(
            data, len(data), self.m.MTLResourceStorageModeShared
        )

    def run(self, variant, group):
        m = self.m
        pipeline = self.pipelines[variant]
        if group > pipeline.maxTotalThreadsPerThreadgroup():
            raise ValueError("Threadgroup exceeds pipeline limit")
        if not self.geometry.supports(variant):
            raise ValueError("Kernel does not support this resize ratio")
        n = (
            self.geometry.oh
            * self.geometry.ow
            * (1 if variant.endswith("_pixel") else 3)
        )
        started = time.perf_counter_ns()
        command = self.queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(pipeline)
        for i, buffer in enumerate(self.buffers):
            encoder.setBuffer_offset_atIndex_(buffer, 0, i)
        if variant.endswith("_grid"):
            if group % 32:
                raise ValueError("Grid groups must be multiples of 32")
            encoder.dispatchThreads_threadsPerThreadgroup_(
                m.MTLSizeMake(self.geometry.ow, self.geometry.oh, 1),
                m.MTLSizeMake(32, group // 32, 1),
            )
        else:
            encoder.dispatchThreads_threadsPerThreadgroup_(
                m.MTLSizeMake(n, 1, 1), m.MTLSizeMake(group, 1, 1)
            )
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        wall = (time.perf_counter_ns() - started) / 1e6
        if command.status() == m.MTLCommandBufferStatusError:
            raise RuntimeError(str(command.error()))
        gpu = (command.GPUEndTime() - command.GPUStartTime()) * 1000
        if gpu <= 0:
            raise RuntimeError("Metal GPU timestamps unavailable")
        return wall, gpu

    def read(self):
        data = self.buffers[1].contents().as_buffer(self.nbytes)
        return (
            np.frombuffer(data, dtype=self.dtype)
            .copy()
            .reshape(1, 3, self.geometry.oh, self.geometry.ow)
        )

    def info(self):
        return {"device": str(self.device.name()), "backend": self.name}


class Cuda:
    name = "cuda"

    def __init__(self, frame, geometry, dtype):
        import cupy as cp

        self.cp = cp
        self.geometry = geometry
        self.module = cp.RawModule(
            code=source("cuda", dtype), options=("--fmad=false",)
        )
        self.kernels = {name: self.module.get_function(name) for name in VARIANTS}
        self.buffers = [
            cp.asarray(frame),
            cp.empty((1, 3, geometry.oh, geometry.ow), dtype=dtype),
            cp.asarray(axis(geometry.iw, geometry.rw).view(np.uint8)),
            cp.asarray(axis(geometry.ih, geometry.rh).view(np.uint8)),
            cp.asarray(np.frombuffer(geometry.packed(), dtype=np.uint8)),
        ]
        cp.cuda.get_current_stream().synchronize()

    def run(self, variant, group):
        cp = self.cp
        if not self.geometry.supports(variant):
            raise ValueError("Kernel does not support this resize ratio")
        n = (
            self.geometry.oh
            * self.geometry.ow
            * (1 if variant.endswith("_pixel") else 3)
        )
        start, end = cp.cuda.Event(), cp.cuda.Event()
        stream = cp.cuda.get_current_stream()
        started = time.perf_counter_ns()
        start.record(stream)
        if variant.endswith("_grid"):
            if group % 32:
                raise ValueError("Grid groups must be multiples of 32")
            gx, gy = (
                (self.geometry.ow + 31) // 32,
                (self.geometry.oh + group // 32 - 1) // (group // 32),
            )
            self.kernels[variant](
                (gx, gy), (32, group // 32), tuple(self.buffers), stream=stream
            )
        else:
            self.kernels[variant](
                ((n + group - 1) // group,),
                (group,),
                tuple(self.buffers),
                stream=stream,
            )
        end.record(stream)
        end.synchronize()
        wall = (time.perf_counter_ns() - started) / 1e6
        return wall, float(cp.cuda.get_elapsed_time(start, end))

    def read(self):
        return self.buffers[1].get()

    def info(self):
        props = self.cp.cuda.runtime.getDeviceProperties(
            self.cp.cuda.runtime.getDevice()
        )
        return {
            "device": props["name"].decode(),
            "backend": self.name,
            "cuda_runtime": self.cp.cuda.runtime.runtimeGetVersion(),
            "cupy": self.cp.__version__,
        }


def create(backend, frame, geometry, dtype):
    if (
        frame.dtype != np.uint8
        or frame.shape != (geometry.ih, geometry.iw, 3)
        or not frame.flags.c_contiguous
    ):
        raise ValueError("Expected contiguous uint8 HWC input")
    if backend == "metal":
        return Metal(frame, geometry, dtype)
    if backend == "cuda":
        return Cuda(frame, geometry, dtype)
    raise ValueError("Unknown backend")
