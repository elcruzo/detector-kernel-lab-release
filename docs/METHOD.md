# Method

## Contract

Letterbox dimensions use half-up rounding. Odd padding goes on the bottom or right. Resize uses bilinear sampling at half pixel coordinates, with edge replication and no antialiasing. Channel order changes from BGR to RGB when requested. Interpolation uses FP32 before scaling and output conversion.

When both input dimensions are odd integer multiples of their resized dimensions, every sample lands on an integer coordinate. `aligned_*` reads one source pixel. When both multiples are even, `even_grid` averages the four neighboring source pixels. Other ratios use the general kernels.

The host prepares coordinate tables in FP64 and stores FP32 weights. Metal `direct` uses FP32 coordinates. CUDA `direct` uses FP64 coordinates. The two direct paths therefore have different precision and cost.

## Timing

The benchmark allocates input, output, coordinate tables, and parameters before timing. Each sample submits one kernel and waits for completion. Metal GPU time covers the command buffer using GPU timestamps. CUDA GPU time uses events on the current stream. Wall time includes submission and synchronization. Neither includes image upload, table construction, or model inference.

Each configuration receives warmup calls. The benchmark shuffles configuration order for every repeat and saves every timed sample. The summary reports pooled percentiles and reductions within each repeat. Threadgroup size 128 is the fixed comparison in the published summary. The raw report also contains the other sizes.

## Interpretation

The direct kernel is a lab baseline. The results do not measure a speedup over CV-CUDA, TensorRT, DeepStream, or the original Flex Vision CUDA kernel. Validate the CUDA backend on NVIDIA hardware before drawing conclusions about it. Run real detector inference and compare against a tuned vendor pipeline before making a deployment claim.

## References

- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [TensorRT performance benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)
- [DeepStream preprocessing plugin](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvdspreprocess.html)
- [Metal GPU timestamps](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)

DeepStream documents custom preprocessing libraries and ROI handling. TensorRT documents CUDA Graphs for workloads limited by enqueue overhead. These are candidates for later integration experiments.
