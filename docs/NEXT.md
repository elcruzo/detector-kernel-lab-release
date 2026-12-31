# Next experiments

The RTX 5080 fused candidate and class-offset kernels reduced resident-input median latency from approximately 1.10 ms to 0.94 ms under contention, using the same engine and suppression kernel. Isolated captured TensorRT execution is now the largest component at roughly 0.58 ms host median. Dynamic compaction and NMS finish remain the largest decoder cost. A further final-gather fusion produced only a 0.2–0.8% median change with inconsistent tails and is retained as an experiment, not the recommended path.

Profile TensorRT layer execution and tactic selection before further network changes. Preserve the first-module FP32 precision choice, original model gates and detection semantics. Reducing dynamic compaction/NMS synchronization would require a separately validated design; the current tensor interface returns dynamically sized outputs.

Uncontended latency still needs a dedicated window. Do not leave a load-below-3 queue active unless explicitly requested.
## CUDA validation

Run the same benchmark on the target NVIDIA GPU. Compare the CUDA kernels with the original Flex Vision kernel and a tuned CV-CUDA pipeline. Match precision, input residency, output ownership and stream behavior. Include coordinate table setup in a separate measurement.

## Detector execution

Profile preprocessing, TensorRT, and NMS on the same frame stream. Test TensorRT CUDA Graph replay with fixed buffers if enqueue time is material. Measure latency and throughput with graphs enabled and disabled. Keep one execution context per captured graph and verify detections against the baseline.

TensorRT documents CUDA Graphs and enqueue overhead in its [performance guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html). NVIDIA marks `EfficientNMS_TRT` as deprecated and points to `INMSLayer` where appropriate in the [plugin documentation](https://github.com/NVIDIA/TensorRT/blob/main/plugin/efficientNMSPlugin/README.md).

## Camera pipeline

Measure decode, upload, preprocessing, inference, and output delivery together. Test GPU resident decode and region selection if those stages dominate. NVIDIA documents custom preprocessing and ROI support in [DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvdspreprocess.html). Use a representative stream and report dropped frames and power alongside latency.
