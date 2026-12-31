# Next experiments

The RTX 5080 contended runs completed the original preprocessing comparison and repeated CUDA Graph experiments. Graph replay improved median resident-input latency; tails remained unstable. Computing decoder candidate indices once improved graph medians by 5.5–6.0% across two contended runs. Next, profile candidate reduction, compaction and NMS separately before introducing a fused kernel. Retain the same engine, thresholds, ordered detections and changed-input checks.

Uncontended latency still needs a dedicated window. Do not leave a load-below-3 queue active unless explicitly requested.
## CUDA validation

Run the same benchmark on the target NVIDIA GPU. Compare the CUDA kernels with the original Flex Vision kernel and a tuned CV-CUDA pipeline. Match precision, input residency, output ownership and stream behavior. Include coordinate table setup in a separate measurement.

## Detector execution

Profile preprocessing, TensorRT, and NMS on the same frame stream. Test TensorRT CUDA Graph replay with fixed buffers if enqueue time is material. Measure latency and throughput with graphs enabled and disabled. Keep one execution context per captured graph and verify detections against the baseline.

TensorRT documents CUDA Graphs and enqueue overhead in its [performance guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html). NVIDIA marks `EfficientNMS_TRT` as deprecated and points to `INMSLayer` where appropriate in the [plugin documentation](https://github.com/NVIDIA/TensorRT/blob/main/plugin/efficientNMSPlugin/README.md).

## Camera pipeline

Measure decode, upload, preprocessing, inference, and output delivery together. Test GPU resident decode and region selection if those stages dominate. NVIDIA documents custom preprocessing and ROI support in [DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvdspreprocess.html). Use a representative stream and report dropped frames and power alongside latency.
