# Next experiments

Start with the measured findings in [pipeline experiments](LEVELS.md). The next target is the existing Flex Vision TensorRT YOLO path on an NVIDIA GPU. Profile network, decode, NMS, transfers and enqueue separately before selecting a new kernel. The SSD results do not transfer directly to YOLO.

## CUDA validation

Run the same benchmark on the target NVIDIA GPU. Compare the CUDA kernels with the original Flex Vision kernel and a tuned CV-CUDA pipeline. Match precision, input residency, output ownership and stream behavior. Include coordinate table setup in a separate measurement.

## Detector execution

Profile preprocessing, TensorRT, and NMS on the same frame stream. Test TensorRT CUDA Graph replay with fixed buffers if enqueue time is material. Measure latency and throughput with graphs enabled and disabled. Keep one execution context per captured graph and verify detections against the baseline.

TensorRT documents CUDA Graphs and enqueue overhead in its [performance guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html). NVIDIA marks `EfficientNMS_TRT` as deprecated and points to `INMSLayer` where appropriate in the [plugin documentation](https://github.com/NVIDIA/TensorRT/blob/main/plugin/efficientNMSPlugin/README.md).

## Camera pipeline

Measure decode, upload, preprocessing, inference, and output delivery together. Test GPU resident decode and region selection if those stages dominate. NVIDIA documents custom preprocessing and ROI support in [DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvdspreprocess.html). Use a representative stream and report dropped frames and power alongside latency.

