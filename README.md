# Detector Kernel Lab

Experiments in GPU image preprocessing, detector postprocessing and inference submission. The project contains Metal and CUDA kernels, numerical references, benchmark drivers and retained measurements.

## Status

| Experiment | Evidence |
| --- | --- |
| Metal preprocessing | Measured on Apple M4 against the lab's direct kernel |
| SSD candidate selection | Measured through pretrained SSDLite on M4 |
| RTX 5080 YOLO | Mixed-precision TensorRT and exact graph checks passed six smoke fixtures |
| RTX 5080 latency | 364,000 full contended samples; CUDA decoder variants and repeats completed |

The recommended experimental path captures preprocessing, TensorRT, fused candidate extraction and class offsets, then uses torchvision NMS. Repeated contended runs measured **0.93–0.95 ms host median**, about **14–15% below** the previous indexed decoder path and **38% below** matched synchronous execution. Shared CPU load was around 39. Tails varied substantially; these results do not establish uncontended performance or sustained capacity. See [the RTX 5080 record](docs/RTX5080.md#fused-cuda-decoder) for candidates, samples and limitations.

The all-FP16 YOLO model failed a precision control. Keeping the first convolution and activation in FP32, with the remaining model and its input/output in FP16, passed the original checks. The fixtures contain two photographs and their derivatives; dataset accuracy remains unmeasured.

## Install and run

Python 3.11 or later is required. Choose the extra for your backend:

```bash
python -m pip install -e '.[metal]'
python -m detector_lab.bench --backend metal --output results-local/metal
python tools/summarize.py results-local/metal --output results-local/metal-summary.json
```

On an NVIDIA machine, use `.[cuda12]` or `.[cuda13]` to match the CUDA environment:

```bash
python -m pip install -e '.[cuda13]'
python -m detector_lab.bench --backend cuda --output results-local/cuda
```

The standalone CUDA preprocessing kernels remain unvalidated on NVIDIA hardware. The separate fused YOLO candidate and class-offset kernels have dedicated RTX 5080 correctness tests. The RTX 5080 graph experiment uses the separate Flex Vision preprocessing runtime. These are different implementations.

## Detector experiments

Install `.[detector]` for the PyTorch experiments. The [GPU guide](docs/GPU-HANDOFF.md) covers environment setup. YOLO experiments additionally require a supplied Flex Vision checkout, pinned model weights, TensorRT, CV-CUDA and CuPy. Those dependencies are not part of the base package.

- [Numerical contract and kernel timing](docs/METHOD.md)
- [Kernel results](docs/RESULTS.md)
- [SSD, NMS and Metal submission results](docs/LEVELS.md)
- [CUDA Graph protocol](docs/GRAPH-EXPERIMENT.md)
- [RTX 5080 validation and diagnostic](docs/RTX5080.md)

Raw samples and reports are in `evidence/`. Verify a full contended decoder run directly from the compressed evidence:

```bash
python tools/summarize_trt_graph.py evidence/offset-contended \
  --output results-local/contended-summary.json
```

## Tests

```bash
python -m unittest discover -s tests
RUN_METAL_TESTS=1 python -m unittest discover -s tests
```

The second command requires the Metal extra and a Metal-capable Mac. Run `RUN_CUDA_TESTS=1 python -m unittest discover -s tests -p test_fused_decode.py` in the CUDA detector environment for the fused YOLO tests.

## License

Original code is MIT-licensed. See [third-party terms](THIRD_PARTY.md) for dependencies and optional models.
