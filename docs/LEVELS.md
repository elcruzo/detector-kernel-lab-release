# Optimization results across the pipeline

The largest measured improvement came from changing SSD candidate selection. On an Apple M4 using PyTorch MPS, the complete pretrained SSDLite run fell from 53.20 ms to 17.72 ms at the median for the astronaut image. A repeat measured 51.97 ms and 16.92 ms. These are 3.00× and 3.07× speedups over torchvision's SSD implementation on this workload.

The experiments cover several independent levels. The results do not establish the same gains for YOLO, CUDA, live cameras, or a production service.

## SSD candidate selection

Torchvision selects candidates in a Python loop over foreground classes. On MPS, the repeated filtering and selection are expensive. The lab selects the top candidates for all classes together, filters the results in class order, and uses torchvision's class-aware NMS. The score threshold, candidate limit, box decoding, and detection limit remain unchanged.

| Input | Original complete p50 | Vectorized complete p50 | Original postprocess p50 | Vectorized postprocess p50 |
| --- | --- | --- | --- | --- |
| Astronaut | 53.20 ms | 17.72 ms | 46.55 ms | 11.47 ms |
| Mirrored astronaut | 83.89 ms | 28.67 ms | 48.18 ms | 9.58 ms |
| Seeded noise | 50.97 ms | 21.26 ms | 43.44 ms | 7.77 ms |

The second run measured complete p50 of 51.97 / 16.92 ms, 49.26 / 14.74 ms, and 47.04 / 12.49 ms respectively. Each pair is original / vectorized. Shared-machine timing varied substantially between blocks and runs. Inspect the raw samples and repeat medians before using these numbers for capacity planning.

All three inputs in both runs matched the reference labels, scores and boxes exactly. The model is pretrained SSDLite320 MobileNet V3 Large. The inputs are one photograph, its mirror, and synthetic noise. They do not establish dataset accuracy.

## Ties and correctness

Vectorized top-k can choose a different order or subset when scores tie. A CPU probe with quantized logits found 17 differing ordered outputs in 100 cases. The optional `strict_ties` path repeats reference selection for classes with tied scores in the selected range. It differed in 0 of 100 probe cases and passed the three MPS input comparisons. This is a tested mitigation, with no guarantee of identical NMS ordering across devices or library versions.

The strict path adds synchronization and can be slower. In the exploratory strict run, astronaut postprocessing p50 was 15.16 ms versus 14.79 ms for the non-strict path. Other activity overlapped that run, so the absolute timing is less reliable. Validate ties and detection matching on the target model before choosing the fast path.

## Placement of NMS

The hybrid path computes candidates on MPS and transfers the reduced boxes, scores and labels to CPU for NMS, then returns indices to MPS. Another candidate moves all SSD postprocessing to CPU and returns the results to MPS.

| Run, astronaut | Original complete | Vectorized complete | Hybrid complete |
| --- | --- | --- | --- |
| First | 51.37 ms | 16.68 ms | 12.87 ms |
| Repeat | 56.62 ms | 23.19 ms | 14.10 ms |

In a separate four-way run, complete p50 was 77.83 ms original, 25.23 ms vectorized, 22.72 ms hybrid and 23.78 ms CPU postprocessing. Hybrid was slower than vectorized on the mirrored input in the earlier repeat. All tested placement outputs matched the reference on the three inputs. Transfers and synchronization are included. These results are specific to Apple unified memory and this implementation.

## Metal submission

Four reusable resident frame slots were processed in groups of 128. The table reports median wall time divided by frames, in microseconds. Native serial waits after each command buffer. Native batch encodes all dispatches in one command buffer.

| Input | First native serial | First native batch | Repeat native serial | Repeat native batch |
| --- | --- | --- | --- | --- |
| 1080p | 249.5 | 55.3 | 250.6 | 53.6 |
| 4K | 427.2 | 146.7 | 354.4 | 130.2 |

Python queued and batch submission were also competitive with native submission. The gain is primarily from removing per-frame waits. This is saturated throughput with reused inputs and outputs, without inference. Dividing batch time by 128 does not give individual frame latency. A live implementation needs bounded in-flight work, distinct owned outputs until consumption completes, and a deadline for partial batches.

## Preprocessing through a real detector

For 960-square input, preprocessing p50 was 0.507 ms for PyTorch resize, 0.239 ms for specialized PyTorch, and 0.360 ms for specialized Metal. At 1280 square the respective values were 0.732, 0.554 and 0.463 ms. The Metal path includes a shared CPU view and a copy to MPS. Complete inference was around 54–55 ms for these cases with the original SSD postprocessor. A faster kernel alone did not produce a material full-pipeline gain.

The earlier direct-kernel speedups in [the kernel results](RESULTS.md) use a lab baseline. They cannot be applied to a tuned framework or to complete detector latency.

## YOLO decoding

The fixed YOLOv8 COCO decoder can take the maximum class score in the original FP16 tensor and convert only selected boxes and scores to FP32. For finite FP16 values and the exactly representable 0.5 threshold, this preserves the values used by the reference. The comparison covers synthetic dense outputs with 0, 12 and 1,000 active proposals, in FP16 and FP32.

On MPS, FP16 with 12 active proposals measured 2.024 ms reference and 1.924 ms selective. FP32 measured 1.829 ms and 1.796 ms. All six synthetic cases matched exactly. This is a small decode-only change. No YOLO network or TensorRT timing was measured here. The source project's YOLO pipeline already uses vectorized class selection, so the SSD speedup does not transfer directly.

## Evidence and reproduction

The `evidence/` directories contain compressed raw CSV samples, reports and summaries. The `summarize_*.py` tools recompute percentiles and check sample coverage. Reports record the input and weight hashes for detector runs. The input is the NASA astronaut image distributed by scikit-image, pinned in the source project's fixture manifest. Model weights are not included.

Install the optional dependencies and provide the pinned weights and image locally. The [official SSDLite documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) identifies the model and weights. The benchmark rejects weights with a different SHA-256.

The [weight file](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth) and [pinned astronaut image](https://raw.githubusercontent.com/scikit-image/scikit-image/e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae/skimage/data/astronaut.png) are available from their upstream sources. The image SHA-256 used in the detector runs was `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5`. Check upstream terms before redistributing assets.

```bash
python -m pip install -e '.[metal,detector]'
python tools/build_native.py --output results-local/libsubmit.dylib
python -m detector_lab.metal_schedule --native-library results-local/libsubmit.dylib --output results-local/schedule
python -m detector_lab.torch_detector --weights /path/to/ssdlite320.pth --image /path/to/astronaut.png --output results-local/detector
python -m detector_lab.ssd_bench --weights /path/to/ssdlite320.pth --image /path/to/astronaut.png --output results-local/ssd --cpu-nms --cpu-postprocess --strict-ties
python -m detector_lab.yolo_bench --output results-local/yolo
python tools/summarize_detector.py results-local/ssd --output results-local/ssd-summary.json
python tools/summarize_schedule.py results-local/schedule --output results-local/schedule-summary.json
python tools/summarize_yolo.py results-local/yolo --output results-local/yolo-summary.json
```

Use fresh output directories. The default detector device is MPS. The SSD and YOLO decode benchmarks also support `--device cpu`. The timed boundaries use device synchronization and exclude file loading. Each block warms up and randomizes candidate order. The schedule benchmark measures resident Metal work without a detector. The YOLO benchmark uses generated outputs without a network.

## What remains

The source Flex Vision project already reports matched RTX 4090 YOLO results and transfer captures in its experiments 020 and 032. Its measured complete-pipeline gains were much smaller than its preprocessing gains. The highest-value next test is to instrument that actual TensorRT and CUDA NMS path on the target GPU, including candidate counts, enqueue time, stream waits, copies, and tail latency. Compare against its existing tuned path under identical conditions.

Public [TensorRT performance guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html) describes CUDA Graphs for enqueue-bound workloads. [Metal command structure](https://developer.apple.com/documentation/metal/setting-up-a-command-structure) describes command queues and buffers. These sources do not establish what any company uses internally.
