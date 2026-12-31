# Fixed YOLO CUDA Graph experiment

This experiment tests host submission and synchronization overhead in the real Flex Vision YOLO pipeline. It does not change the network, precision, confidence threshold, or NMS policy. [RTX 5080 graph validation](RTX5080.md) passed exact same-engine checks. The original all-FP16 model failed its precision gate. The first-module FP32 variant passed the original checks and exact graph validation. Full contended results and repeated comparisons are recorded in RTX5080.md. Clean performance remains unmeasured.

## Comparisons

| Candidate | Buffers | Submission | Intermediate waits |
| --- | --- | --- | --- |
| `public` | Fresh | Existing CPG and TensorRT consumer | After preprocessing and network |
| `fixed_serial` | Reused | Raw CPG kernel and TensorRT enqueue | After preprocessing and network |
| `fixed_queued` | Reused | Same raw kernel and enqueue | None |
| `graph` | Reused | Captured preprocessing and TensorRT | None |
| `graph_selective` | Reused | Same capture, selective FP16 decode | None |
| `graph_indexed` | Reused | Same capture, candidate indices computed once | None |
| `graph_fused` | Reused | Same capture, fused candidate kernel outside capture | None |
| `graph_fused_capture` | Reused | Captured preprocessing, network and candidate kernel | None |
| `graph_fused_offsets` | Reused | Captured preprocessing, network, candidate kernel and class offsets | None |
| `graph_fused_finish` | Reused | Same offset capture, with one final CUDA gather after NMS | None |

The fused kernel computes class maxima, first-index labels, the confidence mask and FP32 box conversion for all 8,400 proposals. The offset kernel reduces the maximum coordinate across eligible boxes and applies the same class-offset arithmetic as torchvision. For at most 4,000 eligible candidates, the finish calls torchvision NMS directly on these offset boxes and returns the original boxes. Above that conservative limit it calls the original `batched_nms`. The final-gather variant compacts only scores and offset boxes before NMS, then copies original boxes, scores and labels into new output tensors in one CUDA launch. Its dynamic index buffers and outputs are allocated and consumed on the construction stream; their lifetimes follow that stream. Above 4,000 candidates it keeps the original finish. The CUDA suppression kernel and detection policy remain unchanged.

The fixed kernel contract requires contiguous CUDA `(1, 84, 8400)` FP16 or FP32 inference output with finite values and finite box arithmetic. It holds the input and DLPack workspace owners. Construction, extraction and finish use the same stream; calls are serial and finish before workspace reuse. Returned detections own their gathered storage. This is an experimental fixed-buffer path.

All candidates include CUDA NMS and a final stream wait. Input frames already reside on the GPU. File loading, upload, model construction, graph capture, and warmup are outside timing. CUDA event spans can include GPU idle time caused by host submission. They are not sums of kernel execution times.

The raw path uses private CPG launch functions. It bypasses the public runtime's validation and ownership machinery. It is an experimental fixed contract, not a replacement production API. Each call completes before its buffers are reused. Concurrent consumers and live-camera ownership remain untested.

Each capture has a dedicated TensorRT execution context with unchanged bindings. The experiment follows [NVIDIA's capture guidance](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html). Modifying a captured context can cause undefined behavior.

## Correctness

First run Flex Vision's `scripts/yolo_gpu.py --validate-only` with its pinned model. Build the engine on the target GPU. Preserve its complete results, including failures.

`detector_lab.trt_graph_bench --validate-only` checks all six photo cases. It requires exact preprocessing tensors against the independent NumPy reference, exact dense output against the synchronous consumer, and exact ordered detections for every candidate. It also changes the resident pixels after capture and checks the new tensor and dense result. A frozen capture input cannot pass this check.

The input fixtures remain smoke tests. They do not establish dataset accuracy. A failed validation prevents the queued timing stage from starting.

## Execution

Place the lab, Flex Vision checkout, model, engine and project interpreter on storage available to the selected Ray worker. Run the driver with the cluster's existing Ray interpreter. Run GPU work with the project's isolated interpreter.

Set `LAB`, `FLEX`, `PROJECT_PYTHON`, `RESULTS`, and `QUIET_MARKER` to authorized absolute paths. Obtain the exact GPU resource name from `ray.cluster_resources()`.

```bash
python "$LAB/tools/ray_run.py" \
  --resource accelerator_type:GeForce-RTX-5080 \
  --cwd "$FLEX" --output "$RESULTS/graph-job" \
  --quiet-marker "$QUIET_MARKER" -- \
  "$PROJECT_PYTHON" -m detector_lab.trt_graph_bench \
  --flex-source "$FLEX" --engine "$RESULTS/validation/yolo.engine" \
  --output "$RESULTS/graph" --blocks 10 --samples 200

"$PROJECT_PYTHON" "$LAB/tools/summarize_trt_graph.py" \
  "$RESULTS/graph" --output "$RESULTS/graph-summary.json"
```

For explicitly authorized contended measurements, add `--max-load 1000` to the Ray runner and `--timing-condition contended_full` to the graph command. This retains GPU allocation and marker ownership without waiting for a load below 3. It never stops competing work.

Use fresh output directories. The runner selects exactly one live node with the requested resource and uses hard node affinity. It exclusively creates the quiet marker, waits for head and worker one-minute loads below 3, and removes only its own marker on exit. It records GPU model/driver/memory, load, exit status and subprocess output. Hostnames and command paths require `--include-private-metadata`. It does not monitor interference during each sample, so inspect competing activity and repeat the run before drawing conclusions.

For setup or correctness without timing, the runner's `--untimed` option checks for an existing marker and skips the quiet-window claim. Never use that option to collect timing evidence. A process forcibly killed before cleanup can leave a marker; check its owner and job status before manual recovery.

The summary tool requires a successful six-fixture report and all expected candidate/block/sample identities. It rejects missing, duplicate, unexpected, nonfinite and nonpositive timings. It reports p50, p95, p99 and each block's median. Run a fresh repeat. A median speedup alone does not establish better sustained capacity or tail latency.

## Validation available now

The Ray runner allocated the RTX 5080 and completed a GPU inventory command. The inventory is retained in `evidence/rtx5080-preflight/gpu.txt`. This is an access check, not inference validation.

The local suite ran eight tests: seven passed and the opt-in Metal test was skipped. A verifier check accepted complete sample coverage and rejected missing and duplicate samples. The subsequent RTX 5080 run passed graph capture and same-engine inference checks; its full FP16 model precision gate remained failed. See the retained reports in [RTX5080.md](RTX5080.md).

## Stage profiles

`tools/profile_yolo_decode.py --controls /path/to/validated-results --output /path/to/fresh-profile.json` profiles saved network output. Add `--fused-offsets` for the fused path. It inserts a completion wait after each decoder stage; those stage medians are not additive or end-to-end latency estimates. PyTorch operator profiling is a separate pass, and a missing CUDA operation trace must not be read as zero GPU cost.

`tools/profile_yolo_stages.py --flex-source /path/to/flex-vision --engine /path/to/yolo.engine --output /path/to/fresh-stages.json` measures isolated captured preprocessing, TensorRT and candidate extraction, dynamic finish and complete execution. Each captured network uses a dedicated execution context. Add `--fused-finish` to the captured-stage profiler to measure the final-gather variant. Both tools produce `contended_profile` reports and must use the same allocated GPU runner as timing experiments.
