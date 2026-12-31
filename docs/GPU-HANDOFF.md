# GPU machine handoff

The committed measurements in [LEVELS.md](LEVELS.md) are from an Apple M4. The [RTX 5080 graph experiment](RTX5080.md) passed exact same-engine checks, and the first-module FP32 variant passed the original numerical checks. The original all-FP16 model failed its precision gate. The earlier SSD and synthetic decode benchmarks remain unvalidated on NVIDIA hardware. The existing Flex Vision YOLO benchmark is a separate project.

## Get the lab

On the machine with GitHub access, clone the private repository or pull the latest main branch.

```bash
git clone "$LAB_REPOSITORY_URL" detector-kernel-lab
cd detector-kernel-lab
git rev-parse HEAD
```

For an existing checkout, run `git pull --ff-only` from that checkout. Authenticate GitHub on the machine through your normal credential manager.

## Inspect the GPU pool

Use the cluster-provided Ray environment. Set `RAY_ENV` to its path and run the probe from the checkout.

```bash
source "$RAY_ENV/bin/activate"
python tools/ray_gpu_probe.py
```

The probe requests one GPU per node sequentially and prints a node ordinal and GPU inventory. Use `--include-identifiers` only when a custom affinity command needs the Ray node ID. It skips a node if a GPU reservation does not become available promptly. The inventory can list all GPUs on a node. Node identifiers require `--include-identifiers`. Check `cuda_visible_devices` for the Ray allocation.

Use an exact GPU resource key with the coordinated runner, or request node identifiers for custom hard affinity. The probe requires Ray and `nvidia-smi` on the workers. No benchmark runs during the probe. If the pool uses a different environment or mount, follow its local instructions.

## Run the lab on an allocated GPU

Install a CUDA-enabled PyTorch and matching torchvision in a project environment available on the selected node. Install the lab with `python -m pip install -e '.[detector]'`. Keep the checkout, interpreter and input files accessible to that node. The pinned weights and image links are in [LEVELS.md](LEVELS.md).

For a directly allocated GPU shell, run the following from the checkout. Use fresh output paths.

```bash
python -m detector_lab.yolo_bench --device cuda --output results-local/yolo-cuda
python -m detector_lab.ssd_bench --device cuda \
  --weights /path/to/ssdlite320.pth --image /path/to/astronaut.png \
  --output results-local/ssd-cuda --strict-ties
python tools/summarize_yolo.py results-local/yolo-cuda --output results-local/yolo-summary.json
python tools/summarize_detector.py results-local/ssd-cuda --output results-local/ssd-summary.json
```

The YOLO lab benchmark uses synthetic dense outputs. To measure the actual network, use the separate Flex Vision repository and its `scripts/yolo_gpu.py` with a TensorRT engine built on the target GPU. See that repository's `docs/YOLO_VALIDATION.md`. Its GPU environment and version pins must be checked against the host driver before installation.

## Ray execution

Run GPU work inside a Ray task requesting one GPU and use `NodeAffinitySchedulingStrategy(node_id=..., soft=False)` to select the intended worker. The driver and worker must have access to the same absolute checkout, interpreter and data paths. Launch the benchmark as a subprocess inside the task so it inherits Ray's GPU allocation. Never connect directly to a worker that is designated Ray-only.

Follow the pool's local benchmark coordination rules before timing. Acquire the shared quiet marker with your owner and start time without overwriting an existing marker, wait for the required load threshold, and remove only your own marker on exit. Keep benchmark runs sequential. Never stop another user's job. The shared marker may live on the head node only, so coordinate from there.

Record GPU model, driver, framework versions, source revision, input and weight hashes, and competing load. Save results to the approved results location. Do not commit credentials, private host configuration, model weights or engine binaries. Check numerical comparisons and repeat runs before interpreting performance.
