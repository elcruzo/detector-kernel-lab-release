# Apple M4 results

The measured workload converts resident BGR8 images to FP16 RGB NCHW tensors. These are preprocessing timings. The benchmark did not run a detector model.

## Fixed threadgroup size 128

| Input | Variant | GPU median, direct | GPU median, variant | GPU speedup | Wall median, direct | Wall median, variant |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1920 × 1080 | `aligned_grid` | 118.4 µs | 24.1 µs | 4.91× | 333.6 µs | 231.4 µs |
| 3840 × 2160 | `table_grid` | 271.8 µs | 110.6 µs | 2.46× | 497.5 µs | 331.1 µs |
| 1280 × 720 | `even_grid` | 90.8 µs | 28.8 µs | 3.15× | 299.9 µs | 236.8 µs |
| 1921 × 1081 | `table_pixel` | 119.5 µs | 47.3 µs | 2.53× | 335.8 µs | 263.6 µs |
| 640 × 640 | `aligned_grid` | 115.2 µs | 19.4 µs | 5.94× | 316.8 µs | 221.6 µs |
| 640 × 480 to 800 × 800 | `table_grid` | 159.1 µs | 47.7 µs | 3.34× | 371.3 µs | 260.1 µs |

The table uses FP16 output and a fixed threadgroup size. Variants were selected after examining the first run. The direct Metal kernel computes FP32 coordinates for each output element. The table does not compare against a tuned vendor library.

For 1080p, the resize ratio is 3 on both axes. Each output sample lands on one source pixel, so `aligned_grid` skips interpolation. For 720p, both ratios are 2 and `even_grid` averages four source pixels. At 4K, `even_grid` performed close to `table_grid`. The result does not support a unique advantage for the even specialization on this device.

## Repeat run

| Input | Variant | Direct GPU median | Variant GPU median | Direct wall median | Variant wall median |
| --- | --- | ---: | ---: | ---: | ---: |
| 1920 × 1080 | `aligned_grid` | 124.7 µs | 24.1 µs | 336.3 µs | 230.0 µs |
| 3840 × 2160 | `table_grid` | 300.1 µs | 120.1 µs | 542.2 µs | 351.1 µs |
| 1921 × 1081 | `table_pixel` | 125.4 µs | 53.0 µs | 341.0 µs | 266.0 µs |

The first run recorded 53,760 samples. The repeat recorded 13,440 samples with a different seed. Each configuration used seven repeats of 30 samples. The summary tool verified coverage and recomputed percentiles from the raw rows.

All tested variants passed their NumPy comparison. The largest FP16 absolute difference was 0.00048828125 on noninteger resizes. The largest FP32 difference was about 0.000088 for the direct Metal kernel. The Metal unit tests also covered small images, both channel orders and padding.

## Limits

The CUDA source has not been compiled or timed on NVIDIA hardware. Its direct baseline uses FP64 coordinates, unlike the Metal baseline. These results establish neither a CUDA speedup nor an improvement over CV-CUDA or Flex Vision. GPU timestamps and synchronized wall time include different costs. No inference, camera transfer, power or sustained throughput was measured.
