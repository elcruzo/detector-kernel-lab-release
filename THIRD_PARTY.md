# Third-party components

The MIT license covers this repository's original code. Dependencies and external assets retain their own licenses.

| Component | Use | Terms |
| --- | --- | --- |
| TorchVision | SSD reference, box operations and NMS | [BSD-3-Clause](https://github.com/pytorch/vision/blob/v0.24.1/LICENSE); notice retained in `LICENSES/` |
| PyTorch | Model execution and CUDA Graph capture | [Upstream license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| CuPy | CUDA allocation and compilation | [MIT](https://github.com/cupy/cupy/blob/main/LICENSE) |
| NumPy | Reference calculations and statistics | [BSD-3-Clause](https://numpy.org/doc/stable/license.html) |
| Ultralytics and YOLO weights | Optional YOLO experiments | [AGPL-3.0 or Enterprise terms](https://www.ultralytics.com/license) |
| TensorRT and CV-CUDA | Optional NVIDIA experiments | Respective NVIDIA package terms |

The SSD candidate-selection implementation follows TorchVision's SSD contract. Its upstream notice is included. Model weights, engines, SDK binaries and fixture images are not bundled. The repository's MIT license does not relicense those components or remove their requirements.

YOLO validation requires a separately supplied Flex Vision checkout. That integration and its dependencies must be installed separately.
