"""Fixed-buffer CUDA candidate extraction for finite YOLOv8 output."""

from pathlib import Path


class FusedCandidates:
    """Serial use on the construction stream; input and workspace stay alive."""

    def __init__(self, dense):
        import cupy as cp
        import torch
        import numpy as np
        from torchvision.ops import batched_nms, nms

        if tuple(dense.shape) != (1, 84, 8400):
            raise ValueError("Expected YOLOv8 output with shape (1, 84, 8400)")
        if not dense.is_cuda or not dense.is_contiguous():
            raise ValueError("Expected contiguous CUDA output")
        if dense.dtype not in (torch.float16, torch.float32):
            raise ValueError("Expected FP16 or FP32 scores")
        self.dense = dense
        self.torch = torch
        self.pointer = np.uint64
        self.count = np.int32
        self.nms = batched_nms
        self.direct_nms = nms
        self.stream = torch.cuda.current_stream(dense.device)
        self.cupy_stream = cp.cuda.ExternalStream(
            self.stream.cuda_stream, device_id=dense.device.index
        )
        self.boxes = torch.empty((8400, 4), device=dense.device, dtype=torch.float32)
        self.scores = torch.empty(8400, device=dense.device, dtype=torch.float32)
        self.labels = torch.empty(8400, device=dense.device, dtype=torch.int64)
        self.mask = torch.empty(8400, device=dense.device, dtype=torch.bool)
        self.offset_boxes = torch.empty_like(self.boxes)
        self.views = tuple(
            cp.from_dlpack(value)
            for value in (dense, self.boxes, self.scores, self.labels, self.mask)
        )
        self.offset_views = tuple(
            cp.from_dlpack(value)
            for value in (self.boxes, self.labels, self.mask, self.offset_boxes)
        )
        source = (Path(__file__).parent / "kernels/yolo_candidates.cu").read_text()
        source = source.replace(
            "INPUT_TYPE", "__half" if dense.dtype == torch.float16 else "float"
        ).replace(
            "CONVERT_INPUT",
            "__half2float(value)" if dense.dtype == torch.float16 else "value",
        )
        self.kernel = cp.RawKernel(
            source, "extract_candidates", options=("--std=c++17", "--fmad=false")
        )

        self.offset_kernel = cp.RawKernel(
            source, "prepare_offsets", options=("--std=c++17", "--fmad=false")
        )

        self.gather_kernel = cp.RawKernel(
            source, "gather_detections", options=("--std=c++17", "--fmad=false")
        )

    def extract(self):
        self.kernel((33,), (256,), self.views, stream=self.cupy_stream)

    def prepare_offsets(self):
        self.offset_kernel((1,), (256,), self.offset_views, stream=self.cupy_stream)

    def finish(self, use_offsets=False):
        indices = self.torch.where(self.mask)[0]
        boxes = self.boxes.index_select(0, indices)
        scores = self.scores.index_select(0, indices)
        labels = self.labels.index_select(0, indices)
        if use_offsets and indices.numel() <= 4000:
            offset_boxes = self.offset_boxes.index_select(0, indices)
            selected = self.direct_nms(offset_boxes, scores, 0.7)[:300]
        else:
            selected = self.nms(boxes, scores, labels, 0.7)[:300]
        return {
            "boxes": boxes[selected],
            "scores": scores[selected],
            "labels": labels[selected],
        }

    def decode(self, use_offsets=False):
        self.extract()
        if use_offsets:
            self.prepare_offsets()
        return self.finish(use_offsets=use_offsets)

    def finish_fused(self):
        indices = self.torch.where(self.mask)[0]
        scores = self.scores.index_select(0, indices)
        if indices.numel() > 4000:
            boxes = self.boxes.index_select(0, indices)
            labels = self.labels.index_select(0, indices)
            selected = self.nms(boxes, scores, labels, 0.7)[:300]
            return {
                "boxes": boxes[selected],
                "scores": scores[selected],
                "labels": labels[selected],
            }
        offset_boxes = self.offset_boxes.index_select(0, indices)
        selected = self.direct_nms(offset_boxes, scores, 0.7)[:300]
        count = selected.numel()
        result = {
            "boxes": self.torch.empty(
                (count, 4), device=self.dense.device, dtype=self.torch.float32
            ),
            "scores": self.torch.empty(
                count, device=self.dense.device, dtype=self.torch.float32
            ),
            "labels": self.torch.empty(
                count, device=self.dense.device, dtype=self.torch.int64
            ),
        }
        if count:
            args = (
                *self.views[1:4],
                self.pointer(indices.data_ptr()),
                self.pointer(selected.data_ptr()),
                *(
                    self.pointer(result[key].data_ptr())
                    for key in ("boxes", "scores", "labels")
                ),
                self.count(count),
            )
            self.gather_kernel(
                ((count + 127) // 128,), (128,), args, stream=self.cupy_stream
            )
        return result
