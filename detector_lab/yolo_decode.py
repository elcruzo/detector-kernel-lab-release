"""Decode the fixed single-image YOLOv8 COCO output contract."""


def reference_decode(dense):
    import torch
    from torchvision.ops import batched_nms

    if tuple(dense.shape) != (1, 84, 8400):
        raise ValueError("Expected YOLOv8 output with shape (1, 84, 8400)")
    rows = dense[0].T.float()
    scores, labels = rows[:, 4:].max(dim=1)
    keep = scores >= 0.5
    xywh, scores, labels = rows[keep, :4], scores[keep], labels[keep]
    boxes = torch.cat(
        (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1
    )
    selected = batched_nms(boxes, scores, labels, 0.7)[:300]
    return {
        "boxes": boxes[selected],
        "scores": scores[selected],
        "labels": labels[selected],
    }


def selective_decode(dense):
    import torch
    from torchvision.ops import batched_nms

    if tuple(dense.shape) != (1, 84, 8400):
        raise ValueError("Expected YOLOv8 output with shape (1, 84, 8400)")
    if dense.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected FP16 or FP32 scores")

    scores, labels = dense[0, 4:].max(dim=0)
    keep = scores >= 0.5
    xywh = dense[0, :4].T[keep].float()
    scores, labels = scores[keep].float(), labels[keep]
    boxes = torch.cat(
        (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1
    )
    selected = batched_nms(boxes, scores, labels, 0.7)[:300]
    return {
        "boxes": boxes[selected],
        "scores": scores[selected],
        "labels": labels[selected],
    }


def indexed_decode(dense):
    """Decode using one candidate-index calculation."""
    import torch
    from torchvision.ops import batched_nms

    if tuple(dense.shape) != (1, 84, 8400):
        raise ValueError("Expected YOLOv8 output with shape (1, 84, 8400)")
    if dense.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected FP16 or FP32 scores")
    rows = dense[0].T.float()
    scores, labels = rows[:, 4:].max(dim=1)
    indices = torch.where(scores >= 0.5)[0]
    xywh = rows[:, :4].index_select(0, indices)
    scores = scores.index_select(0, indices)
    labels = labels.index_select(0, indices)
    boxes = torch.cat(
        (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1
    )
    selected = batched_nms(boxes, scores, labels, 0.7)[:300]
    return {
        "boxes": boxes[selected],
        "scores": scores[selected],
        "labels": labels[selected],
    }
