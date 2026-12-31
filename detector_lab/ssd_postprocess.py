"""Vectorized candidate selection for torchvision SSD inference."""


def vectorized_postprocess(
    model, heads, anchors, image_shapes, *, cpu_nms=False, strict_ties=False
):
    import torch
    from torchvision.ops import boxes as box_ops

    probabilities = heads["cls_logits"].softmax(dim=-1)
    results = []
    for regression, scores, priors, shape in zip(
        heads["bbox_regression"], probabilities, anchors, image_shapes
    ):
        boxes = model.box_coder.decode_single(regression, priors)
        boxes = box_ops.clip_boxes_to_image(boxes, shape)
        foreground = scores[:, 1:].transpose(0, 1).contiguous()
        k = min(model.topk_candidates, foreground.shape[1])
        if strict_ties:
            if k == 0:
                from torchvision.models.detection.ssd import SSD

                return SSD.postprocess_detections(model, heads, anchors, image_shapes)
            values, indices = foreground.topk(
                min(k + 1, foreground.shape[1]), dim=1, sorted=True
            )
            ties = (
                (values[:, 1:] == values[:, :-1]) & (values[:, 1:] > model.score_thresh)
            ).any(dim=1)
            tied_rows = torch.where(ties)[0].tolist()
            values, indices = values[:, :k].clone(), indices[:, :k].clone()

            for row in tied_rows:
                scores_row = foreground[row]
                eligible = torch.where(scores_row > model.score_thresh)[0]
                ranked, order = scores_row[eligible].topk(min(k, len(eligible)))
                values[row].fill_(float("-inf"))
                values[row, : len(ranked)] = ranked
                indices[row, : len(ranked)] = eligible[order]
        else:
            values, indices = foreground.topk(k, dim=1, sorted=True)
        labels = torch.arange(1, scores.shape[1], device=scores.device)[:, None]
        labels = labels.expand_as(indices)
        valid = values > model.score_thresh
        candidate_scores = values[valid]
        candidate_labels = labels[valid]
        candidate_boxes = boxes[indices[valid]]
        if cpu_nms and candidate_boxes.device.type != "cpu":
            keep = box_ops.batched_nms(
                candidate_boxes.cpu(),
                candidate_scores.cpu(),
                candidate_labels.cpu(),
                model.nms_thresh,
            )[: model.detections_per_img].to(candidate_boxes.device)
        else:
            keep = box_ops.batched_nms(
                candidate_boxes, candidate_scores, candidate_labels, model.nms_thresh
            )[: model.detections_per_img]
        results.append(
            {
                "boxes": candidate_boxes[keep],
                "scores": candidate_scores[keep],
                "labels": candidate_labels[keep],
            }
        )
    return results
