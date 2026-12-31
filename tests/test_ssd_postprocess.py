import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
    "PyTorch and torchvision are required",
)
class PostprocessTests(unittest.TestCase):
    def test_matches_reference(self):
        import torch
        from torchvision.models.detection.ssd import SSD

        from detector_lab.ssd_postprocess import vectorized_postprocess

        torch.manual_seed(74)
        model = SimpleNamespace(
            box_coder=SimpleNamespace(decode_single=lambda boxes, anchors: boxes),
            topk_candidates=4,
            score_thresh=0.1,
            nms_thresh=0.5,
            detections_per_img=12,
        )
        heads = {
            "cls_logits": torch.randn(2, 20, 6),
            "bbox_regression": torch.rand(2, 20, 4),
        }
        heads["bbox_regression"][..., 2:] += heads["bbox_regression"][..., :2]
        anchors = [torch.zeros(20, 4), torch.zeros(20, 4)]
        for threshold in (0.1, 1.0):
            model.score_thresh = threshold
            expected = SSD.postprocess_detections(model, heads, anchors, [(2, 2)] * 2)
            for strict in (False, True):
                actual = vectorized_postprocess(
                    model, heads, anchors, [(2, 2)] * 2, strict_ties=strict
                )
                for a, b in zip(actual, expected):
                    for field in ("boxes", "scores", "labels"):
                        torch.testing.assert_close(a[field], b[field])

    def test_quantized_ties(self):
        import torch
        from torchvision.models.detection.ssd import SSD

        from detector_lab.ssd_postprocess import vectorized_postprocess

        torch.manual_seed(91)
        model = SimpleNamespace(
            box_coder=SimpleNamespace(decode_single=lambda boxes, anchors: boxes),
            topk_candidates=5,
            score_thresh=0.1,
            nms_thresh=0.5,
            detections_per_img=12,
        )
        for _ in range(25):
            boxes = torch.rand(1, 20, 4)
            boxes[..., 2:] += boxes[..., :2]
            heads = {
                "bbox_regression": boxes,
                "cls_logits": torch.randint(0, 4, (1, 20, 6)).float(),
            }
            anchors, shapes = [torch.zeros(20, 4)], [(2, 2)]
            expected = SSD.postprocess_detections(model, heads, anchors, shapes)[0]
            actual = vectorized_postprocess(
                model, heads, anchors, shapes, strict_ties=True
            )[0]
            for field in ("boxes", "scores", "labels"):
                torch.testing.assert_close(
                    actual[field], expected[field], rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
