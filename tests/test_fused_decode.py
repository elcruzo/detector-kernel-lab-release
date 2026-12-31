import os
import unittest


@unittest.skipUnless(os.environ.get("RUN_CUDA_TESTS") == "1", "Requires CUDA")
class FusedDecodeTests(unittest.TestCase):
    def test_reference_and_workspace(self):
        import cupy as cp
        import torch
        from detector_lab.yolo_decode import reference_decode
        from detector_lab.yolo_fused import FusedCandidates

        torch.set_num_threads(4)
        generator = torch.Generator().manual_seed(913)
        stream = torch.cuda.Stream()
        with torch.inference_mode(), torch.cuda.stream(stream):
            for dtype in (torch.float16, torch.float32):
                for active in (0, 1, 12, 1000, 4100):
                    dense = torch.rand((1, 84, 8400), generator=generator)
                    dense[:, :2] = dense[:, :2] * 640 - 80
                    dense[:, 2:4] *= 160
                    dense[:, 4:] *= 0.49
                    chosen = torch.randperm(8400, generator=generator)[:active]
                    classes = torch.randint(80, (active,), generator=generator)
                    dense[0, classes + 4, chosen] = 0.5 + 0.5 * torch.rand(
                        active, generator=generator
                    )
                    dense = dense.to(device="cuda", dtype=dtype)
                    fused = FusedCandidates(dense)
                    actual = fused.decode()
                    offset_actual = fused.decode(use_offsets=True)
                    final_actual = fused.finish_fused()
                    expected = reference_decode(dense)
                    stream.synchronize()
                    for key in expected:
                        torch.testing.assert_close(
                            actual[key], expected[key], rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            offset_actual[key], expected[key], rtol=0, atol=0
                        )
                    for key in expected:
                        torch.testing.assert_close(
                            final_actual[key], expected[key], rtol=0, atol=0
                        )
                    rows = dense[0].T.float()
                    scores, labels = rows[:, 4:].max(dim=1)
                    xywh = rows[:, :4]
                    boxes = torch.cat(
                        (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2),
                        dim=1,
                    )
                    for got, want in (
                        (fused.boxes, boxes),
                        (fused.scores, scores),
                        (fused.labels, labels),
                        (fused.mask, scores >= 0.5),
                    ):
                        torch.testing.assert_close(got, want, rtol=0, atol=0)
                    indices = torch.where(scores >= 0.5)[0]
                    if indices.numel():
                        kept_boxes = boxes.index_select(0, indices)
                        kept_labels = labels.index_select(0, indices)
                        offsets = kept_labels.float() * (kept_boxes.max() + 1)
                        torch.testing.assert_close(
                            fused.offset_boxes.index_select(0, indices),
                            kept_boxes + offsets[:, None],
                            rtol=0,
                            atol=0,
                        )
                    retained = {key: value.clone() for key, value in actual.items()}
                    final_retained = {
                        key: value.clone() for key, value in final_actual.items()
                    }
                    dense.zero_()
                    fused.decode()
                    for key in actual:
                        torch.testing.assert_close(
                            actual[key], retained[key], rtol=0, atol=0
                        )
                    for key in final_actual:
                        torch.testing.assert_close(
                            final_actual[key], final_retained[key], rtol=0, atol=0
                        )
                    self.assertEqual(len(fused.views), 5)
                    self.assertIsNotNone(cp)

    def test_capture_thresholds_and_ties(self):
        import torch
        from detector_lab.yolo_decode import reference_decode
        from detector_lab.yolo_fused import FusedCandidates

        stream = torch.cuda.Stream()
        with torch.inference_mode(), torch.cuda.stream(stream):
            for dtype in (torch.float16, torch.float32):
                dense = torch.zeros((1, 84, 8400), device="cuda", dtype=dtype)
                dense[0, :4, :128] = torch.tensor(
                    [[20.0], [20.0], [10.0], [10.0]], device="cuda", dtype=dtype
                )
                dense[0, 4:7, :64] = 0.5
                dense[0, 8, 64:128] = torch.nextafter(
                    torch.tensor(0.5, device="cuda", dtype=dtype),
                    torch.tensor(0.0, device="cuda", dtype=dtype),
                )
                fused = FusedCandidates(dense)
                fused.extract()
                fused.prepare_offsets()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    fused.extract()
                    fused.prepare_offsets()
                for changed in (False, True):
                    if changed:
                        dense[0, 4:7, :64] = 0
                        dense[0, 8, 64:128] = 0.75
                    graph.replay()
                    actual, expected = (
                        fused.finish(use_offsets=True),
                        reference_decode(dense),
                    )
                    final_actual = fused.finish_fused()
                    stream.synchronize()
                    for key in expected:
                        torch.testing.assert_close(
                            actual[key], expected[key], rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            final_actual[key], expected[key], rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
