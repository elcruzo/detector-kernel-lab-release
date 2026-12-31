import os
import unittest


class IndexedDecodeTests(unittest.TestCase):
    def test_reference_equivalence(self):
        import torch
        from detector_lab.yolo_decode import reference_decode, indexed_decode

        torch.set_num_threads(4)
        generator = torch.Generator().manual_seed(350)
        for dtype in (torch.float16, torch.float32):
            for active in (0, 1, 12, 1000):
                dense = torch.rand((1, 84, 8400), generator=generator)
                dense[:, :4] *= 640
                dense[:, 4:] *= 0.49
                chosen = torch.randperm(8400, generator=generator)[:active]
                classes = torch.randint(80, (active,), generator=generator)
                dense[0, classes + 4, chosen] = 0.5 + 0.5 * torch.rand(
                    active, generator=generator
                )
                dense = dense.to(
                    device=os.environ.get("DETECTOR_TEST_DEVICE", "cpu"), dtype=dtype
                )
                expected, actual = reference_decode(dense), indexed_decode(dense)
                for key in expected:
                    torch.testing.assert_close(
                        actual[key], expected[key], rtol=0, atol=0
                    )

    def test_thresholds_and_ties(self):
        import torch
        from detector_lab.yolo_decode import reference_decode, indexed_decode

        torch.set_num_threads(4)
        for dtype in (torch.float16, torch.float32):
            dense = torch.zeros((1, 84, 8400), dtype=dtype)
            dense[0, :4, :128] = torch.tensor(
                [[20.0], [20.0], [10.0], [10.0]], dtype=dtype
            )
            dense[0, 4:7, :64] = 0.5
            dense[0, 8, 64:128] = torch.nextafter(
                torch.tensor(0.5, dtype=dtype), torch.tensor(0.0, dtype=dtype)
            )
            dense = dense.to(os.environ.get("DETECTOR_TEST_DEVICE", "cpu"))
            expected, actual = reference_decode(dense), indexed_decode(dense)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
