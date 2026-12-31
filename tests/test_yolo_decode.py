import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
    "PyTorch and torchvision are required",
)
class YoloDecodeTests(unittest.TestCase):
    def test_selective_matches_reference(self):
        import torch

        from detector_lab.yolo_decode import reference_decode, selective_decode

        torch.set_num_threads(4)
        torch.manual_seed(43)
        for dtype in (torch.float16, torch.float32):
            dense = torch.rand(1, 84, 8400, dtype=dtype)
            dense[:, 4:] *= 0.49
            for active in (0, 12, 1000):
                value = dense.clone()
                value[0, 4, :active] = 0.5
                expected = reference_decode(value)
                actual = selective_decode(value)
                for field in expected:
                    torch.testing.assert_close(
                        actual[field], expected[field], rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
