import os
import unittest

import numpy as np

from detector_lab.backends import create
from detector_lab.geometry import Geometry, reference
from detector_lab.source import VARIANTS


@unittest.skipUnless(
    os.environ.get("RUN_METAL_TESTS") == "1", "Set RUN_METAL_TESTS=1 on a Metal Mac"
)
class MetalTests(unittest.TestCase):
    def test_shapes_and_channels(self):
        rng = np.random.default_rng(94)
        for h, w, oh, ow in [
            (1, 1, 5, 5),
            (3, 7, 6, 8),
            (9, 15, 3, 5),
            (8, 12, 4, 6),
            (31, 19, 13, 17),
        ]:
            frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            for bgr in (False, True):
                g = Geometry.make(h, w, oh, ow, bgr=bgr)
                for dtype, tol in [("float16", 0.0005), ("float32", 0.0002)]:
                    backend = create("metal", frame, g, dtype)
                    expected = reference(frame, g, dtype).astype(np.float32)
                    for variant in VARIANTS:
                        if not g.supports(variant):
                            with self.assertRaises(ValueError):
                                backend.run(variant, 64)
                            continue
                        backend.run(variant, 64)
                        np.testing.assert_allclose(
                            backend.read().astype(np.float32),
                            expected,
                            atol=tol,
                            rtol=0,
                        )


if __name__ == "__main__":
    unittest.main()
