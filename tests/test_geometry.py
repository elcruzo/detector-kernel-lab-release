import unittest

import numpy as np

from detector_lab.geometry import Geometry, axis, reference


class GeometryTests(unittest.TestCase):
    def test_geometry(self):
        g = Geometry.make(1080, 1920, 640, 640)
        self.assertEqual((g.rh, g.rw, g.top, g.left), (360, 640, 140, 0))
        self.assertTrue(g.aligned)
        self.assertFalse(Geometry.make(2160, 3840, 640, 640).aligned)
        self.assertFalse(Geometry.make(1081, 1921, 640, 640).aligned)
        self.assertEqual(len(g.packed()), 52)

    def test_axis(self):
        result = axis(9, 3)
        np.testing.assert_array_equal(result["base"], [1, 4, 7])
        np.testing.assert_array_equal(result["weight"], [0, 0, 0])
        result = axis(4, 2)
        np.testing.assert_array_equal(result["base"], [0, 2])
        np.testing.assert_array_equal(result["weight"], [0.5, 0.5])

    def test_reference_padding_and_channels(self):
        g = Geometry.make(1, 2, 4, 4)
        frame = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        value = reference(frame, g, "float32")
        self.assertEqual(value.shape, (1, 3, 4, 4))
        np.testing.assert_allclose(value[0, :, 0, 0], np.float32(114 / 255), atol=1e-7)
        np.testing.assert_allclose(
            value[0, :, g.top, 0], np.array([30, 20, 10]) / 255, atol=1e-7
        )

    def test_reject_dimensions(self):
        for dims in [(0, 1, 1, 1), (1, -1, 1, 1), (1, 1, 16385, 1), (True, 1, 1, 1)]:
            with self.assertRaises(ValueError):
                Geometry.make(*dims)


if __name__ == "__main__":
    unittest.main()
