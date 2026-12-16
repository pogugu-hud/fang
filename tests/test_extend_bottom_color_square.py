"""Run from the plugin root with python -m unittest discover -s tests -v."""
import unittest

import torch

from extend_bottom_color_square import SkyExtendBottomColorSquare
from square_to_2to1_white_pad import SkySquareTo2To1WhitePad


class ExtendSkyTests(unittest.TestCase):
    def setUp(self):
        self.node = SkyExtendBottomColorSquare()

    def test_preserve_2048_wide_and_feed_white_pad(self):
        for height in (1152, 1024):
            with self.subTest(height=height):
                sky = torch.rand(1, height, 2048, 3)
                reference = sky.clone()
                square, = self.node.extend(sky, blur_radius=50, blend_height=100)
                self.assertEqual(square.shape, (1, 2048, 2048, 3))
                self.assertTrue(torch.equal(square[:, :height], reference))
                self.assertTrue(torch.equal(square[:, height], reference[:, -1]))
                self.assertTrue(torch.equal(square[:, height + 99], square[:, -1]))
                self.assertFalse(torch.equal(square[:, -1], reference[:, -1]))
                padded, = SkySquareTo2To1WhitePad().pad(square)
                self.assertEqual(padded.shape, (1, 2048, 4096, 3))
                self.assertTrue(torch.equal(padded[:, :, 1024:3072], square))
                self.assertTrue((padded[:, :, :1024] == 1).all())
                self.assertTrue((padded[:, :, 3072:] == 1).all())

    def test_previous_model_size_fills_1024_rows_before_extension(self):
        sky = torch.linspace(-1, 2, 887).view(1, 887, 1, 1).expand(1, 887, 1774, 1)
        square, = self.node.extend(sky, blur_radius=0)
        self.assertEqual(square.shape, (1, 2048, 2048, 1))
        self.assertLess(square[0, 1022, 0, 0], 2)
        self.assertTrue((square[:, 1023:] == 2).all())
        self.assertEqual(square[0, 0, 0, 0], -1)

    def test_no_blur_preserves_edges_and_batch(self):
        sky = torch.rand(2, 1152, 2048, 1, dtype=torch.float16)
        square, = self.node.extend(sky, blur_radius=0)
        self.assertEqual(square.dtype, sky.dtype)
        self.assertEqual(square.device, sky.device)
        self.assertTrue(torch.equal(square[:, 1152:], sky[:, -1:].expand(-1, 896, -1, -1)))

    def test_square_and_portrait(self):
        square = torch.zeros(1, 2048, 2048, 1)
        self.assertIs(self.node.extend(square)[0], square)
        with self.assertRaisesRegex(ValueError, "landscape"):
            self.node.extend(torch.zeros(1, 5, 4, 3))


if __name__ == "__main__":
    unittest.main()
