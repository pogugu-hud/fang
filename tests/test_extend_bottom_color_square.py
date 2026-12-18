"""Run from the plugin root with python -m unittest discover -s tests -v."""
import unittest

import torch

from extend_bottom_color_square import SkyExtendBottomColorSquare
from square_to_2to1_white_pad import SkySquareTo2To1WhitePad


class ExtendSkyTests(unittest.TestCase):
    def setUp(self):
        self.node = SkyExtendBottomColorSquare()

    def test_default_skips_eight_rows_and_feeds_white_pad(self):
        kind, config = self.node.INPUT_TYPES()["optional"]["skip_bottom_pixels"]
        self.assertEqual((kind, config["default"], config["min"]), ("INT", 8, 0))
        for height in (1152, 1024):
            with self.subTest(height=height):
                sky = torch.rand(1, height, 2048, 3)
                sky[:, -8:] = 0
                reference = sky.clone()
                square, = self.node.extend(sky, blur_radius=50, blend_height=100)
                kept = height - 8
                self.assertEqual(square.shape, (1, 2048, 2048, 3))
                self.assertTrue(torch.equal(sky, reference))
                self.assertTrue(torch.equal(square[:, :kept], reference[:, :kept]))
                self.assertTrue(torch.equal(square[:, kept], reference[:, kept - 1]))
                self.assertTrue(torch.equal(square[:, kept + 99], square[:, -1]))
                self.assertFalse(torch.equal(square[:, -1], reference[:, kept - 1]))
                padded, = SkySquareTo2To1WhitePad().pad(square)
                self.assertEqual(padded.shape, (1, 2048, 4096, 3))
                self.assertTrue(torch.equal(padded[:, :, 1024:3072], square))
                self.assertTrue((padded[:, :, :1024] == 1).all())
                self.assertTrue((padded[:, :, 3072:] == 1).all())

    def test_skip_zero_preserves_all_source_rows(self):
        sky = torch.rand(1, 1152, 2048, 3)
        square, = self.node.extend(sky, blur_radius=50, blend_height=100, skip_bottom_pixels=0)
        self.assertTrue(torch.equal(square[:, :1152], sky))
        self.assertTrue(torch.equal(square[:, 1152], sky[:, -1]))
        self.assertTrue(torch.equal(square[:, 1251], square[:, -1]))

    def test_previous_model_size_fills_1024_rows_with_skip_zero(self):
        sky = torch.linspace(-1, 2, 887).view(1, 887, 1, 1).expand(1, 887, 1774, 1)
        square, = self.node.extend(sky, blur_radius=0, skip_bottom_pixels=0)
        self.assertEqual(square.shape, (1, 2048, 2048, 1))
        self.assertLess(square[0, 1022, 0, 0], 2)
        self.assertTrue((square[:, 1023:] == 2).all())
        self.assertEqual(square[0, 0, 0, 0], -1)

    def test_skip_source_pixels_before_proportional_resize(self):
        sky = torch.rand(1, 56, 128, 1)
        sky[:, -3:] = -10
        actual, = self.node.extend(sky, skip_bottom_pixels=3)
        expected, = self.node.extend(sky[:, :-3], skip_bottom_pixels=0)
        self.assertTrue(torch.equal(actual, expected))

    def test_no_blur_preserves_edges_and_batch(self):
        sky = torch.rand(2, 1152, 2048, 1, dtype=torch.float16)
        square, = self.node.extend(sky, blur_radius=0, skip_bottom_pixels=2)
        self.assertEqual(square.dtype, sky.dtype)
        self.assertEqual(square.device, sky.device)
        self.assertTrue(torch.equal(square[:, 1150:], sky[:, -3:-2].expand(-1, 898, -1, -1)))

    def test_skip_always_keeps_one_row(self):
        sky = torch.rand(1, 3, 2048, 1)
        square, = self.node.extend(sky, blur_radius=0)
        self.assertTrue(torch.equal(square, sky[:, :1].expand_as(square)))
        with self.assertRaisesRegex(ValueError, "skip_bottom_pixels"):
            self.node.extend(sky, skip_bottom_pixels=-1)

    def test_square_and_portrait(self):
        square = torch.zeros(1, 2048, 2048, 1)
        self.assertIs(self.node.extend(square)[0], square)
        with self.assertRaisesRegex(ValueError, "landscape"):
            self.node.extend(torch.zeros(1, 5, 4, 3))


if __name__ == "__main__":
    unittest.main()
