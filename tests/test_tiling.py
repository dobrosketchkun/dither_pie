"""Texture preview raster and clipping checks."""

import unittest
from unittest.mock import patch

from PIL import Image

from ui.modern.tiling import repeat_region


class TileTests(unittest.TestCase):
    def test_tile_clipping_preserves_alpha_and_edges(self):
        source = Image.new('RGBA', (3, 2))
        source.putdata([(n * 31, 0, 0, n * 51) for n in range(6)])
        for period in ((3, 2), (7, 5), (2, 1)):
            tile = source.resize(period, Image.Resampling.NEAREST)
            w, h = period
            for box in [(0, 0, 3 * w, 3 * h), (w - 1, h - 1, 2 * w + 1, 2 * h + 1)]:
                raster = repeat_region(source, period, box)
                self.assertEqual(raster.size, (box[2] - box[0], box[3] - box[1]))
                for y in range(raster.height):
                    for x in range(raster.width):
                        self.assertEqual(
                            raster.getpixel((x, y)), tile.getpixel(((x + box[0]) % w, (y + box[1]) % h))
                        )

    def test_tile_deep_zoom_and_reuse(self):
        source = Image.new('RGB', (128, 128), 'red')
        with patch.object(source, 'resize', wraps=source.resize) as resize:
            repeat_region(source, (32, 32), (0, 0, 160, 160))
            self.assertEqual(resize.call_count, 1)
            resize.reset_mock()
            edge = 1_000_000
            raster = repeat_region(source, (edge, edge), (edge - 5, edge - 3, edge + 5, edge + 3))
            self.assertEqual(raster.size, (10, 6))
            self.assertTrue(all(call.args[0] == (5, 3) for call in resize.call_args_list))
