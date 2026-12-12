from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from color_tools import coordinates, load_colors, save_colors, usage
from ui.modern.viewer import Pyramid


class ColorToolsTests(unittest.TestCase):
    def test_formats(self):
        colors = [(1, 2, 3), (255, 33, 0)]
        with tempfile.TemporaryDirectory() as d:
            for ext in ('hex','png','act','gpl'):
                path = Path(d)/('palette.'+ext)
                save_colors(path, colors)
                self.assertEqual(load_colors(path), colors)

    def test_reference_red(self):
        np.testing.assert_allclose(coordinates([255,0,0]), [.627955,.224863,.125846], atol=.00001)
        np.testing.assert_allclose(coordinates([255,0,0], 'CIELAB'), [53.24,80.09,67.2], atol=.01)

    def test_usage(self):
        im = Image.new('RGBA', (2,1))
        im.putpixel((0,0), (255,255,255,128))
        np.testing.assert_array_equal(usage(im, [(0,0,0),(255,255,255)]), [0,100])

    def test_odd_pyramid(self):
        im = Image.new('RGB', (3041,2077), 'red')
        tile = Pyramid().tile(im, (0,0,*im.size), (200,100))
        self.assertEqual(tile.getpixel((0,0)), (255,0,0))
