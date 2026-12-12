from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from ditherpie.color_tools import coordinates, load_colors, save_colors, usage
from ui.modern.viewer import Pyramid


class ColorToolsTests(unittest.TestCase):
    def test_batch_safety(self):
        from ui.modern.batch import plan, process
        from queue import SimpleQueue
        from threading import Event
        from ditherpie.recipes import starters

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sample.png'
            Image.new('RGB', (16, 16), 'red').save(p)
            with self.assertRaises(ValueError):
                plan([p, p.with_suffix('.bmp')], d, '_out')
            jobs = plan([p], d, '_out')
            event = Event()
            event.set()
            job = starters()['Game Boy DMG']
            process(jobs, job, event, SimpleQueue())
            self.assertFalse(jobs[0][1].exists())
            event.clear()
            self.assertFalse(process(jobs, job, event, SimpleQueue())[1])
            self.assertTrue(jobs[0][1].exists())
            with self.assertRaises(ValueError):
                plan([p], d, '_out')

    def test_formats(self):
        colors = [(1, 2, 3), (255, 33, 0)]
        with tempfile.TemporaryDirectory() as d:
            for ext in ('hex', 'png', 'act', 'gpl'):
                path = Path(d) / ('palette.' + ext)
                save_colors(path, colors)
                self.assertEqual(load_colors(path), colors)

    def test_reference_red(self):
        np.testing.assert_allclose(
            coordinates([255, 0, 0]), [0.627955, 0.224863, 0.125846], atol=0.00001
        )
        np.testing.assert_allclose(coordinates([255, 0, 0], 'CIELAB'), [53.24, 80.09, 67.2], atol=0.01)

    def test_usage(self):
        im = Image.new('RGBA', (2, 1))
        im.putpixel((0, 0), (255, 255, 255, 128))
        np.testing.assert_array_equal(usage(im, [(0, 0, 0), (255, 255, 255)]), [0, 100])

    def test_odd_pyramid(self):
        im = Image.new('RGB', (3041, 2077), 'red')
        tile = Pyramid().tile(im, (0, 0, *im.size), (200, 100))
        self.assertEqual(tile.getpixel((0, 0)), (255, 0, 0))
