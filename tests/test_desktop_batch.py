"""Desktop queue safety, supported formats and per-file failures."""

from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PIL import Image

from ditherpie.recipes import starters
from ditherpie.utils import save_image_atomic
from ui.modern.batch import FORMATS, folder_images, plan, process


class DesktopBatchTests(unittest.TestCase):
    def setUp(self):
        files = TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.root = Path(files.name)
        self.source = self.root / 'art.PNG'
        image = Image.new('RGBA', (20, 20), (16, 128, 32, 255))
        image.putpixel((0, 0), (0, 0, 0, 0))
        image.save(self.source)
        self.recipe = starters()['Game Boy DMG']
        self.recipe['pixelization']['enabled'] = False

    def test_batch_still_formats_and_alpha(self):
        expected = None
        for ext in FORMATS.values():
            with self.subTest(extension=ext):
                jobs = plan([self.source], self.root, '_out', ext)
                result = process(jobs, self.recipe, Event(), SimpleQueue())
                self.assertFalse(result[1], result)
                with Image.open(jobs[0][1]) as output:
                    self.assertEqual(output.getpixel((0, 0))[3], 0)
                    if expected is None:
                        expected = output.getpixel((1, 1))
                    self.assertEqual(output.getpixel((1, 1)), expected)

    def test_batch_folder_filter_and_preflight(self):
        folder = self.root / 'nested'
        folder.mkdir()
        (folder / 'hidden.jpg').touch()
        (self.root / 'text.txt').touch()
        (self.root / 'clip.mp4').touch()
        other = self.root / 'art.jpg'
        other.touch()
        self.assertEqual(set(folder_images(self.root)), {self.source, other})
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            plan([self.source, other], self.root, '_dithered')
        with self.assertRaises(ValueError):
            plan([self.source], self.root, '../bad')

    def test_batch_late_collision_does_not_replace(self):
        jobs = plan([self.source], self.root, '_out')
        target = jobs[0][1]

        def competing_save(image, path, **kwargs):
            target.write_bytes(b'existing')
            save_image_atomic(image, path, **kwargs)

        with patch('ditherpie.dither_cli.save_image_atomic', competing_save):
            result = process(jobs, self.recipe, Event(), SimpleQueue())
        self.assertEqual(len(result[1]), 1)
        self.assertEqual(target.read_bytes(), b'existing')

    def test_batch_animated_and_broken_inputs_do_not_block_other_files(self):
        animation = self.root / 'animated.png'
        Image.new('RGB', (5, 5), 'red').save(
            animation, save_all=True, append_images=[Image.new('RGB', (5, 5), 'blue')]
        )
        broken = self.root / 'broken.jpg'
        broken.write_bytes(b'not a JPEG')
        jobs = plan([animation, broken, self.source], self.root, '_processed')
        _, failures, completed = process(jobs, self.recipe, Event(), SimpleQueue())
        self.assertEqual(completed, 3)
        self.assertEqual([i for i, _ in failures], [0, 1])
        self.assertIn('Animated', failures[0][1])
        self.assertEqual([path.exists() for _, path in jobs], [False, False, True])
