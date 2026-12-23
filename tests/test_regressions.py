"""Behavioral baseline for refactoring; run with unittest discovery."""

import json
import logging
import os
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from ditherpie import dither_cli as cli
from ditherpie.dithering_lib import DitherMode, ImageDitherer, ColorReducer
from ditherpie.video_processor import pixelize_regular, _process_single_frame


class ImageProcessingTests(unittest.TestCase):
    def setUp(self):
        self.palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        self.pixels = np.random.RandomState(42).randint(0, 256, (8, 8, 4)).astype(np.uint8)
        self.pixels[..., 3] = np.tile([0, 32, 64, 128, 192, 254, 255, 255], (8, 1))

    def test_all_modes_preserve_dimensions_alpha_and_palette(self):
        for mode in DitherMode:
            with self.subTest(mode=mode.value):
                params = {'size': 4} if mode == DitherMode.BLUE_NOISE else {}
                result = ImageDitherer(palette=self.palette, dither_mode=mode,
                                       dither_params=params).apply_dithering(Image.fromarray(self.pixels))
                self.assertEqual(result.size, (8, 8))
                self.assertEqual(result.mode, 'RGBA')
                np.testing.assert_array_equal(np.array(result)[..., 3], self.pixels[..., 3])
                colors = set(map(tuple, np.array(result)[..., :3].reshape(-1, 3)))
                self.assertTrue(colors.issubset(set(self.palette)), mode.value)

    def test_no_dither_uses_nearest_palette_color(self):
        source = Image.new('RGB', (3, 2), (240, 5, 10))
        result = ImageDitherer(palette=self.palette, dither_mode=DitherMode.NONE).apply_dithering(source)
        self.assertEqual(set(map(tuple, np.array(result).reshape(-1, 3))), {(255, 0, 0)})

    def test_mask_excludes_hidden_colors_from_palette(self):
        source = Image.new('RGB', (2, 1))
        source.putdata([(255, 0, 0), (0, 255, 0)])
        palette = ColorReducer.reduce_colors(source, 2, mask=np.array([[True, False]]))
        self.assertIn((255, 0, 0), palette)
        self.assertNotIn((0, 255, 0), palette)

    def test_tiny_palette_does_not_invent_black_or_exceed_visible_pixels(self):
        source = Image.new('RGB', (2, 1), 'red')
        source.putpixel((1, 0), (0, 255, 0))
        for reducer in (ColorReducer.reduce_colors, ColorReducer.generate_kmeans_palette):
            with self.subTest(reducer=reducer.__name__):
                self.assertEqual(reducer(source, 16, mask=np.array([[True, False]])), [(255, 0, 0)])

    def test_median_cut_honors_non_power_of_two_counts(self):
        source = Image.fromarray(self.pixels[:, :, :3])
        for count in (1, 3, 5, 15, 32):
            self.assertEqual(len(ColorReducer.reduce_colors(source, count)), count)

    def test_kmeans_sampling_is_repeatable(self):
        source = Image.fromarray(np.random.default_rng(1).integers(0, 256, (110, 110, 3), dtype=np.uint8))
        self.assertEqual(ColorReducer.generate_kmeans_palette(source, 4),
                         ColorReducer.generate_kmeans_palette(source, 4))

    def test_regular_pixelization_preserves_sampled_alpha(self):
        source = Image.fromarray(self.pixels)
        result = pixelize_regular(source, 4)
        self.assertEqual(result.mode, 'RGBA')
        np.testing.assert_array_equal(np.array(result),
                                      np.array(source.resize((4, 4), Image.Resampling.NEAREST)))

    def test_frame_worker_matches_image_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = Path(directory) / 'frame.png'
            source = Image.fromarray(self.pixels[..., :3])
            source.save(frame)
            ditherer = ImageDitherer(palette=self.palette)
            expected = ditherer.apply_dithering(pixelize_regular(source, 4))
            self.assertTrue(_process_single_frame(frame, ditherer, 'regular', 4))
            with Image.open(frame) as actual:
                np.testing.assert_array_equal(np.array(actual), np.array(expected))

    def test_frame_worker_reports_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(_process_single_frame(Path(directory) / 'missing.png', ImageDitherer()))

    def test_frame_worker_runs_in_spawned_process(self):
        # Windows spawns fresh interpreters, so imports and pickling must work.
        with tempfile.TemporaryDirectory() as directory:
            frame = Path(directory) / 'frame.png'
            Image.new('RGB', (4, 4), (255, 0, 0)).save(frame)
            with get_context('spawn').Pool(1) as pool:
                task = pool.apply_async(_process_single_frame,
                                        (frame, ImageDitherer(palette=self.palette)))
                self.assertTrue(task.get(timeout=60))
            with Image.open(frame) as result:
                self.assertEqual(result.getpixel((0, 0)), (255, 0, 0))


class ConfigurationAndCLITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / 'source.png'
        Image.new('RGBA', (8, 8), (210, 20, 30, 128)).save(self.source)
        self.config_path = self.root / 'settings.json'
        self.log_patch = patch.object(cli, 'logger', logging.getLogger('tests'))
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)

    def config(self, **overrides):
        return cli.validate_config(dict(input='source.png', output='result.png', **overrides), self.config_path)

    def test_defaults_and_relative_paths(self):
        config = self.config()
        self.assertEqual(config['input'], str(self.source.resolve()))
        self.assertEqual(config['output'], str((self.root / 'result.png').resolve()))
        self.assertFalse(config['pixelization']['enabled'])
        self.assertEqual(config['dithering']['mode'], 'bayer')
        self.assertEqual(config['palette']['num_colors'], 16)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(cli.ConfigValidationError):
            self.config(dithering={'mode': 'nonexistent'})

    def test_invalid_json_has_validation_error(self):
        self.config_path.write_text('{invalid', encoding='utf-8')
        with self.assertRaises(cli.ConfigValidationError):
            cli.load_config(self.config_path)

    def test_load_config_and_detect_modes(self):
        self.config_path.write_text(json.dumps({'input': 'source.png', 'output': 'result.png'}), encoding='utf-8')
        self.assertEqual(cli.load_config(self.config_path)['input'], str(self.source.resolve()))
        self.assertEqual(cli.detect_mode(self.source), 'image')
        self.assertEqual(cli.detect_mode(self.root / 'movie.MP4'), 'video')
        self.assertEqual(cli.detect_mode(self.root), 'folder')

    def test_cli_image_preserves_alpha_and_applies_resize(self):
        config = self.config(pixelization={'enabled': True, 'max_size': 4},
                             dithering={'enabled': False},
                             final_resize={'enabled': True, 'multiplier': 3})
        self.assertTrue(cli.process_single_image(config))
        with Image.open(config['output']) as result:
            self.assertEqual(result.size, (12, 12))
            self.assertEqual(result.mode, 'RGBA')
            self.assertEqual(result.getpixel((0, 0)), (210, 20, 30, 128))

    def test_cli_refuses_loss_of_transparency(self):
        config = self.config(dithering={'enabled': False})
        config['output'] = str(self.root / 'result.jpg')
        self.assertFalse(cli.process_single_image(config))
        self.assertFalse(Path(config['output']).exists())


class NeuralCacheTests(unittest.TestCase):
    def test_failed_model_load_can_retry_and_success_is_reused(self):
        from ditherpie.pixelization import NeuralPixelizer
        model = Mock()
        model.return_value.load.side_effect = [RuntimeError('missing weights'), None]
        with patch.dict(sys.modules, {'torch': Mock(), 'models.pixelization': Mock(Model=model)}), \
             patch.object(NeuralPixelizer, '_instances', {}):
            with self.assertRaisesRegex(RuntimeError, 'missing weights'):
                NeuralPixelizer('cpu')
            first = NeuralPixelizer('cpu')
            self.assertIs(first, NeuralPixelizer('cpu'))
            self.assertEqual(model.call_count, 2)


class EntryPointTests(unittest.TestCase):
    def run_cli(self, option):
        root = Path(__file__).resolve().parents[1]
        return subprocess.run([sys.executable, '-X', 'utf8', 'dither_pie.py', option], cwd=root,
                              capture_output=True, text=True, encoding='utf-8',
                              errors='replace', timeout=60, check=True)

    def test_redirected_help_with_legacy_windows_encoding(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, 'dither_pie.py', '--help'], cwd=root,
                                env=dict(os.environ, PYTHONIOENCODING='cp1252'),
                                capture_output=True, timeout=60, check=True)
        self.assertIn('--example-config', result.stdout.decode('utf-8'))

    def test_example_config_is_clean_json(self):
        config = json.loads(self.run_cli('--example-config').stdout)
        self.assertEqual(config['dithering']['mode'], 'bayer')

    def test_help_loads_without_launching_gui(self):
        self.assertIn('--example-config', self.run_cli('--help').stdout)


class NeuralMemoryTests(unittest.TestCase):
    def test_cpu_run_larger_than_free_memory_is_refused_with_a_size_that_fits(self):
        from ditherpie import pixelization

        gib = 2 ** 30
        pixelization.check_memory(1920, 1080, 128, 8 * gib)
        pixelization.check_memory(1920, 1080, 640, None)
        with self.assertRaisesRegex(MemoryError, r'at 640 needs about 28 GB.* 8.0 GB is free.*edge of (\d+) or less') as caught:
            pixelization.check_memory(1920, 1080, 640, 8 * gib)
        fits = int(str(caught.exception).split('edge of ')[1].split()[0])
        pixelization.check_memory(1920, 1080, fits, 8 * gib)
        with self.assertRaises(MemoryError):
            pixelization.check_memory(1080, 1920, fits + 16, 8 * gib)
        with self.assertRaisesRegex(MemoryError, 'Close other programs'):
            pixelization.check_memory(1920, 1080, 640, gib // 1000)
        available = pixelization.free_memory()
        self.assertTrue(available is None or available > 0)

    def test_each_device_uses_its_own_memory_check(self):
        from PIL import Image
        from ditherpie import pixelization

        image = Image.new('RGB', (64, 36))
        for device, expected in (('cpu', (1, 0)), ('cuda', (0, 1)), ('mps', (0, 0))):
            pixelizer = object.__new__(pixelization.NeuralPixelizer)
            pixelizer._device = device
            pixelizer._model = Mock()
            pixelizer._model.pixelize_image.return_value = image
            fake = Mock(resized=lambda picture, size: picture)  # The real module imports PyTorch.
            with patch.object(pixelization, 'check_memory') as cpu, \
                    patch.object(pixelization, 'check_gpu_memory') as gpu, \
                    patch.dict(sys.modules, {'models.pixelization': fake}):
                pixelizer.pixelize(image, 8)
            self.assertEqual((cpu.call_count, gpu.call_count), expected)

    def test_gpu_check_counts_video_memory_and_suggests_a_size_that_stays_on_the_gpu(self):
        from ditherpie import pixelization

        gib = 2 ** 30
        torch = Mock()
        torch.cuda.mem_get_info.return_value = (4 * gib, 6 * gib)
        with patch.dict(sys.modules, {'torch': torch}), patch.object(pixelization, 'free_memory', return_value=2 * gib):
            pixelization.check_gpu_memory(1920, 1080, 192)
            with self.assertRaisesRegex(MemoryError, r'on the GPU. 4.0 GB of video memory is free. Try a shorter edge of (\d+)') as caught:
                pixelization.check_gpu_memory(1920, 1080, 640)
            fits = int(str(caught.exception).split('edge of ')[1].split()[0])
            self.assertLessEqual((fits * 4) ** 2 * 16 / 9 / 1e6 * pixelization.GPU_GIB_PER_MEGAPIXEL, 4)
            self.assertGreater(fits, 150)


if __name__ == '__main__':
    unittest.main()
