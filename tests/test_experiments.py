"""Determinism, motion, color membership and recipe error handling."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from ditherpie.dithering_lib import DitherMode, ImageDitherer, generate_blue_noise
from ditherpie.experimental_modes import void_cluster
from ditherpie.processing_config import ConfigValidationError
from ditherpie.recipes import normalize, starters
from models.verify_models import verified_path


class ExperimentTests(unittest.TestCase):
    def test_cpu_fallback(self):
        from ditherpie.dithering_lib import _palette_query
        from scipy.spatial import KDTree

        points = np.full((512 * 512, 3), 127, dtype=np.float32)
        tree = KDTree([[0, 0, 0], [255, 255, 255]])
        with (
            patch.dict('os.environ', DITHER_PIE_CUDA='1'),
            patch('ditherpie.cuda_palette.query', side_effect=ImportError),
        ):
            _, ids = _palette_query(tree, points, 2)
        self.assertTrue((ids[:, 0] == 0).all())

    def test_documented_recipe_and_clip(self):
        import json
        from ditherpie.dither_cli import process_single_image
        from ditherpie.processing_config import validate_config

        path = Path(__file__).resolve().parents[1] / 'examples' / 'recipe_dmg.json'
        recipe = normalize(json.loads(path.read_text(encoding='utf-8')))
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'sample.png'
            output = Path(folder) / 'result.png'
            Image.new('RGB', (32, 24), 'white').save(source)
            job = dict(recipe, input=str(source), output=str(output))
            self.assertTrue(process_single_image(validate_config(job, path)))
            with Image.open(output) as image:
                self.assertEqual(image.size, (576, 432))
                self.assertIn(list(image.getpixel((0, 0))), recipe['palette']['colors'])
            with self.assertRaises(ConfigValidationError):
                validate_config(dict(job, clip={'quality': 100}), path)

    def test_invalid_recipe(self):
        for key, value in [
            ('recipe_version', 2),
            ('palette', {'source': 'embedded', 'colors': [[1, 2, 300]]}),
            ('dithering', {'mode': 'bayer', 'parameters': {'size': '1x1'}}),
            ('input', 'unwanted.png'),
        ]:
            job = starters()['Game Boy DMG']
            job[key] = value
            with self.assertRaises(ConfigValidationError):
                normalize(job)

    def test_verified_weights_reject_damage(self):
        with TemporaryDirectory() as tmp, patch.dict('os.environ', DITHER_PIE_WEIGHTS=tmp):
            path = Path(tmp) / 'alias_net.pth'
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                verified_path(path.name)

    def test_blue_noise_stable_ties(self):
        coords = list(np.ndindex((8, 8)))
        np.random.RandomState(42).shuffle(coords)
        chosen = [coords.pop(0)]
        while coords:
            pick = max(coords, key=lambda p: min((p[0] - r) ** 2 + (p[1] - c) ** 2 for r, c in chosen))
            coords.remove(pick)
            chosen.append(pick)
        self.assertEqual(list(generate_blue_noise(8).argsort(axis=None)), [8 * y + x for y, x in chosen])

    def test_seed_and_distribution(self):
        first = void_cluster(23).copy()
        void_cluster.cache_clear()
        np.testing.assert_array_equal(first, void_cluster(23))
        self.assertEqual(len(np.unique(first)), first.size)
        self.assertFalse(np.array_equal(first, void_cluster(24)))

    def test_color_matching_and_motion(self):
        palette = [(0, 0, 0), (255, 255, 255)]
        source = Image.new('RGB', (24, 16), (100, 100, 100))
        for space, level in [('OKLab', 255), ('RGB', 0), ('Linear RGB', 0), ('CIELAB', 0)]:
            match = ImageDitherer(
                dither_mode=DitherMode.COLOR_MATCH, palette=palette, dither_params={'space': space}
            )
            self.assertEqual(match.apply_dithering(source).getpixel((0, 0)), (level,) * 3)
        for strength in (0, 1):
            d = ImageDitherer(
                dither_mode=DitherMode.TEMPORAL, palette=palette, dither_params={'strength': strength}
            )
            a = d.apply_dithering(source)
            d.frame_index = 1
            b = d.apply_dithering(source)
            self.assertEqual(a.tobytes() == b.tobytes(), strength == 0)
            for shift in (0, 1, 12):
                ramp = np.arange(0, 256, 4, dtype=np.uint8)
                image = Image.fromarray(np.tile(np.roll(ramp, shift), (24, 1))).convert('RGB')
                d.frame_index += 1
                result = d.apply_dithering(image)
                self.assertEqual(set(c for _, c in result.getcolors()), set(palette))
            self.assertEqual(
                d.apply_dithering(Image.new('RGB', a.size, 'white')).getpixel((0, 0)), palette[1]
            )
