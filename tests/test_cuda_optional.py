"""GPU integration tests run only when the optional backend is requested."""
import os
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ditherpie.dithering_lib import DitherMode, ImageDitherer


@unittest.skipUnless(os.environ.get('DITHER_PIE_CUDA') == '1', 'optional CUDA palette test')
class CudaPaletteTests(unittest.TestCase):
    def test_ordered_and_nearest_outputs_are_byte_identical(self):
        from ditherpie import cuda_palette
        rng = np.random.default_rng(13)
        pixels = rng.integers(0, 256, (512, 512, 4), dtype=np.uint8)
        pixels[:20, :, :3] = 100
        source = Image.fromarray(pixels)
        palette = [(100, 100, 101), (99, 100, 100), (101, 100, 100)]
        palette.extend(map(tuple, rng.integers(0, 256, (29, 3)).tolist()))
        backend = cuda_palette.optional_query
        def checked(*args):
            result = backend(*args)
            self.assertIsNotNone(result, 'CUDA path unavailable')
            return result
        for mode in (DitherMode.NONE, DitherMode.BAYER, DitherMode.BLUE_NOISE):
            ditherer = ImageDitherer(dither_mode=mode, palette=palette)
            with patch.dict(os.environ, DITHER_PIE_CUDA='0'):
                expected = ditherer.apply_dithering(source)
            with patch.object(cuda_palette, 'optional_query', side_effect=checked) as calls:
                result = ditherer.apply_dithering(source)
                self.assertTrue(calls.called)
            self.assertEqual(result.tobytes(), expected.tobytes(), mode.value)
