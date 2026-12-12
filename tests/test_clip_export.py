import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from ditherpie.clip_export import Clip
from ditherpie.video_processor import VideoProcessor


class AnimationTests(unittest.TestCase):
    def test_segment_with_alpha_and_variable_delays(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            source = folder / 'source.gif'
            frames = []
            for c in ('red', 'green', 'blue'):
                image = Image.new('RGBA', (11, 9), c)
                image.putpixel((0, 0), (0, 0, 0, 0))
                frames.append(image)
            frames[0].save(
                source, save_all=True, append_images=frames[1:], duration=[40, 80, 120], disposal=2
            )
            for ext in ('gif', 'webp', 'apng', 'frames'):
                target = folder / ('out.' + ext)
                self.assertTrue(
                    VideoProcessor(1).process_video_streaming(
                        source, target, None, clip=Clip(0.04, 0.22)
                    ),
                    ext,
                )
                if ext == 'frames':
                    self.assertEqual(json.loads((target / 'durations_ms.json').read_text()), [80, 100])
                else:
                    with Image.open(target) as result:
                        self.assertEqual(result.n_frames, 2)
                        self.assertEqual(result.convert('RGBA').getpixel((0, 0))[3], 0)
                        self.assertEqual(result.size, (11, 9))

    def test_reject_bad_clip(self):
        with self.assertRaises(ValueError):
            Clip(2, 1)
        with self.assertRaises(ValueError):
            Clip(codec='bad')
