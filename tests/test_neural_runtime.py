"""Packaged releases install PyTorch on demand. A source checkout never does."""

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import zipfile

from ditherpie import neural_runtime
from models import download, verify_models

ROOT = Path(__file__).resolve().parents[1]


def wheel(folder, name='ditherpie_fixture'):
    """A minimal installable wheel, so the real pip step runs without a network."""
    path = folder / f'{name}-1.0-py3-none-any.whl'
    info = f'{name}-1.0.dist-info'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(f'{name}/__init__.py', 'VALUE = 7\n')
        archive.writestr(f'{info}/METADATA', f'Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n')
        archive.writestr(f'{info}/WHEEL', 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        archive.writestr(f'{info}/RECORD', '')
    return path


class SourceCheckoutTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('DITHER_PIE_HOME', None)
        os.environ.pop('DITHER_PIE_WEIGHTS', None)

    def test_checkout_installs_nothing_and_keeps_its_weights_folder(self):
        self.assertIsNone(neural_runtime.home())
        self.assertFalse(neural_runtime.installable())
        self.assertIsNone(neural_runtime.installed())
        before = list(sys.path)
        self.assertFalse(neural_runtime.activate())
        self.assertEqual(sys.path, before)
        self.assertIn('requirements.txt', neural_runtime.hint())
        with self.assertRaisesRegex(RuntimeError, 'requirements.txt'):
            neural_runtime.install(lambda *_: None)
        self.assertEqual(verify_models.locations()[0], ROOT / 'models/weights')

    def test_lock_covers_each_release_platform(self):
        lock = json.loads(neural_runtime.LOCK.read_text(encoding='utf-8'))
        self.assertTrue({'windows-x64', 'windows-x64-cuda', 'linux-x64', 'macos-arm64'} <= set(lock['platforms']))
        tags = [entry['tag'] for entry in lock['platforms'].values()]
        self.assertTrue(all(tag.startswith(lock['python'] + '-torch') for tag in tags))
        for key, entry in lock['platforms'].items():
            self.assertEqual('-cu' in entry['tag'], key.endswith('-cuda'))
            items = entry['files']
            names = [item['name'].split('-')[0] for item in items]
            self.assertIn('torch', names)
            self.assertIn('torchvision', names)
            self.assertFalse({'numpy', 'pillow'} & {name.lower() for name in names})
            for item in items:
                self.assertTrue(item['url'].startswith('https://'))
                self.assertEqual(len(item['sha256']), 64)
                self.assertGreater(item['size'], 0)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve() / 'Dither Pie'
        self.home.mkdir()
        self.user = Path(temp.name).resolve() / 'user'
        source = wheel(Path(temp.name))
        self.data = source.read_bytes()
        self.item = dict(
            name=source.name, url='https://example.invalid/' + source.name,
            size=len(self.data), sha256=hashlib.sha256(self.data).hexdigest(),
        )
        key = neural_runtime.platform_key()
        self.lock = dict(python='cp', platforms={
            key: dict(tag='cp-torch1', files=[self.item]),
            key + '-cuda': dict(tag='cp-torch1-cu', files=[self.item, dict(self.item)]),
        })
        self.path = list(sys.path)
        for fixture in (
            patch.dict(os.environ, DITHER_PIE_HOME=str(self.home)),
            patch.object(neural_runtime, '_lock', lambda: self.lock),
            patch.object(neural_runtime, 'CHECK', 'import ditherpie_fixture'),
            patch.object(neural_runtime, 'GPU_CHECK', ''),
            patch.object(neural_runtime, '_nvidia', False),
            patch.object(verify_models, 'user_data', lambda: self.user),
            patch('requests.get'),
        ):
            mock = fixture.start()
            self.addCleanup(fixture.stop)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), self.path))
        self.addCleanup(sys.modules.pop, 'ditherpie_fixture', None)
        os.environ.pop('DITHER_PIE_WEIGHTS', None)
        self.get = mock
        self.response = self.get.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.iter_content.return_value = [self.data]
        self.final = self.home / 'runtime' / 'cp-torch1'
        self.stage = self.home / 'runtime' / 'cp-torch1.partial'

    def test_release_keeps_weights_outside_the_program_folders(self):
        self.assertEqual(verify_models.locations()[:2], [self.home / 'weights', self.user / 'weights'])

    def test_install_publishes_an_importable_runtime(self):
        self.assertTrue(neural_runtime.installable())
        self.assertEqual(neural_runtime.download_size(), len(self.data))
        self.assertFalse(neural_runtime.activate())
        seen = []
        self.assertEqual(neural_runtime.install(lambda *step: seen.append(step)), self.final)
        self.assertEqual(seen[-1][1:], (len(self.data), len(self.data)))
        self.assertFalse(self.stage.exists())
        self.assertEqual(neural_runtime.installed(), self.final)
        self.assertEqual(sys.path[-1], str(self.final))
        import ditherpie_fixture
        self.assertEqual(ditherpie_fixture.VALUE, 7)
        self.assertTrue(neural_runtime.activate())
        self.assertEqual(sys.path.count(str(self.final)), 1)

    def test_runtime_that_does_not_import_is_not_published(self):
        with patch.object(neural_runtime, 'CHECK', 'import ditherpie_missing_module'):
            with self.assertRaisesRegex(RuntimeError, 'ditherpie_missing_module'):
                neural_runtime.install(lambda *_: None)
        self.assertIsNone(neural_runtime.installed())
        self.assertFalse((self.stage / 'site').exists())
        # The verified download is kept, so the retry does not use the network.
        self.get.reset_mock()
        neural_runtime.install(lambda *_: None)
        self.get.assert_not_called()
        self.assertEqual(neural_runtime.installed(), self.final)

    def test_cancel_keeps_the_partial_download_and_resumes(self):
        stop = Event()
        self.response.iter_content.return_value = [self.data[:5], self.data[5:]]
        with self.assertRaises(download.Cancelled):
            neural_runtime.install(lambda _, done, total: stop.set() if done else None, stop)
        self.assertIsNone(neural_runtime.installed())
        self.assertEqual((self.stage / 'wheels' / (self.item['name'] + '.part')).read_bytes(), self.data[:5])
        self.response.status_code = 206
        self.response.headers = {'Content-Range': f'bytes 5-{len(self.data) - 1}/{len(self.data)}'}
        self.response.iter_content.return_value = [self.data[5:]]
        neural_runtime.install(lambda *_: None)
        self.assertEqual(self.get.call_args.kwargs['headers']['Range'], 'bytes=5-')
        self.assertEqual(neural_runtime.installed(), self.final)

    def test_corrupt_download_is_rejected(self):
        self.response.iter_content.return_value = [b'x' * len(self.data)]
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            neural_runtime.install(lambda *_: None)
        self.assertIsNone(neural_runtime.installed())

    def test_read_only_release_folder_uses_the_user_folder(self):
        (self.home / 'runtime').write_text('not a writable directory')
        self.assertEqual(neural_runtime.destination(), self.user / 'runtime')
        self.assertEqual(neural_runtime.install(lambda *_: None), self.user / 'runtime' / 'cp-torch1')

    def test_gpu_build_is_offered_only_with_an_nvidia_gpu_and_replaces_the_cpu_build(self):
        self.assertFalse(neural_runtime.gpu_offered())
        neural_runtime.install(lambda *_: None)
        with patch.object(neural_runtime, '_nvidia', True):
            self.assertTrue(neural_runtime.gpu_offered())
            self.assertEqual(neural_runtime.download_size(True), 2 * len(self.data))
            self.assertIsNone(neural_runtime.installed(True))
            gpu = neural_runtime.install(lambda *_: None, gpu=True)
        self.assertEqual(gpu, self.home / 'runtime' / 'cp-torch1-cu')
        self.assertEqual(neural_runtime.installed(), gpu)
        self.assertFalse(self.final.exists())
        self.assertEqual([item for item in sys.path if 'cp-torch1' in item], [str(gpu)])

    def test_gpu_build_that_cannot_use_the_gpu_is_not_published(self):
        with patch.object(neural_runtime, 'GPU_CHECK', '; assert False, "PyTorch cannot use this NVIDIA GPU."'):
            with self.assertRaisesRegex(RuntimeError, '^PyTorch cannot use this NVIDIA GPU'):
                neural_runtime.install(lambda *_: None, gpu=True)
        self.assertIsNone(neural_runtime.installed())

    def test_other_python_version_or_platform_cannot_install(self):
        with patch.object(neural_runtime, 'platform_key', return_value='plan9-vax'):
            self.assertFalse(neural_runtime.installable())
        self.assertIn('--download-models', neural_runtime.hint())


if __name__ == '__main__':
    unittest.main()
