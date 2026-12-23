"""The new-version notice exists only in packaged releases."""

import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from ditherpie import updates


class Reply:
    def __init__(self, url, headers=None):
        self.url, self.headers = url, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class UpdateTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.version = Path(folder.name, 'VERSION')
        for item in (patch.dict(os.environ, DITHER_PIE_HOME=folder.name),
                     patch.object(updates, 'VERSION', self.version)):
            item.start()
            self.addCleanup(item.stop)

    def latest(self, tag, size='1000'):
        def reply(request, timeout):
            self.assertEqual(request.get_method(), 'HEAD')
            if request.full_url == updates.PAGE:
                return Reply(f'https://github.com/{updates.REPO}/releases/tag/{tag}')
            self.assertEqual(request.full_url, f'{updates.FILES}/{tag}/{updates.ARCHIVE[0]}')
            if size is None:
                raise OSError('404')
            return Reply(request.full_url, {'Content-Length': size})
        return patch.object(updates, 'urlopen', side_effect=reply)

    def test_checkout_never_asks(self):
        self.version.write_text('v1.0.0\n')
        del os.environ['DITHER_PIE_HOME']
        with patch.object(updates, 'urlopen') as urlopen:
            self.assertIsNone(updates.newer())
        urlopen.assert_not_called()

    def test_untagged_build_never_asks(self):
        self.version.write_text('v1.0.0-3-g5faf284\n')
        with patch.object(updates, 'urlopen') as urlopen:
            self.assertIsNone(updates.newer())
        urlopen.assert_not_called()

    def test_reports_only_a_newer_release(self):
        self.version.write_text('v1.9.0\n')
        for tag, expected in [('v1.10.0', 'v1.10.0'), ('v2.0', 'v2.0'), ('v1.9.0', None),
                              ('v1.8.5', None), ('nightly', None), ('releases', None)]:
            with self.latest(tag):
                self.assertEqual(updates.newer(), expected, tag)
                self.assertEqual(updates.can_install(), bool(expected), tag)

    def test_release_without_this_platforms_archive_only_opens_the_page(self):
        self.version.write_text('v1.0.0\n')
        with self.latest('v1.0.1', size=None):
            self.assertEqual(updates.newer(), 'v1.0.1')
        self.assertFalse(updates.can_install())

    def test_network_failure_is_silent(self):
        self.version.write_text('v1.0.0\n')
        with patch.object(updates, 'urlopen', side_effect=OSError('offline')):
            self.assertIsNone(updates.newer())


class InstallTests(unittest.TestCase):
    """The whole cycle on a small stand-in release: unpack beside, swap, keep user files, clean."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.top = root / 'installed' / ('DitherPie.app/Contents' if updates.MAC else 'DitherPie')
        self.base = updates._inner(self.top)
        self.tree(self.top, 'v1.0.0')
        (self.base / 'config.json').write_text('mine')
        (self.base / 'weights').mkdir()
        (self.base / 'weights/model.pth').write_text('weights')
        name, inside = updates.ARCHIVE
        self.tree(root / 'new' / inside, 'v1.1.0')
        self.archive = root / name
        if name.endswith('.zip'):
            with zipfile.ZipFile(self.archive, 'w') as archive:
                for path in (root / 'new').rglob('*'):
                    archive.write(path, path.relative_to(root / 'new').as_posix())
        else:
            with tarfile.open(self.archive, 'w:gz') as archive:
                archive.add(root / 'new' / inside, inside)
        release = dict(tag='v1.1.0', size=self.archive.stat().st_size)
        for item in (patch.dict(os.environ, DITHER_PIE_HOME=str(self.base)),
                     patch.object(updates, 'VERSION', self.base / 'VERSION'),
                     patch.dict(updates._release, release, clear=True),
                     patch.object(updates, '_fetch', return_value=b'0f0f  ' + name.encode()),
                     patch('models.download._transfer', self.transfer)):
            item.start()
            self.addCleanup(item.stop)

    def tree(self, top, tag):
        base = updates._inner(top)
        for name, text in [(updates.PYTHON, 'python ' + tag), ('app/tools/launch.py', 'app ' + tag),
                           ('VERSION', tag + '\n')]:
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            (base / name).write_text(text)
        (top / 'launcher').write_text('launcher ' + tag)
        (base / f'app/only-in-{tag}.py').write_text('')

    def transfer(self, name, folder, progress, stop, url, total, sha256):
        self.assertEqual((url, total, sha256),
                         (f'{updates.FILES}/v1.1.0/{name}', self.archive.stat().st_size, '0f0f'))
        shutil.copyfile(self.archive, folder / name)

    def install(self):
        # The real swap script. The stand-in release has no launcher of that name to start.
        subprocess.run(updates.swap_command(2 ** 22 + 1), check=True, timeout=120)

    def test_downloads_installs_keeps_user_files_and_cleans(self):
        self.assertTrue(updates.can_install())
        self.assertIsNone(updates.pending())
        updates.download(lambda *_: None)
        self.assertEqual(updates.pending(), 'v1.1.0')
        self.assertFalse((self.base / 'update.part').exists())
        self.assertEqual(updates.current(), 'v1.0.0')
        self.install()
        self.assertFalse((self.base / 'DitherPie.error.txt').exists())
        self.assertEqual(updates.current(), 'v1.1.0')
        self.assertIsNone(updates.pending())
        self.assertEqual((self.base / updates.PYTHON).read_text(), 'python v1.1.0')
        self.assertEqual((self.top / 'launcher').read_text(), 'launcher v1.1.0')
        self.assertTrue((self.base / 'app/only-in-v1.1.0.py').exists())
        self.assertFalse((self.base / 'app/only-in-v1.0.0.py').exists())
        self.assertEqual((self.base / 'config.json').read_text(), 'mine')
        self.assertEqual((self.base / 'weights/model.pth').read_text(), 'weights')
        updates.clean()
        self.assertEqual(sorted(path.name for path in self.base.iterdir() if path.is_dir()),
                         ['app', 'python', 'weights'])

    def test_failed_install_restores_the_old_release_and_is_not_retried(self):
        updates.download(lambda *_: None)
        shutil.rmtree(updates._inner(self.base / 'update') / 'app')
        self.install()
        self.assertIn('not installed', (self.base / 'DitherPie.error.txt').read_text())
        self.assertEqual(updates.current(), 'v1.0.0')
        self.assertEqual((self.base / updates.PYTHON).read_text(), 'python v1.0.0')
        self.assertTrue((self.base / 'app/only-in-v1.0.0.py').exists())
        self.assertIsNone(updates.pending())

    def test_incomplete_or_wrong_download_is_not_staged(self):
        (self.archive.parent / 'new' / updates.ARCHIVE[1]).joinpath(
            *(['Resources'] if updates.MAC else []), 'VERSION').write_text('v1.0.5\n')
        if self.archive.name.endswith('.zip'):
            with zipfile.ZipFile(self.archive, 'w') as archive:
                for path in (self.archive.parent / 'new').rglob('*'):
                    archive.write(path, path.relative_to(self.archive.parent / 'new').as_posix())
        else:
            with tarfile.open(self.archive, 'w:gz') as archive:
                archive.add(self.archive.parent / 'new' / updates.ARCHIVE[1], updates.ARCHIVE[1])
        updates._release['size'] = self.archive.stat().st_size
        with self.assertRaises(ValueError):
            updates.download(lambda *_: None)
        self.assertIsNone(updates.pending())

    def test_no_install_without_an_archive_for_this_release(self):
        del updates._release['size']
        self.assertFalse(updates.can_install())


if __name__ == '__main__':
    unittest.main()
