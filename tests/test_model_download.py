"""Small in-memory fixtures exercise the real model installer without network access."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from models import download, verify_models


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        env = patch.dict(os.environ, DITHER_PIE_WEIGHTS=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.name = 'alias_net.pth'
        self.target = self.folder / self.name
        self.partial = self.target.with_suffix('.pth.part')
        self.data = b'checkpoint'
        for mapping, value in (
            (verify_models.SIZES, len(self.data)),
            (verify_models.SHA256, hashlib.sha256(self.data).hexdigest()),
        ):
            fixture = patch.dict(mapping, {self.name: value}, clear=True)
            fixture.start()
            self.addCleanup(fixture.stop)
        http = patch('requests.get')
        self.get = http.start()
        self.addCleanup(http.stop)
        self.response = self.get.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.iter_content.return_value = [self.data]

    def install(self, progress=None, stop=None):
        download.download(
            verify_models.missing_models(), verify_models.destination(), progress or Mock(), stop
        )

    def test_install_then_reuse_offline(self):
        self.install()
        self.assertEqual(verify_models.verified_path(self.name), self.target)
        self.install()
        self.get.assert_called_once()
        self.assertEqual(list(self.folder.iterdir()), [self.target])

    def test_corrupt_response_preserves_existing_file(self):
        self.target.write_bytes(b'old')
        self.response.iter_content.return_value = [b'x' * len(self.data)]
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.install()
        self.assertEqual(self.target.read_bytes(), b'old')
        self.assertEqual(list(self.folder.iterdir()), [self.target])

    def test_cancel_and_resume(self):
        stop = Event()
        self.response.iter_content.return_value = [self.data[:3], self.data[3:]]
        with self.assertRaises(download.Cancelled):
            self.install(lambda _, done, total: stop.set() if done else None, stop)
        self.assertEqual(self.partial.read_bytes(), self.data[:3])
        self.assertFalse(self.target.exists())
        self.response.status_code = 206
        self.response.headers = {'Content-Range': 'bytes 3-9/10'}
        self.response.iter_content.return_value = [self.data[3:]]
        self.install()
        self.assertEqual(self.get.call_args.kwargs['headers']['Range'], 'bytes=3-')
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertFalse(self.partial.exists())

    def test_truncated_transfer_and_ignored_range(self):
        self.response.iter_content.return_value = [self.data[:4]]
        with self.assertRaisesRegex(OSError, 'Incomplete'):
            self.install()
        self.assertFalse(self.target.exists())
        self.response.iter_content.return_value = [self.data]
        self.install()
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_invalid_range(self):
        self.partial.write_bytes(self.data[:2])
        self.response.status_code = 206
        self.response.headers = {'Content-Range': 'bytes 1-9/10'}
        with self.assertRaisesRegex(ValueError, 'range'):
            self.install()
        self.assertFalse(self.target.exists())

    def test_legacy_model_used_even_when_managed_copy_is_invalid(self):
        legacy = self.folder / 'legacy'
        legacy.mkdir()
        (legacy / self.name).write_bytes(self.data)
        self.target.write_bytes(b'bad')
        with patch.object(verify_models, 'locations', return_value=[self.folder, legacy]):
            self.assertEqual(verify_models.verified_path(self.name), legacy / self.name)
        self.get.assert_not_called()

    def test_cli_no_download_when_runtime_unavailable(self):
        with patch.object(download, 'check_runtime', side_effect=RuntimeError('torch missing')):
            with self.assertRaisesRegex(RuntimeError, 'torch missing'):
                download.install()
        self.get.assert_not_called()

    def test_read_only_install_uses_user_folder(self):
        locked = self.folder / 'locked'
        locked.write_text('not a writable directory')
        user = self.folder / 'user'
        with patch.object(verify_models, 'locations', return_value=[locked, user]):
            self.assertEqual(verify_models.destination(), user)
            self.install()
            self.assertEqual(verify_models.verified_path(self.name), user / self.name)
