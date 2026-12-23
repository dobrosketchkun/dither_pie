"""The new-version notice exists only in packaged releases."""

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ditherpie import updates


class UpdateTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.version = Path(folder.name, 'VERSION')
        for item in (patch.dict(os.environ, DITHER_PIE_HOME=folder.name),
                     patch.object(updates, 'VERSION', self.version)):
            item.start()
            self.addCleanup(item.stop)

    def latest(self, tag):
        return patch.object(updates, 'urlopen', return_value=io.BytesIO(json.dumps(dict(tag_name=tag)).encode()))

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
                              ('v1.8.5', None), ('nightly', None)]:
            with self.latest(tag):
                self.assertEqual(updates.newer(), expected, tag)

    def test_network_failure_is_silent(self):
        self.version.write_text('v1.0.0\n')
        with patch.object(updates, 'urlopen', side_effect=OSError('offline')):
            self.assertIsNone(updates.newer())


if __name__ == '__main__':
    unittest.main()
