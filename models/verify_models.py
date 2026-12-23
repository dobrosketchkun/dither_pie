"""Locations and pinned checksums for the two neural pixelization weights."""

import hashlib
import os
from pathlib import Path
import sys
import tempfile

SHA256 = {
    'alias_net.pth': '3d273c7cc02ce2e14f8840ad3375942bffe942ac7a92f68dddabe523fbd7ee81',
    '160_net_G_A.pth': '0856b831c7eca0e594ca4c037e01497d453b795dfdab040e2a9ed2bcea1168d3',
}
SIZES = {'alias_net.pth': 35_139_479, '160_net_G_A.pth': 150_704_737}


def user_data():
    if sys.platform == 'win32':
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local'))
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library/Application Support'
    else:
        base = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share'))
    return base / 'DitherPie'


def locations():
    override = os.environ.get('DITHER_PIE_WEIGHTS')
    if override:
        return [Path(override).expanduser().resolve()]
    root = Path(__file__).resolve().parents[1]
    # Packaged releases set DITHER_PIE_HOME so an update of the program files keeps the weights.
    home = os.environ.get('DITHER_PIE_HOME')
    managed = Path(home).expanduser().resolve() / 'weights' if home else root / 'models/weights'
    # Managed downloads first, then existing installations and legacy CWD.
    return list(dict.fromkeys([managed, user_data() / 'weights', root, Path.cwd()]))


def destination():
    # Probe by writing a temporary file since access checks can miss Windows ACLs.
    folders = locations()
    for folder in folders[:2]:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder):
                return folder
        except OSError as error:
            last = error
    raise OSError(f'Cannot write model files. Set DITHER_PIE_WEIGHTS to a writable folder. {last}')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verified_path(filename):
    expected = SHA256[filename]
    invalid = None
    for folder in locations():
        path = folder / filename
        if path.is_file():
            if path.stat().st_size == SIZES[filename] and digest(path) == expected:
                return path
            invalid = path
    hint = 'Run python dither_pie.py --download-models or set DITHER_PIE_WEIGHTS.'
    if invalid:
        raise ValueError(f'Invalid size or SHA-256 for {invalid}. {hint}')
    raise FileNotFoundError(f'Missing {filename}. {hint}')


def missing_models():
    missing = []
    for name in SHA256:
        try:
            verified_path(name)
        except (FileNotFoundError, ValueError):
            missing.append(name)
    return missing


if __name__ == '__main__':
    for name in SHA256:
        print('Verified', verified_path(name))
