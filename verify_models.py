"""Verify optional neural downloads against known working model files."""

import hashlib
import os
from pathlib import Path

SHA256 = {
    'alias_net.pth': '3d273c7cc02ce2e14f8840ad3375942bffe942ac7a92f68dddabe523fbd7ee81',
    '160_net_G_A.pth': '0856b831c7eca0e594ca4c037e01497d453b795dfdab040e2a9ed2bcea1168d3',
}


def verified_path(filename):
    path = Path(os.getenv('DITHER_PIE_WEIGHTS', '.')) / filename
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Set DITHER_PIE_WEIGHTS to your model directory.')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != SHA256[filename]:
        raise ValueError(f'Unexpected SHA-256 for {path}. Check the model version and download.')
    return path


if __name__ == '__main__':
    for name in SHA256:
        print('Verified', verified_path(name))
