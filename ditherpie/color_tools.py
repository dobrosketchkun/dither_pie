"""Palette interchange and D65 color coordinates."""

from pathlib import Path
import re
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ditherpie.utils import save_image_atomic


def coordinates(rgb, space='OKLab'):
    a = np.asarray(rgb, dtype=np.float32) / 255
    if space == 'RGB':
        return a
    linear = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    if space == 'Linear RGB':
        return linear
    if space == 'OKLab':
        lms = (
            linear
            @ np.array(
                [
                    [0.41222147, 0.53633254, 0.05144599],
                    [0.21190350, 0.68069955, 0.10739696],
                    [0.08830246, 0.28171884, 0.62997870],
                ],
                np.float32,
            ).T
        )
        return (
            np.cbrt(lms)
            @ np.array(
                [
                    [0.21045426, 0.79361779, -0.00407205],
                    [1.9779985, -2.4285922, 0.45059371],
                    [0.02590404, 0.78277177, -0.80867577],
                ],
                np.float32,
            ).T
        )
    if space != 'CIELAB':
        raise ValueError('Unknown color space')
    xyz = (
        linear
        @ np.array(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ],
            np.float32,
        ).T
    )
    xyz /= [0.95047, 1, 1.08883]
    x, y, z = np.moveaxis(
        np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), (29 / 6) ** 2 / 3 * xyz + 4 / 29), -1, 0
    )
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def usage(image, colors):
    lookup = cKDTree(colors)
    counts = np.zeros(len(colors))
    for y in range(0, image.height, 128):
        block = np.asarray(image.crop((0, y, image.width, min(y + 128, image.height))).convert('RGBA'))
        pixels = block[block[..., 3] > 0, :3]
        counts += np.bincount(lookup.query(pixels)[1], minlength=len(colors))
    return counts * 100 / max(1, counts.sum())


def load_colors(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == '.png':
        with Image.open(path) as image:
            if image.height != 1 and image.width != 1:
                raise ValueError('Use a single row or column PNG palette.')
            if max(image.size) > 256:
                raise ValueError('A palette can have at most 256 colors')
            colors = list(map(tuple, np.asarray(image.convert('RGB')).reshape(-1, 3).tolist()))
    elif ext == '.act':
        data = path.read_bytes()
        if len(data) not in (768, 772):
            raise ValueError('Invalid ACT table')
        n = int.from_bytes(data[768:770], 'big') or 256
        if n > 256:
            raise ValueError('Invalid ACT color count')
        colors = [tuple(data[i : i + 3]) for i in range(0, 3 * n, 3)]
    elif ext == '.gpl':
        colors = [
            tuple(map(int, line.split()[:3]))
            for line in path.read_text(encoding='utf-8').splitlines()
            if re.match(r'^\s*\d', line)
        ]
    elif ext == '.hex':
        colors = []
        for token in path.read_text(encoding='utf-8-sig').split():
            if not re.fullmatch('#?[0-9a-fA-F]{6}', token):
                raise ValueError('Expected six-digit HEX colors')
            colors.append(tuple(bytes.fromhex(token.lstrip('#'))))
    else:
        raise ValueError('Choose HEX, ACT, GPL or a PNG strip')
    if not 1 <= len(colors) <= 256 or any(len(c) != 3 or min(c) < 0 or max(c) > 255 for c in colors):
        raise ValueError('Expected 1–256 RGB colors')
    return colors


def save_colors(path, colors):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == '.png':
        im = Image.new('RGB', (len(colors), 1))
        im.putdata(colors)
        save_image_atomic(im, path)
        return
    if ext == '.act':
        data = (
            b''.join(bytes(c) for c in colors).ljust(768, b'\0')
            + len(colors).to_bytes(2, 'big')
            + b'\xff\xff'
        )
    elif ext == '.hex':
        data = ''.join(bytes(c).hex() + '\n' for c in colors).encode()
    elif ext == '.gpl':
        data = ('GIMP Palette\n#\n' + ''.join('%3d %3d %3d\n' % tuple(c) for c in colors)).encode()
    else:
        raise ValueError('Use a .hex, .act, .gpl or .png extension')
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        tmp.write_bytes(data)
        tmp.replace(path)
