"""Desktop source decoding and shared render contracts."""

from PIL import Image
from ditherpie.utils import has_actual_transparency
from ditherpie.render_engine import GENERATED, DitherRequest, generate_palette

__all__ = ['GENERATED', 'DitherRequest', 'generate_palette', 'read_image', 'read_video_frame']


def read_image(path):
    with Image.open(path) as image:
        return image.convert('RGBA' if has_actual_transparency(image) else 'RGB')


def read_video_frame(path, info, index=0):
    from ditherpie.video_snapper import read_clip_frame
    return read_clip_frame(path, info, index)
