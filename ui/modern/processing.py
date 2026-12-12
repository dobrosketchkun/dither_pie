"""Desktop source decoding and shared render contracts."""
from fractions import Fraction
import subprocess

from PIL import Image
from utils import has_actual_transparency
from render_engine import GENERATED, DitherRequest, generate_palette

__all__ = ['GENERATED', 'DitherRequest', 'generate_palette', 'read_image', 'read_video_frame']


def read_image(path):
    with Image.open(path) as image:
        return image.convert('RGBA' if has_actual_transparency(image) else 'RGB')


def read_video_frame(path, info, index=0):
    if str(path).lower().endswith('.gif'):
        from video_snapper import read_clip_frame
        return read_clip_frame(path, info, index)
    rate = float(Fraction(info['fps_fraction']))
    command = ['ffmpeg', '-v', 'error', '-ss', str(index / rate), '-i', str(path),
               '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-']
    result = subprocess.run(command, capture_output=True, check=True)
    from io import BytesIO
    with Image.open(BytesIO(result.stdout)) as image:
        return image.convert('RGB')
