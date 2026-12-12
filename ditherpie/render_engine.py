"""Snapshot-based operations for the production interface. No Tk calls here."""

from dataclasses import dataclass

from ditherpie.dithering_lib import ColorReducer, DitherMode, ImageDitherer
from ditherpie.utils import split_alpha


GENERATED = ('Median Cut', 'K-means', 'Uniform')


def generate_palette(source, name, count):
    if name == 'Uniform':
        return ColorReducer.generate_uniform_palette(count)
    rgb, alpha = split_alpha(source)
    mask = None if alpha is None else alpha > 0
    if name == 'K-means':
        colors = ColorReducer.generate_kmeans_palette(rgb, count, random_state=42, mask=mask)
    else:
        colors = ColorReducer.reduce_colors(rgb, count, mask=mask)
    return [tuple(int(v) for v in c) for c in colors]


@dataclass(frozen=True)
class DitherRequest:
    mode: str
    count: int
    gamma: bool
    palette_name: str
    palette: tuple | None
    parameters: dict

    def render(self, source):
        colors = self.palette
        if colors is None:
            colors = generate_palette(source, self.palette_name, self.count)
        colors = [tuple(int(v) for v in c) for c in colors]
        result = self.ditherer(colors).apply_dithering(source)
        return result, colors

    def ditherer(self, palette):
        return ImageDitherer(
            num_colors=self.count,
            dither_mode=DitherMode(self.mode),
            palette=palette,
            use_gamma=self.gamma,
            dither_params=dict(self.parameters),
        )
