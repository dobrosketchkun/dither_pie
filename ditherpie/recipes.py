"""Portable, path-free processing settings shared by desktop and CLI."""

from pathlib import Path

from ditherpie.dithering_lib import DitherMode, ImageDitherer
from ditherpie.processing_config import ConfigValidationError, validate_config
from ditherpie.render_engine import GENERATED, DitherRequest

SOURCES = dict(zip(GENERATED, ('median_cut', 'kmeans', 'uniform')))
EMBEDDED = 'Active recipe colors'
FIELDS = ('recipe_version', 'pixelization', 'dithering', 'palette', 'final_resize')


def validate_recipe(job):
    pix, dith, pal, resize = (job[k] for k in FIELDS[1:])
    if type(job['recipe_version']) is not int or job['recipe_version'] != 1:
        raise ConfigValidationError('Unsupported recipe version')
    if (
        pix['method'] not in ('regular', 'neural')
        or not dith['enabled']
        or pal['source'] not in (*SOURCES.values(), 'embedded')
        or pal['num_colors'] > 256
        or pix['max_size'] > 8192
        or resize['multiplier'] > 64
    ):
        raise ConfigValidationError('Unsupported recipe method, palette or dimensions')
    specs = ImageDitherer.get_mode_parameters(DitherMode(dith['mode'])) or {}
    for key, value in dith['parameters'].items():
        spec = specs.get(key)
        if spec and spec['type'] == 'choice':
            if value in spec['choices']:
                continue
        elif spec and type(value) in (int, float) and spec['min'] <= value <= spec['max']:
            if spec['type'] != 'int' or type(value) is int:
                continue
        raise ConfigValidationError(f'Invalid parameter {key} for {dith["mode"]}')


def normalize(data):
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        raise ConfigValidationError('Choose a complete recipe without input or output paths.')
    job = validate_config(data, Path('recipe.json'), skip_input_check=True)
    return {k: job[k] for k in FIELDS}


def recipe(request, spec=None, scale=1):
    pal = dict(
        source=SOURCES.get(request.palette_name, 'embedded'),
        num_colors=request.count,
        use_gamma=request.gamma,
    )
    if pal['source'] == 'embedded':
        pal['colors'] = [list(map(int, color)) for color in request.palette]
    return normalize(
        dict(
            recipe_version=1,
            pixelization=dict(
                enabled=bool(spec),
                method=spec[0] if spec else 'regular',
                max_size=spec[1] if spec else 128,
            ),
            dithering=dict(enabled=True, mode=request.mode, parameters=request.parameters),
            palette=pal,
            final_resize=dict(enabled=scale > 1, multiplier=scale),
        )
    )


def request_for(job):
    pal, d = job['palette'], job['dithering']
    name = next((n for n, key in SOURCES.items() if key == pal['source']), EMBEDDED)
    colors = tuple(map(tuple, pal['colors'])) if name == EMBEDDED else None
    return DitherRequest(d['mode'], pal['num_colors'], pal['use_gamma'], name, colors, d['parameters'])


def starters():
    from ui.modern.library import LIBRARY_PALETTES

    library = {n: colors for n, _, colors in LIBRARY_PALETTES}
    bw = [(0, 0, 0), (255, 255, 255)]

    def build(mode, edge, colors=None, count=16, **params):
        req = DitherRequest(
            mode,
            len(colors) if colors else count,
            False,
            EMBEDDED if colors else 'Median Cut',
            colors,
            params,
        )
        return recipe(req, ('regular', edge))

    return {
        'Game Boy DMG': build('bayer', 144, library['Game Boy DMG']),
        'Early Macintosh': build('error_diffusion', 342, bw),
        '1-bit newspaper': build('halftone', 512, bw),
        'EGA 16': build('bayer', 350, library['CGA 16']),
        'PC-98': build('bayer', 400, size='2x2'),
        'Retro anime': build('error_diffusion', 240, count=32),
        'PS1 texture': build('bayer', 128, count=64, size='psx4x4'),
    }
