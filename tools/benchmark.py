"""Reproducible local measurements. Run in a fresh process from the repo root."""

import os
from time import perf_counter

START = perf_counter()
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def elapsed(fn):
    start = perf_counter()
    value = fn()
    return round((perf_counter() - start) * 1000, 2), value


def gpu_test(report):
    import torch

    report['torch'] = torch.__version__
    if not torch.cuda.is_available():
        report['gpu'] = 'unavailable'
        return
    report['gpu'] = torch.cuda.get_device_name()
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, size=(1024 * 1024, 3)).astype('float32')
    colors = rng.integers(0, 256, size=(32, 3)).astype('float32')
    tree = cKDTree(colors)
    from ditherpie.cuda_palette import optional_query

    for k in (1, 2):
        for name in ('cpu', 'cuda'):
            times = []
            for _ in range(4):
                start = perf_counter()
                result = (
                    tree.query(pixels, k=k, workers=-1)
                    if name == 'cpu'
                    else optional_query(pixels, tree, k)
                )
                if result is None:
                    raise RuntimeError('CUDA query unavailable')
                times.append(round((perf_counter() - start) * 1000, 2))
            report[f'{name}_k{k}_ms'] = times
            if name == 'cpu':
                expected = result
        report[f'exact_k{k}'] = all(np.array_equal(a, b) for a, b in zip(expected, result))
        if not report[f'exact_k{k}']:
            raise ValueError('CUDA query mismatch')


def cancel_test(report, tmp):
    """Request cancellation while a worker pool is processing a frame batch."""
    from ditherpie.video_processor import VideoProcessor
    from ditherpie.dithering_lib import ImageDitherer, DitherMode

    source = tmp / 'input.mp4'
    target = tmp / 'output.mp4'
    target.write_bytes(b'original')
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',
                    'testsrc2=size=320x240:rate=24:duration=3','-c:v','libx264',str(source)], check=True)
    start = None

    class Stop(Exception):
        pass

    def progress(fraction, message):
        nonlocal start
        if message.startswith(('Processing frame ', 'Processed ')) and start is None:
            start = perf_counter()
            raise Stop()

    try:
        ok = VideoProcessor(2,progress).process_video_streaming(
            source,target,ImageDitherer(dither_mode=DitherMode.BAYER,palette=[(0,0,0),(255,255,255)]))
    except Stop:
        ok = False
    if ok or start is None or target.read_bytes()!=b'original' or list(tmp.glob('dither_*')):
        raise RuntimeError('Cancellation did not cleanly preserve destination')
    report['cancel_to_return_ms'] = round((perf_counter()-start)*1000,2)
    report['fixture'] = '320x240 24 fps H.264, two workers, Bayer, first progress after dispatch'


def ui_test(report, tmp):
    from ui.modern.app import ModernApp
    from ditherpie.config_manager import ConfigManager
    from ditherpie.utils import PaletteManager
    from ditherpie.video_processor import VideoProcessor

    with (
        patch('ui.modern.app.ConfigManager', return_value=ConfigManager(str(tmp / 'preferences.json'))),
        patch('ui.modern.app.PaletteManager', return_value=PaletteManager(str(tmp / 'palette.json'))),
    ):
        app = ModernApp()
    try:
        app.update()
        report['startup_ms'] = round((perf_counter() - START) * 1000, 2)

        def wait(job):
            limit = perf_counter() + 60
            while job.busy or app.image_viewer._tiles.busy or app.image_viewer._redraw_id:
                app.update()
                if perf_counter() > limit:
                    raise TimeoutError('GUI benchmark timed out')
            app.update()

        path = tmp / 'input.png'
        Image.fromarray(
            np.random.default_rng(42).integers(0, 256, (1024, 1536, 4), dtype=np.uint8)
        ).save(path)
        report['load_ms'] = []
        report['switch_ms'] = []
        report['preview_ms'] = []
        for _ in range(2):
            report['load_ms'].append(
                elapsed(lambda: (app.load_image(str(path)), wait(app._image_jobs)))[0]
            )
            for i in (1, 2, 3, 4, 0):
                report['switch_ms'].append(elapsed(lambda i=i: (app.select_panel(i), app.update()))[0])
            app.palette_var.set('Game Boy DMG')
            app.dither_mode.set('bayer')
            report['preview_ms'].append(
                elapsed(lambda: (app._on_apply_dithering(), wait(app._preview_jobs)))[0]
            )
            assert app.dithered_image
        source = tmp / 'input.mp4'
        subprocess.run(
            [
                'ffmpeg',
                '-v',
                'error',
                '-f',
                'lavfi',
                '-i',
                'testsrc2=size=320x240:rate=24:duration=1',
                '-c:v',
                'libx264',
                str(source),
            ],
            check=True,
        )
        ms, ok = elapsed(
            lambda: VideoProcessor(1).process_video_streaming(
                source, tmp / 'out.mp4', app._rendered_request.ditherer(app.last_palette)
            )
        )
        if ok:
            report['video_fps'] = round(24000 / ms, 2)
    finally:
        app.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--gpu', action='store_true')
    modes.add_argument('--cancel', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = dict(
        python=sys.version,
        platform=platform.platform(),
        executable=sys.executable,
        revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        seed=42,
        fixture='1024x1024 RGB, 32 colors' if args.gpu else '1536x1024 RGBA, DMG Bayer',
    )
    with TemporaryDirectory() as folder:
        if args.gpu:
            gpu_test(report)
        elif args.cancel:
            cancel_test(report, Path(folder))
        else:
            ui_test(report, Path(folder))
    if sys.platform == 'win32':
        report['peak_working_set_bytes'] = int(
            subprocess.check_output(
                [
                    'powershell',
                    '-NoProfile',
                    '-Command',
                    f'(Get-Process -Id {os.getpid()}).PeakWorkingSet64',
                ]
            )
        )
    else:
        import resource

        report['peak_rss_native'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
