"""Time-based clip settings and lossless animation/sequence export."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image


ENCODERS = ('libx264', 'libx265', 'h264_nvenc', 'hevc_nvenc', 'h264_qsv', 'h264_amf')


@dataclass(frozen=True)
class Clip:
    start: float = 0
    end: float | None = None
    codec: str = 'libx264'
    quality: int = 18

    def __post_init__(self):
        if (
            type(self.quality) is not int
            or type(self.start) not in (float, int)
            or (self.end is not None and type(self.end) not in (float, int))
        ):
            raise ValueError('Clip times must be numeric and quality must be an integer.')
        if (
            not math.isfinite(self.start)
            or self.start < 0
            or (self.end is not None and (not math.isfinite(self.end) or self.end <= self.start))
        ):
            raise ValueError('In and out times must describe a positive interval.')
        if self.codec not in ENCODERS or not 0 <= self.quality <= 51:
            raise ValueError('Invalid codec or quality.')

    def seek(self):
        return (['-ss', str(self.start)] if self.start else []) + (
            ['-t', str(self.end - self.start)] if self.end is not None else []
        )

    def encoder(self):
        quality = str(self.quality)
        if self.codec.startswith('lib'):
            return ['-c:v', self.codec, '-preset', 'medium', '-crf', quality]
        if self.codec.endswith('_nvenc'):
            return ['-c:v', self.codec, '-rc', 'vbr', '-cq', quality, '-b:v', '0']
        if self.codec.endswith('_qsv'):
            return ['-c:v', self.codec, '-global_quality', quality]
        return ['-c:v', self.codec, '-rc', 'cqp', '-qp_i', quality, '-qp_p', quality]


def available_encoders():
    from ditherpie.video_processor import _process_options

    available = []
    for codec in ENCODERS:
        try:
            result = subprocess.run(
                [
                    'ffmpeg',
                    '-nostdin',
                    '-v',
                    'error',
                    '-f',
                    'lavfi',
                    '-i',
                    'color=size=256x256:rate=1',
                    '-frames:v',
                    '1',
                    *Clip(codec=codec).encoder(),
                    '-f',
                    'null',
                    '-',
                ],
                capture_output=True,
                timeout=8,
                **_process_options(),
            )
            if result.returncode == 0:
                available.append(codec)
        except (OSError, subprocess.TimeoutExpired):
            continue
    return available


@lru_cache(maxsize=1)
def _passthrough_args():
    from ditherpie.video_processor import _process_options

    help_text = subprocess.check_output(
        ['ffmpeg', '-hide_banner', '-h', 'full'], stderr=subprocess.STDOUT,
        timeout=30, **_process_options()
    )
    if b'-fps_mode' in help_text:
        return ('-fps_mode', 'passthrough')
    return ('-vsync', '0')


def frames(source, info):
    from ditherpie.video_processor import _read_frame, _stop_process, _process_options

    if 'durations' in info:
        with Image.open(source) as gif:
            t = 0
            for i, ms in enumerate(info['durations']):
                gif.seek(i)
                yield gif.convert('RGBA'), t, t + ms / 1000
                t += ms / 1000
        return
    probe = subprocess.run(
        [
            'ffprobe',
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-show_entries',
            'frame=best_effort_timestamp_time,duration_time,pkt_duration_time',
            '-of',
            'json',
            str(source),
        ],
        capture_output=True,
        check=True,
        **_process_options(),
    )
    timing = json.loads(probe.stdout)['frames']
    times = [
        float(row.get('best_effort_timestamp_time', i / info['fps'])) for i, row in enumerate(timing)
    ]
    size = info['width'], info['height']
    decoder = subprocess.Popen(
        [
            'ffmpeg',
            '-nostdin',
            '-v',
            'error',
            '-i',
            str(source),
            '-map',
            '0:v:0',
            *_passthrough_args(),
            '-pix_fmt',
            'rgba',
            '-f',
            'rawvideo',
            'pipe:1',
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        **_process_options(),
    )
    try:
        for i, t in enumerate(times):
            raw = _read_frame(decoder.stdout, size[0] * size[1] * 4)
            if raw is None:
                raise ValueError('Truncated animation')
            end = (
                times[i + 1]
                if i + 1 < len(times)
                else t + float(timing[i].get('duration_time') or timing[i].get('pkt_duration_time') or 1 / info['fps'])
            )
            yield Image.frombytes('RGBA', size, raw), t - times[0], end - times[0]
        if decoder.stdout.read(1) or decoder.wait():
            raise ValueError('Frame count differs from timestamp count')
    finally:
        _stop_process(decoder)


def export(source, dest, info, clip, render, progress):
    from contextlib import closing

    sequence = dest.suffix.lower() == '.frames'
    if sequence and dest.exists():
        raise FileExistsError('Choose a new .frames folder.')
    with TemporaryDirectory(dir=dest.parent) as stage:
        folder = Path(stage) / 'frames'
        folder.mkdir()
        durations, images = [], []
        memory = 0
        with closing(frames(source, info)) as stream:
            for i, (frame, start, end) in enumerate(stream):
                progress(min(0.94, i / max(1, info['frame_count'] or 1)), f'Reading frame {i + 1}')
                if clip.end is not None and start >= clip.end:
                    break
                if end <= clip.start:
                    continue
                out = render(frame, i)
                ms = round(min(end, clip.end or end) * 1000) - round(max(start, clip.start) * 1000)
                durations.append(max(1, ms))
                if sequence:
                    out.save(folder / f'{len(durations):06}.png')
                else:
                    memory += out.width * out.height * 4
                    if memory > 256 << 20:
                        raise ValueError(
                            'Animation exceeds 256 MiB. Shorten the clip or export a PNG sequence.'
                        )
                    images.append(out.convert('RGBA'))
        if not durations:
            raise ValueError('No frames in selected range.')
        if sequence:
            (folder / 'durations_ms.json').write_text(json.dumps(durations), encoding='utf-8')
            progress(0.99, 'Saving sequence')
            folder.rename(dest)
        else:
            staged = Path(stage) / 'animation'
            fmt = 'PNG' if dest.suffix.lower() == '.apng' else 'WEBP'
            images[0].save(
                staged,
                format=fmt,
                save_all=True,
                append_images=images[1:],
                duration=durations,
                loop=info.get('loop') or 0,
                lossless=True,
            )
            progress(0.99, 'Saving animation')
            os.replace(staged, dest)
    progress(1, 'Export complete')
    return True
