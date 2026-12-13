"""Build an isolated one-folder Windows distribution under __temp__."""

import argparse
from pathlib import Path
import subprocess
import sys
import shutil
import hashlib
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument('--lite', action='store_true', help='Omit the neural runtime')
    runtime.add_argument('--neural', action='store_true', help=argparse.SUPPRESS)  # older build scripts
    options = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('Run on Windows.')
    target = ROOT / '__temp__'
    target.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='portable-', dir=target))
    print(stage, flush=True)
    command = [
        sys.executable,
        '-m',
        'PyInstaller',
        '--onedir',
        '--windowed',
        '--name',
        'DitherPie',
        '--distpath',
        str(stage),
        '--workpath',
        str(stage / 'work'),
        '--specpath',
        str(stage),
        '--icon',
        str(ROOT / 'assets/dither_pie.ico'),
        '--paths',
        str(ROOT),
        '--collect-data',
        'customtkinter',
        '--collect-all',
        'tkinterdnd2',
    ]
    for item in ['assets', 'ui/modern/assets']:
        command.extend(['--add-data', str(ROOT / item) + ':' + item])
    excluded = [
        'numba',
        'llvmlite',
        'matplotlib',
        'IPython',
        'jupyter',
        'pytest',
        'pandas',
        'cv2',
        'tensorflow',
        'PyQt5',
        'PyQt6',
        'PySide6',
        'sklearn.tests',
        'notebook',
        'sphinx',
    ]
    if options.lite:
        excluded.extend(['torch', 'torchvision', 'torchaudio'])
    # The preset browser also uses the reference image when no file is open.
    command.extend(['--add-data', str(ROOT / 'models/reference.png') + ':models'])
    for name in excluded:
        command.extend(['--exclude-module', name])
    subprocess.run([*command, str(ROOT / 'tools/portable.py')], check=True, cwd=ROOT)
    exe = stage / 'DitherPie/DitherPie.exe'
    subprocess.run([str(exe), '--offline-test'], cwd=stage, check=True, timeout=120)
    for file in ('README.md', 'docs/release-notes.md', 'docs/pixel-snapper-notice.txt', 'examples/recipe_dmg.json'):
        shutil.copy2(ROOT / file, exe.parent)
    archive = Path(shutil.make_archive(str(stage / 'DitherPie-Windows'), 'zip', stage, 'DitherPie'))
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    archive.with_suffix('.sha256').write_text(f'{digest.hexdigest()}  {archive.name}\n', encoding='ascii')
    print(f'Offline test passed. Distribution in {archive}')


if __name__ == '__main__':
    main()
