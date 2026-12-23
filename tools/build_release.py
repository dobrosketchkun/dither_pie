"""Build the downloadable release for the current platform under __temp__.

The result is a private Python, the unmodified source and a launcher. It has
no PyTorch: the app installs that on demand (ditherpie/neural_runtime.py).
Run from any Python 3.10+ with git on PATH. Windows also needs the Visual
Studio C++ build tools, or --no-launcher.
"""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import plistlib
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / '__temp__'

# https://github.com/astral-sh/python-build-standalone/releases
# Keep the minor version equal to "python" in requirements-neural.lock.json.
PYTHON = 'cpython-3.12.16+20261215-{}-install_only_stripped.tar.gz'
TARGETS = {
    ('win32', 'amd64'): (
        'Windows', 'x86_64-pc-windows-msvc',
        '51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da',
    ),
    ('linux', 'x86_64'): (
        'Linux', 'x86_64-unknown-linux-gnu',
        '482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad',
    ),
    ('darwin', 'arm64'): (
        'macOS', 'aarch64-apple-darwin',
        '608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255',
    ),
}
# Listed in requirements-core.txt but imported only by misc/resizer.py.
UNUSED = ('opencv-python',)
# Development files a release does not run.
SKIPPED = ('misc/', 'tests/', 'docs/', '.github/', '.gitignore', 'tools/')
NOTICES = ('README.md', 'docs/release-notes.md', 'docs/pixel-snapper-notice.txt')

UNIX_LAUNCHER = '''#!/bin/sh
# Dither Pie launcher. Settings, palettes, weights and PyTorch live in {where}.
{locate}
export DITHER_PIE_HOME="{home}"
{enter}exec "$base/python/bin/python3" -X utf8 "$base/app/tools/launch.py" "$@"
'''
LINUX = dict(
    where='this folder', locate='base=$(dirname -- "$(readlink -f -- "$0")")', home='$base',
)
MAC = dict(
    where='~/Library/Application Support/DitherPie',
    locate='base=$(CDPATH= cd -- "$(dirname -- "$0")/../Resources" && pwd -P)',
    home='$HOME/Library/Application Support/DitherPie',
)
ENTER = 'mkdir -p "$DITHER_PIE_HOME" && cd "$DITHER_PIE_HOME" || exit 1\n'
WINDOWS_CLI = '''@echo off
rem Dither Pie command line. Named palettes are read from the current folder.
set "DITHER_PIE_HOME=%~dp0."
"%~dp0python\\python.exe" -X utf8 "%~dp0app\\tools\\launch.py" %*
'''
WINDOWS_FALLBACK = '''@echo off
set "DITHER_PIE_HOME=%~dp0."
cd /d "%~dp0"
start "" "%~dp0python\\pythonw.exe" -X utf8 "%~dp0app\\tools\\launch.py" %*
'''


def run(*command, **options):
    print('>', *(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, **options)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_python(triple, expected):
    name = PYTHON.format(triple)
    cache = TEMP / 'downloads' / name
    if not (cache.is_file() and sha256(cache) == expected):
        cache.parent.mkdir(parents=True, exist_ok=True)
        tag = name.split('+')[1].split('-')[0]
        url = f'https://github.com/astral-sh/python-build-standalone/releases/download/{tag}/' + name.replace('+', '%2B')
        print('Downloading', url, flush=True)
        with urlopen(url) as response, cache.open('wb') as output:
            shutil.copyfileobj(response, output)
        if sha256(cache) != expected:
            cache.unlink()
            raise SystemExit(f'SHA-256 verification failed for {name}.')
    return cache


def executable(path, text):
    path.write_text(text, encoding='utf-8', newline='\n')
    path.chmod(0o755)


def windows_launcher(top, stage):
    finder = Path(os.environ.get('ProgramFiles(x86)', ''), 'Microsoft Visual Studio/Installer/vswhere.exe')
    found = ''
    if finder.is_file():
        found = subprocess.run(
            [str(finder), '-latest', '-products', '*', '-requires',
             'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
            capture_output=True, text=True,
        ).stdout.strip()
    if not found:
        raise SystemExit('Visual Studio C++ build tools not found. Install them or pass --no-launcher.')
    work = stage / 'launcher'
    work.mkdir()
    icon = str(ROOT / 'assets/dither_pie.ico').replace('\\', '\\\\')
    (work / 'launcher.rc').write_text(f'1 ICON "{icon}"\n', encoding='ascii')
    script = work / 'build.cmd'
    script.write_text(
        '@echo off\n'
        f'call "{found}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul || exit /b 1\n'
        'rc /nologo /fo launcher.res launcher.rc || exit /b 1\n'
        f'cl /nologo /O1 /W3 "{ROOT / "tools/launcher/launcher.c"}" launcher.res /Fe:DitherPie.exe '
        '/link /SUBSYSTEM:WINDOWS user32.lib || exit /b 1\n',
        encoding='ascii',
    )
    run('cmd', '/c', script, cwd=work)
    shutil.copy2(work / 'DitherPie.exe', top)


def mac_bundle(top, python, version):
    contents = top / 'Contents'
    (contents / 'MacOS').mkdir(parents=True)
    with (contents / 'Info.plist').open('wb') as output:
        plistlib.dump(dict(
            CFBundleName='Dither Pie', CFBundleDisplayName='Dither Pie', CFBundleExecutable='DitherPie',
            CFBundleIdentifier='io.github.dobrosketchkun.ditherpie', CFBundlePackageType='APPL',
            CFBundleShortVersionString=version.lstrip('v'), CFBundleVersion=version.lstrip('v'),
            CFBundleIconFile='DitherPie', NSHighResolutionCapable=True, LSMinimumSystemVersion='14.0',
        ), output)
    executable(contents / 'MacOS/DitherPie', UNIX_LAUNCHER.format(enter=ENTER, **MAC))
    executable(contents / 'MacOS/ditherpie-cli', UNIX_LAUNCHER.format(enter='', **MAC))
    icon = (
        'import sys; from PIL import Image; image = Image.open(sys.argv[1]); '
        'image.size = max(image.info.get("sizes", [image.size])); '
        'image.convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS).save(sys.argv[2])'
    )
    try:
        run(python, '-c', icon, ROOT / 'assets/dither_pie.ico', contents / 'Resources/DitherPie.icns')
    except subprocess.CalledProcessError:
        print('Could not write the icon. The app keeps the default one.')


def smoke(stage, top, mac):
    """Run the copy a user would have: moved, in a path with spaces, and read-only on macOS."""
    copy = stage / 'moved folder' / top.name
    shutil.copytree(top, copy, symlinks=True)
    if mac:
        base = copy / 'Contents/Resources'
        home = stage / 'moved folder' / 'home'
        home.mkdir()
        run('chmod', '-R', 'a-w', copy)
    else:
        base = home = copy
    python = base / ('python/python.exe' if sys.platform == 'win32' else 'python/bin/python3')
    try:
        run(python, '-X', 'utf8', base / 'app/tools/launch.py', '--offline-test', cwd=home,
            env=dict(os.environ, DITHER_PIE_HOME=str(home)), timeout=600)
    finally:
        if mac:
            run('chmod', '-R', 'u+w', copy)
    return python, base, home


def neural_test(python, base, home):
    """Real downloads: PyTorch, both weights, then one neural image through the CLI."""
    env = dict(os.environ, DITHER_PIE_HOME=str(home))
    launch = base / 'app/tools/launch.py'
    run(python, '-X', 'utf8', launch, '--download-models', cwd=home, env=env)
    job = home / 'neural-test.json'
    run(python, '-c',
        'import sys; from PIL import Image; Image.linear_gradient("L").convert("RGB").save(sys.argv[1])',
        home / 'neural-test-in.png')
    job.write_text(
        '{"input": "neural-test-in.png", "output": "neural-test-out.png",'
        ' "pixelization": {"enabled": true, "method": "neural", "max_size": 32},'
        ' "dithering": {"enabled": true, "mode": "bayer"},'
        ' "palette": {"source": "median_cut", "num_colors": 8}}', encoding='utf-8')
    run(python, '-X', 'utf8', launch, job, cwd=home, env=env)
    if not (home / 'neural-test-out.png').is_file():
        raise SystemExit('The neural test wrote no image.')
    print('Neural test passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--version', help='Release version. Defaults to git describe.')
    parser.add_argument('--no-launcher', action='store_true',
                        help='Windows: write DitherPie.cmd when the C++ build tools are missing')
    parser.add_argument('--neural-test', action='store_true',
                        help='Also install PyTorch and the weights in the test copy and run a neural job')
    options = parser.parse_args()
    machine = platform.machine().lower().replace('aarch64', 'arm64')
    target = TARGETS.get((sys.platform, 'amd64' if machine == 'x86_64' and sys.platform == 'win32' else machine))
    if not target:
        parser.error(f'No release is built for {sys.platform} {machine}.')
    label, triple, expected = target
    mac = sys.platform == 'darwin'
    version = options.version or subprocess.run(
        ['git', 'describe', '--tags', '--always', '--dirty'], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()

    TEMP.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='release-', dir=TEMP))
    print(stage, flush=True)
    top = stage / ('DitherPie.app' if mac else 'DitherPie')
    base = top / 'Contents/Resources' if mac else top
    base.mkdir(parents=True)

    with tarfile.open(fetch_python(triple, expected)) as archive:
        archive.extractall(base)  # Verified above. Contains one "python" folder.
    python = base / ('python/python.exe' if sys.platform == 'win32' else 'python/bin/python3')
    needs = stage / 'requirements.txt'
    needs.write_text(''.join(
        line for line in (ROOT / 'requirements-core.txt').read_text(encoding='utf-8').splitlines(True)
        if not line.strip().startswith(UNUSED)
    ), encoding='utf-8')
    run(python, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-warn-script-location',
        '--only-binary=:all:', '-r', needs)
    packages = next(base.glob('python/[Ll]ib/**/site-packages'))
    for folder in [path for path in packages.rglob('tests') if path.is_dir()]:
        shutil.rmtree(folder, ignore_errors=True)  # The libraries' own test suites, about a quarter of the size.

    files = subprocess.run(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    for name in files:
        if name == 'tools/launch.py' or not name.startswith(SKIPPED):
            (base / 'app' / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, base / 'app' / name)
    run(python, '-m', 'compileall', '-q', base / 'app')
    for name in NOTICES:
        shutil.copyfile(ROOT / name, base / Path(name).name)
    (base / 'VERSION').write_text(version + '\n', encoding='ascii')

    if mac:
        mac_bundle(top, python, version)
    elif sys.platform == 'win32':
        (top / 'DitherPie-cli.cmd').write_text(WINDOWS_CLI, encoding='ascii', newline='\r\n')
        if options.no_launcher:
            (top / 'DitherPie.cmd').write_text(WINDOWS_FALLBACK, encoding='ascii', newline='\r\n')
        else:
            windows_launcher(top, stage)
    else:
        executable(top / 'DitherPie', UNIX_LAUNCHER.format(enter=ENTER, **LINUX))
        executable(top / 'ditherpie-cli', UNIX_LAUNCHER.format(enter='', **LINUX))

    tested = smoke(stage, top, mac)
    if options.neural_test:
        neural_test(*tested)

    if mac:
        archive = stage / f'DitherPie-{label}.zip'
        run('ditto', '-c', '-k', '--keepParent', top, archive)
    elif sys.platform == 'win32':
        archive = Path(shutil.make_archive(str(stage / f'DitherPie-{label}'), 'zip', stage, top.name))
    else:
        archive = Path(shutil.make_archive(str(stage / f'DitherPie-{label}'), 'gztar', stage, top.name))
    archive.with_name(archive.name + '.sha256').write_text(f'{sha256(archive)}  {archive.name}\n', encoding='ascii')
    print(f'{version}: offline test passed. {archive} ({archive.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
