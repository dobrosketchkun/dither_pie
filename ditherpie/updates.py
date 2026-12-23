"""New-version notice and in-place update for packaged releases.

A release folder carries a VERSION file next to app/ and python/. A source
checkout has none and updates with git, so nothing here uses the network or
touches a folder there.

An update is the release archive, unpacked over the installed one:
1. download() fetches it, checks its SHA-256 and unpacks it to "update".
2. restart() starts a small system script and the application closes. Python
   cannot replace its own folder while running, and moving whole folders is
   instant where copying thousands of files takes minutes.
3. The script moves python/ and app/ aside to "old", moves the new ones in,
   copies the few remaining files and starts the application. On any failure
   it puts the old folders back.
4. The next start removes "update" and "old" with clean().
User files (settings, palettes, weights, PyTorch) are in no archive and stay.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import Request, urlopen
import zipfile

from .neural_runtime import home, platform_key

REPO = 'dobrosketchkun/dither_pie'
PAGE = f'https://github.com/{REPO}/releases/latest'
FILES = f'https://github.com/{REPO}/releases/download'
VERSION = Path(__file__).resolve().parents[2] / 'VERSION'
MAC = sys.platform == 'darwin'
# The archive of this platform and the folder in it that is installed.
ARCHIVE = {
    'win32': ('DitherPie-Windows.zip', 'DitherPie'),
    'linux': ('DitherPie-Linux.tar.gz', 'DitherPie'),
    'darwin': ('DitherPie-macOS.zip', 'DitherPie.app/Contents'),
}.get(sys.platform)
PYTHON = 'python/pythonw.exe' if sys.platform == 'win32' else 'python/bin/python3'
_release = {}


def numbers(tag):
    """(1, 2, 0) for 'v1.2.0'. None for anything that is not a plain release tag."""
    if not re.fullmatch(r'v?\d+(\.\d+)*', tag):
        return None
    return tuple(int(part) for part in tag.lstrip('v').split('.'))


def current():
    """This release's version tag, or None in a checkout or an untagged build."""
    if not home() or not VERSION.is_file():
        return None
    tag = VERSION.read_text(encoding='ascii', errors='replace').strip()
    return tag if numbers(tag) else None


def _open(url, timeout, method='GET'):
    return urlopen(Request(url, method=method, headers={'User-Agent': 'DitherPie'}), timeout=timeout)


def _fetch(url, timeout):
    with _open(url, timeout) as reply:
        return reply.read()


def newer(timeout=6):
    """The latest published version tag if it is newer than this release, else None.

    Reads where github.com redirects "latest" to. Its API would also answer,
    but allows 60 anonymous requests an hour for a whole shared address.
    """
    mine = current()
    _release.clear()
    if not mine:
        return None
    try:
        with _open(PAGE, timeout, 'HEAD') as reply:
            tag = reply.url.rstrip('/').rsplit('/', 1)[-1]
        latest = numbers(tag)
    except Exception:  # Offline or changed site: the notice is optional.
        return None
    if not latest or latest <= numbers(mine):
        return None
    _release['tag'] = tag
    if ARCHIVE and platform_key():
        try:  # A release can lack this platform's archive. Then the button opens the page.
            with _open(f'{FILES}/{tag}/{ARCHIVE[0]}', timeout, 'HEAD') as reply:
                _release['size'] = int(reply.headers['Content-Length'])
        except Exception:
            pass
    return tag


def _base():
    """The folder that holds python/, app/ and VERSION."""
    return VERSION.parent


def _top(base):
    """What the archive's folder is unpacked over: the bundle's Contents on macOS."""
    return base.parent if MAC else base


def _inner(top):
    return top / 'Resources' if MAC else top


def can_install():
    """Whether newer() found an archive for this computer and the release folder can be replaced.

    macOS runs an app that was never moved out of Downloads from a read-only copy.
    """
    if not (current() and _release.get('size')):
        return False
    try:
        for folder in {_base(), _top(_base())}:
            with tempfile.TemporaryFile(dir=folder):
                pass
    except OSError:
        return False
    return True


def download_size():
    return _release['size']


def download(progress, stop=None):
    """Fetch, verify and unpack the newer release next to the installed one."""
    from models.download import Cancelled, _transfer

    name, folder = ARCHIVE
    tag = _release['tag']
    url = f'{FILES}/{tag}/{name}'
    work, staged = _base() / 'update.part', _base() / 'update'
    shutil.rmtree(staged, ignore_errors=True)
    work.mkdir(exist_ok=True)
    digest = _fetch(url + '.sha256', 20).split()[0].decode('ascii')
    _transfer(name, work, progress, stop, url, _release['size'], digest)
    unpacked = work / 'unpacked'
    shutil.rmtree(unpacked, ignore_errors=True)
    if MAC:  # Keeps the symbolic links and permissions that zipfile drops.
        subprocess.run(['ditto', '-x', '-k', str(work / name), str(unpacked)], check=True)
    elif name.endswith('.zip'):
        with zipfile.ZipFile(work / name) as archive:
            archive.extractall(unpacked)
    else:
        with tarfile.open(work / name) as archive:
            archive.extractall(unpacked, filter='data')
    new = _inner(unpacked / folder)
    if not ((new / PYTHON).is_file() and (new / 'app/tools/launch.py').is_file()
            and (new / 'VERSION').read_text(encoding='ascii').strip() == tag):
        raise ValueError(f'The {tag} download is not a complete release.')
    if stop and stop.is_set():
        raise Cancelled()
    (unpacked / folder).rename(staged)
    shutil.rmtree(work, ignore_errors=True)


def pending():
    """The version of an unpacked update that is newer than this release, else None."""
    mine = current()
    try:
        tag = (_inner(_base() / 'update') / 'VERSION').read_text(encoding='ascii').strip()
    except OSError:
        return None
    return tag if mine and numbers(tag) and numbers(tag) > numbers(mine) else None


# Arguments of both scripts: the folder with python/ and app/, the same folder
# inside the unpacked update, the unpacked update, what it is copied over, the
# launcher to start, and the process to wait for.
POWERSHELL = r"""
param($base, $new, $staged, $top, $launcher, $id)
$ErrorActionPreference = 'Stop'
$old = Join-Path $base 'old'
$moved = @()
try {
    if (Test-Path $old) { Remove-Item $old -Recurse -Force }
    New-Item $old -ItemType Directory | Out-Null
    foreach ($name in 'python', 'app') {
        # Windows refuses while the closing application still has files open.
        for ($try = 0; ; $try++) {
            try { [IO.Directory]::Move("$base\$name", "$old\$name"); break }
            catch { if ($try -ge 240) { throw }; Start-Sleep -Milliseconds 250 }
        }
        $moved += $name
    }
    foreach ($name in 'python', 'app') { [IO.Directory]::Move("$new\$name", "$base\$name") }
    Copy-Item "$staged\*" $top -Recurse -Force
} catch {
    foreach ($name in $moved) {
        if (Test-Path "$base\$name") { Remove-Item "$base\$name" -Recurse -Force }
        [IO.Directory]::Move("$old\$name", "$base\$name")
    }
    # Without its VERSION the update is no longer pending, so the next start is a normal one.
    Remove-Item "$new\VERSION" -Force -ErrorAction SilentlyContinue
    Set-Content "$base\DitherPie.error.txt" "The update was not installed: $_"
}
if (Test-Path $launcher) { Start-Process $launcher -WorkingDirectory $top }
"""
SHELL = r"""
base=$1 new=$2 staged=$3 top=$4 launcher=$5 id=$6
tries=0
while kill -0 "$id" 2>/dev/null && [ $tries -lt 80 ]; do sleep 0.25; tries=$((tries + 1)); done
rm -rf "$base/old"
if mkdir "$base/old" && mv "$base/python" "$base/old/python" && mv "$base/app" "$base/old/app" \
    && mv "$new/python" "$base/python" && mv "$new/app" "$base/app" && cp -Rp "$staged/." "$top/"; then
    :
else
    for name in python app; do
        if [ -d "$base/old/$name" ]; then rm -rf "$base/$name"; mv "$base/old/$name" "$base/$name"; fi
    done
    # Without its VERSION the update is no longer pending, so the next start is a normal one.
    rm -f "$new/VERSION"
    echo "The update was not installed." > "$base/DitherPie.error.txt"
fi
if [ -x "$launcher" ]; then
    case "$launcher" in
        */Contents/MacOS/*) exec open -n "${launcher%/Contents/MacOS/*}" ;;
        *) cd "$top" && exec "$launcher" ;;
    esac
fi
"""


def swap_command(pid):
    """The command that replaces this release with the unpacked update and starts it."""
    base = _base()
    top, staged = _top(base), base / 'update'
    launcher = top / {'win32': 'DitherPie.exe', 'darwin': 'MacOS/DitherPie'}.get(sys.platform, 'DitherPie')
    values = [str(value) for value in (base, _inner(staged), staged, top, launcher, pid)]
    folder = Path(tempfile.mkdtemp(prefix='ditherpie-update-'))
    if sys.platform == 'win32':
        script = folder / 'update.ps1'
        script.write_text(POWERSHELL, encoding='utf-8-sig')
        shell = Path(os.environ.get('SystemRoot', r'C:\Windows'), 'System32/WindowsPowerShell/v1.0/powershell.exe')
        return [str(shell), '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', str(script), *values]
    script = folder / 'update.sh'
    script.write_text(SHELL, encoding='utf-8', newline='\n')
    return ['/bin/sh', str(script), *values]


def restart():
    """Hand over to the swap script. The caller closes this application next."""
    options = dict(start_new_session=True)
    if sys.platform == 'win32':
        options = dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
    # The working folder must be outside the folders that are about to move.
    subprocess.Popen(
        swap_command(os.getpid()), cwd=tempfile.gettempdir(), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options,
    )


def clean():
    """Remove what an applied or abandoned update left. Slow for the old Python: run it late and off the main thread."""
    if current() and not pending():
        for name in ('update', 'old'):
            shutil.rmtree(_base() / name, ignore_errors=True)
