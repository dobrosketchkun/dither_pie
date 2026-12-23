"""On-demand PyTorch for packaged releases.

A release launcher sets DITHER_PIE_HOME. Without it (any source checkout)
nothing here installs or changes anything: PyTorch comes from the user's own
environment. Importing this module never uses the network.
"""

import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

LOCK = Path(__file__).resolve().parents[1] / 'requirements-neural.lock.json'
CHECK = 'import torch, torchvision'
GPU_CHECK = (
    '; assert torch.cuda.is_available(), "PyTorch cannot use this NVIDIA GPU. '
    'Update the NVIDIA driver and retry, or install the CPU version."'
)


def home():
    value = os.environ.get('DITHER_PIE_HOME')
    return Path(value).expanduser().resolve() if value else None


def platform_key():
    machine = platform.machine().lower()
    if machine in ('amd64', 'x86_64'):
        return {'win32': 'windows-x64', 'linux': 'linux-x64'}.get(sys.platform)
    if machine in ('arm64', 'aarch64') and sys.platform == 'darwin':
        return 'macos-arm64'
    return None


def _lock():
    try:
        lock = json.loads(LOCK.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if lock.get('python') != f'cp{sys.version_info.major}{sys.version_info.minor}':
        return None
    return lock


def _entry(gpu=False):
    """The pinned build for this interpreter and platform, or None when there is none."""
    key = platform_key()
    return ((_lock() or {}).get('platforms', {}).get(f'{key}-cuda' if gpu else key)) if key else None


_nvidia = None


def has_nvidia_gpu():
    """Whether the NVIDIA driver reports a GPU. Checked once."""
    global _nvidia
    if _nvidia is None:
        tool = shutil.which('nvidia-smi')
        try:
            _nvidia = bool(tool) and subprocess.run(
                [tool, '-L'], capture_output=True, timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
            ).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _nvidia = False
    return _nvidia


def gpu_offered():
    return bool(_entry(True)) and has_nvidia_gpu()


def installable():
    return home() is not None and bool(_entry())


def download_size(gpu=False):
    return sum(item['size'] for item in (_entry(gpu) or {}).get('files', []))


def hint():
    if installable():
        return 'Run the command-line launcher with --download-models, or use Neural pixelize in the desktop app.'
    return 'Install requirements.txt.'


def _folders():
    from models.verify_models import user_data

    return list(dict.fromkeys([home() / 'runtime', user_data() / 'runtime']))


def installed(gpu=None):
    """Folder of the installed runtime. gpu=None accepts either build and prefers the GPU one."""
    if not home():
        return None
    for wanted in ((True, False) if gpu is None else (gpu,)):
        entry = _entry(wanted)
        for folder in _folders() if entry else ():
            if (folder / entry['tag']).is_dir():
                return folder / entry['tag']
    return None


_dll_folders = []


def expose(folder):
    """Put a runtime folder on the import path, after the bundled packages so torch shares their numpy and Pillow."""
    folder = Path(folder)
    if sys.platform == 'win32':
        # GPU builds that ship the NVIDIA libraries as separate packages look for
        # them only in a regular site-packages folder. Register them for Windows.
        for path in [*folder.glob('nvidia/*/bin'), *folder.glob('nvidia/*/bin/x86_64')]:
            if path.is_dir():
                _dll_folders.append(os.add_dll_directory(str(path)))  # Kept: closing the handle unregisters it.
    sys.path.append(str(folder))
    importlib.invalidate_caches()


def activate():
    """Make an installed runtime importable. Returns whether one is installed."""
    folder = installed()
    if folder is None:
        return False
    if str(folder) not in sys.path:
        if 'torch' not in sys.modules:
            spare = installed(False)
            if spare and spare != folder:
                shutil.rmtree(spare, ignore_errors=True)  # Left from before a switch to the GPU build.
            # Switching builds: the other one must not be found first.
            parents = [str(root) for root in _folders()]
            sys.path[:] = [item for item in sys.path if str(Path(item).parent) not in parents]
        expose(folder)
    return True


def destination():
    # Probe by writing a temporary file since access checks can miss Windows ACLs.
    for folder in _folders():
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder):
                return folder
        except OSError as error:
            last = error
    raise OSError(f'Cannot write the PyTorch files. {last}')


def _run(command, stop):
    from models.download import Cancelled

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        while True:
            try:
                code = process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if stop and stop.is_set():
                    process.kill()
                    process.wait()
                    raise Cancelled() from None
        if code:
            log.seek(0)
            lines = log.read().decode('utf-8', 'replace').strip().splitlines()
            if lines and lines[-1].startswith('AssertionError: '):
                raise RuntimeError(lines[-1][16:])  # Our own check, already worded for the user.
            raise RuntimeError('\n'.join(lines[-3:])[-500:])


def install(progress, stop=None, gpu=False):
    """Download the pinned wheels, unpack them offline, and publish only a runtime that works.

    progress(label, done, total) counts bytes across all files. The GPU build
    is published only if PyTorch can use the GPU. A build that is already
    imported stays in use until the program restarts.
    """
    from models.download import Cancelled, _transfer
    from models.verify_models import digest

    entry = _entry(gpu)
    if home() is None or not entry:
        raise RuntimeError('This copy of Dither Pie cannot install PyTorch. Install requirements.txt.')
    items, tag = entry['files'], entry['tag']
    root = destination()
    stage = root / (tag + '.partial')
    cache, site = stage / 'wheels', stage / 'site'
    cache.mkdir(parents=True, exist_ok=True)
    total = sum(item['size'] for item in items)
    done = 0
    for item in items:
        if stop and stop.is_set():
            raise Cancelled()
        name, size = item['name'], item['size']
        path = cache / name
        if not (path.is_file() and path.stat().st_size == size and digest(path) == item['sha256']):
            _transfer(
                name, cache, lambda _, received, __, base=done: progress(name, base + received, total),
                stop, item['url'], size, item['sha256'],
            )
        done += size
        progress(name, done, total)
    progress('Installing PyTorch…', total, total)
    shutil.rmtree(site, ignore_errors=True)
    try:
        _run([
            sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile',
            '--disable-pip-version-check', '--target', str(site),
            *(str(cache / item['name']) for item in items),
        ], stop)
        check = CHECK + (GPU_CHECK if gpu else '')
        script = (
            'import sys; sys.path.insert(0, sys.argv[2]); from ditherpie.neural_runtime import expose; '
            f'expose(sys.argv[1]); {check}'
        )
        _run([sys.executable, '-c', script, str(site), str(LOCK.parent)], stop)
    except BaseException:
        # Verified wheels stay for a quick retry. A half-unpacked runtime does not.
        shutil.rmtree(site, ignore_errors=True)
        raise
    final = root / tag
    shutil.rmtree(final, ignore_errors=True)
    site.replace(final)
    shutil.rmtree(stage, ignore_errors=True)
    other = installed(not gpu)
    if other and 'torch' not in sys.modules:
        shutil.rmtree(other, ignore_errors=True)  # One build is enough. A loaded one is left alone.
    activate()
    return final
