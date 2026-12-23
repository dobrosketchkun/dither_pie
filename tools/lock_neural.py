"""Write requirements-neural.lock.json: the exact PyTorch files a packaged release installs on demand.

    python tools/lock_neural.py                  every entry this system can resolve
    python tools/lock_neural.py linux-x64-cuda   only the named entries

pip resolves each entry without installing anything. Entries are merged into
the existing file, so review the diff before committing. pip evaluates
"platform_system" markers for the system it runs on, and the GPU builds list
their NVIDIA libraries behind those markers. Resolve the Windows GPU entry on
Windows and the Linux GPU entry on Linux (WSL works).
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'requirements-neural.lock.json'
PYTHON = '3.12'
CPU = ('2.16.0', '0.29.2')
# The newest CUDA 12 build. CUDA 13 builds need a 580-series driver and drop cards older than RTX 20 and GTX 16.
GPU = ('2.14.1', '0.29.1')
CUDA = 'cu126'
# Already inside every release, so torch shares them.
BUNDLED = {'numpy', 'pillow'}
# Everything a glibc 2.28 system accepts. The NVIDIA libraries use tags between the common ones.
LINUX = [f'manylinux_2_{minor}_x86_64' for minor in range(28, 4, -1)] + ['manylinux2014_x86_64', 'manylinux1_x86_64']
# name: (pip platform tags, PyTorch index or None for PyPI, system that must resolve it or None for any, versions)
ENTRIES = {
    'windows-x64': (['win_amd64'], None, None, CPU),
    'windows-x64-cuda': (['win_amd64'], CUDA, 'win32', GPU),
    # PyPI's Linux build is the GPU one. The CPU build has its own index.
    'linux-x64': (LINUX, 'cpu', None, CPU),
    'linux-x64-cuda': (LINUX, CUDA, 'linux', GPU),
    'macos-arm64': (['macosx_11_0_arm64', 'macosx_12_0_arm64', 'macosx_14_0_arm64'], None, None, CPU),
}


def size(url):
    with urlopen(Request(url, method='HEAD')) as response:
        return int(response.headers['Content-Length'])


def resolve(platforms, index, torch, vision):
    extra = ['--index-url', f'https://download.pytorch.org/whl/{index}',
             '--extra-index-url', 'https://pypi.org/simple'] if index else []
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder, 'report.json')
        command = [
            sys.executable, '-m', 'pip', 'install', '--dry-run', '--ignore-installed', '--quiet',
            '--disable-pip-version-check', '--report', str(report), '--only-binary=:all:', '--target', folder,
            '--python-version', PYTHON, '--implementation', 'cp', '--abi', 'cp' + PYTHON.replace('.', ''),
            *extra, f'torch=={torch}', f'torchvision=={vision}',
        ]
        for name in platforms:
            command += ['--platform', name]
        subprocess.run(command, check=True)
        items = []
        for entry in json.loads(report.read_text(encoding='utf-8'))['install']:
            if entry['metadata']['name'].lower() in BUNDLED:
                continue
            info = entry['download_info']
            url = info['url']
            items.append(dict(
                name=url.rsplit('/', 1)[1].split('#')[0].replace('%2B', '+'),
                url=url, size=size(url), sha256=info['archive_info']['hashes']['sha256'],
            ))
        return sorted(items, key=lambda item: item['name'].lower())


def main():
    tag = 'cp' + PYTHON.replace('.', '')
    lock = json.loads(LOCK.read_text(encoding='utf-8')) if LOCK.exists() else {}
    if lock.get('python') != tag or not all('files' in entry for entry in lock.get('platforms', {}).values()):
        lock = dict(python=tag, platforms={})
    for key in sys.argv[1:] or ENTRIES:
        platforms, index, system, versions = ENTRIES[key]
        if system and system != sys.platform:
            print(f'{key}: skipped, resolve it on {system}')
            continue
        files = resolve(platforms, index, *versions)
        suffix = '-' + index if index and index != 'cpu' else ''
        lock['platforms'][key] = dict(tag=f'{tag}-torch{versions[0]}{suffix}', files=files)
        print(f'{key}: {len(files)} files, {sum(item["size"] for item in files) / 1e6:.0f} MB')
    lock['platforms'] = {key: lock['platforms'][key] for key in ENTRIES if key in lock['platforms']}
    LOCK.write_text(json.dumps(lock, indent=1) + '\n', encoding='utf-8')
    missing = [key for key in ENTRIES if key not in lock['platforms']]
    if missing:
        print('Not in the lock file yet:', ', '.join(missing))


if __name__ == '__main__':
    main()
