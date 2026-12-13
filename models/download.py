"""Explicit, resumable downloads. Importing this module never uses the network."""

from pathlib import Path
import tempfile

from .verify_models import SHA256, SIZES, digest, destination, missing_models

BASE = 'https://huggingface.co/ashleykleynhans/pixelization/resolve/ff185de03d570da176c1ca96846ff76fe8d38efe/'


class Cancelled(Exception):
    pass


def check_runtime():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as error:
        raise RuntimeError(
            'PyTorch and torchvision could not load. Install requirements.txt or use a neural '
            f'Windows build.\n{error}'
        ) from error


def _transfer(name, folder, progress, stop):
    import requests

    total = SIZES[name]
    target = folder / name
    partial = target.with_suffix('.pth.part')
    offset = partial.stat().st_size if partial.is_file() and not partial.is_symlink() else 0
    if offset >= total:
        offset = 0
    headers = {'Accept-Encoding': 'identity'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    progress(name, offset, total)
    with requests.get(BASE + name, stream=True, headers=headers, timeout=(8, 20)) as response:
        response.raise_for_status()
        if response.status_code == 200:
            offset = 0  # Server ignored Range. Start a clean transfer.
        elif response.status_code != 206 or response.headers.get('Content-Range') != (
            f'bytes {offset}-{total - 1}/{total}'
        ):
            raise ValueError(f'Unexpected download range for {name}.')
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
            temp = Path(stream.name)
            received = 0
            try:
                if offset:
                    with partial.open('rb') as previous:
                        while received < offset:
                            block = previous.read(min(1024 * 1024, offset - received))
                            if not block:
                                raise OSError('Incomplete local download. Please retry.')
                            stream.write(block)
                            received += len(block)
                for block in response.iter_content(256 * 1024):
                    if stop and stop.is_set():
                        raise Cancelled()
                    if received + len(block) > total:
                        raise ValueError(f'Unexpected file size for {name}.')
                    stream.write(block)
                    received += len(block)
                    progress(name, received, total)
                if received != total:
                    raise OSError(f'Incomplete download of {name}. Please retry.')
                stream.close()
                if digest(temp) != SHA256[name]:
                    partial.unlink(missing_ok=True)
                    raise ValueError(
                        f'SHA-256 verification failed for {name}. Retry to download a fresh copy.'
                    )
                if stop and stop.is_set():
                    raise Cancelled()
                temp.replace(target)
                partial.unlink(missing_ok=True)
            finally:
                stream.close()
                if offset < received < total and temp.exists():
                    temp.replace(partial)
                temp.unlink(missing_ok=True)


def download(names, folder, progress, stop=None):
    for name in names:
        if stop and stop.is_set():
            raise Cancelled()
        _transfer(name, folder, progress, stop)


def install():
    check_runtime()
    names = missing_models()
    if not names:
        print('Both neural models are already verified.')
        return
    folder = destination()
    print(f'Downloading neural models to {folder}')
    last = None

    def report(name, done, total):
        nonlocal last
        step = name, done * 10 // total
        if step != last:
            print(f'{name}  {done / 1e6:.1f} / {total / 1e6:.1f} MB', flush=True)
            last = step

    download(names, folder, report)
    print('Neural models verified and ready.')
