"""Local JSON storage shared by desktop preferences and custom palettes."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json_atomic(path, data):
    """Only replace the original once the complete document is on disk."""
    path = Path(path)
    staged = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                prefix=f'.{path.name}.', delete=False) as stream:
            staged = Path(stream.name)
            json.dump(data, stream, indent=4, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)
    except (TypeError, ValueError, OSError) as error:
        raise OSError(f'Could not save {path}: {error}') from error
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def check_writable_after_load(path, load_error):
    if load_error and Path(path).exists():
        raise OSError(f'{path} could not be loaded and was left untouched. '
                      f'Repair it and restart, or move it aside and retry.\n{load_error}')
