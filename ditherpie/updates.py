"""New-version notice for packaged releases.

A release folder carries a VERSION file next to app/. A source checkout has
none and updates with git, so nothing here uses the network there.
"""

import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from .neural_runtime import home

PAGE = 'https://github.com/dobrosketchkun/dither_pie/releases/latest'
LATEST = 'https://api.github.com/repos/dobrosketchkun/dither_pie/releases/latest'
VERSION = Path(__file__).resolve().parents[2] / 'VERSION'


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


def newer(timeout=6):
    """The latest published version tag if it is newer than this release, else None."""
    mine = current()
    if not mine:
        return None
    try:
        request = Request(LATEST, headers={'User-Agent': 'DitherPie', 'Accept': 'application/vnd.github+json'})
        with urlopen(request, timeout=timeout) as reply:
            tag = json.load(reply)['tag_name']
        latest = numbers(tag)
    except Exception:  # Offline, rate limited, changed API: the notice is optional.
        return None
    return tag if latest and latest > numbers(mine) else None
