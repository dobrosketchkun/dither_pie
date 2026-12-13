"""
Utility functions for the dithering application.
"""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from PIL import Image
import numpy as np

from ditherpie.json_store import check_writable_after_load, write_json_atomic
from ditherpie.dithering_lib import (
    ALPHA_CAPABLE_FORMATS,
    has_actual_transparency,
    image_has_alpha_channel,
    split_alpha,
)

__all__ = [
    'publish_new',
    # Functions
    'load_palettes_from_file',
    'save_palettes_to_file',
    'hex_to_rgb',
    'rgb_to_hex',
    'palette_from_hex_list',
    'import_lospec_palette',
    'compute_even_dimensions',
    'estimate_video_memory_usage',
    'validate_video_file',
    'validate_image_file',
    'get_image_info',
    'ensure_rgb',
    # Transparency helpers (re-exported from dithering_lib for GUI/CLI use)
    'has_actual_transparency',
    'image_has_alpha_channel',
    'split_alpha',
    'ALPHA_CAPABLE_FORMATS',
    'format_supports_alpha',
    'alpha_save_filetypes',
    'check_save_format',
    # Classes
    'PaletteManager',
]


def save_image_atomic(image: Image.Image, destination, *, overwrite=True, **options):
    """Encode alongside the target so failed saves leave existing files intact."""
    destination = Path(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='dither_') as folder:
        staged = Path(folder) / destination.name
        image.save(staged, **options)
        if overwrite:
            os.replace(staged, destination)
        else:
            publish_new(staged, destination)


def publish_new(staged, destination):
    """Publish a complete staged file on the same filesystem without replacing anything."""
    if os.name == 'nt':
        os.rename(staged, destination)
    else:
        os.link(staged, destination)


def _validate_palettes(palettes):
    if not isinstance(palettes, list):
        raise ValueError('Expected a list of palettes')
    for palette in palettes:
        if not isinstance(palette, dict) or not isinstance(palette.get('name'), str):
            raise ValueError('Expected a named palette')
        colors = palette.get('colors')
        if not isinstance(colors, list) or not colors or not all(
                isinstance(c, str) and re.fullmatch(r'#?[0-9a-fA-F]{6}', c) for c in colors):
            raise ValueError(f"Invalid colors in palette {palette['name']!r}")


def load_palettes_from_file(filepath: str = "palette.json") -> List[Dict]:
    """A missing library is empty. An unreadable one needs recovery."""
    try:
        with open(filepath, encoding='utf-8') as stream:
            palettes = json.load(stream)
    except FileNotFoundError:
        return []
    _validate_palettes(palettes)
    return palettes


def save_palettes_to_file(palettes: List[Dict], filepath: str = "palette.json"):
    try:
        _validate_palettes(palettes)
    except ValueError as error:
        raise OSError(f'Cannot save {filepath}: {error}') from error
    write_json_atomic(filepath, palettes)


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """
    Convert hex color string to RGB tuple.
    
    Args:
        hex_color: Hex string like "#FF0000" or "FF0000"
        
    Returns:
        RGB tuple (r, g, b)
    """
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """
    Convert RGB tuple to hex color string.
    
    Args:
        rgb: RGB tuple (r, g, b)
        
    Returns:
        Hex string like "#FF0000"
    """
    return f'#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}'


def palette_from_hex_list(hex_list: List[str]) -> List[Tuple[int, int, int]]:
    """
    Convert list of hex colors to palette (list of RGB tuples).
    
    Args:
        hex_list: List of hex color strings
        
    Returns:
        List of RGB tuples
    """
    return [hex_to_rgb(h) for h in hex_list]


def import_lospec_palette(url: str) -> Optional[Dict]:
    """
    Import a palette from lospec.com URL.
    
    Args:
        url: Lospec palette URL
        
    Returns:
        Dictionary with 'name' and 'colors' keys, or None if failed
    """
    try:
        # Extract palette slug from URL
        # e.g., https://lospec.com/palette-list/my-palette -> my-palette
        slug = url.rstrip('/').split('/')[-1]
        
        # Lospec API endpoint
        api_url = f"https://lospec.com/palette-list/{slug}.json"
        
        import requests
        response = requests.get(api_url, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        # Convert hex colors to RGB tuples
        colors = [hex_to_rgb(f"#{c}") for c in data.get('colors', [])]
        
        if not colors:
            return None
        
        return {
            'name': data.get('name', slug),
            'colors': [rgb_to_hex(c) for c in colors]
        }
        
    except Exception as e:
        print(f"Error importing from Lospec: {e}")
        return None


def compute_even_dimensions(orig_w: int, orig_h: int, max_size: int) -> Tuple[int, int]:
    """
    Compute target dimensions such that the smaller side is close to max_size 
    and both dimensions are even (required for video codecs like libx264).
    
    Args:
        orig_w: Original width
        orig_h: Original height
        max_size: Target size for smaller dimension
        
    Returns:
        Tuple of (target_width, target_height)
    """
    if orig_w >= orig_h:
        # Landscape: use max_size as the target height
        target_h = max_size if max_size % 2 == 0 else max_size - 1
        target_w = int(round((orig_w / orig_h) * target_h))
        if target_w % 2 != 0:
            target_w += 1
    else:
        # Portrait: use max_size as the target width
        target_w = max_size if max_size % 2 == 0 else max_size - 1
        target_h = int(round((orig_h / orig_w) * target_w))
        if target_h % 2 != 0:
            target_h += 1
    
    return target_w, target_h


def estimate_video_memory_usage(width: int, height: int, frame_count: int) -> float:
    """
    Estimate memory usage for video processing in MB.
    
    Args:
        width: Video width
        height: Video height
        frame_count: Number of frames
        
    Returns:
        Estimated memory usage in megabytes
    """
    # Rough estimate: each frame is ~3 bytes per pixel (RGB) + overhead
    bytes_per_frame = width * height * 3 * 1.5  # 1.5x for overhead
    total_mb = (bytes_per_frame * frame_count) / (1024 * 1024)
    return total_mb


def validate_video_file(filepath: str) -> bool:
    """
    Check if file is a valid video file.
    
    Args:
        filepath: Path to video file
        
    Returns:
        True if valid video file
    """
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
    ext = os.path.splitext(filepath)[1].lower()
    return ext in video_extensions and os.path.exists(filepath)


def validate_image_file(filepath: str) -> bool:
    """
    Check if file is a valid image file.
    
    Args:
        filepath: Path to image file
        
    Returns:
        True if valid image file
    """
    image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp'}
    ext = os.path.splitext(filepath)[1].lower()
    return ext in image_extensions and os.path.exists(filepath)


def get_image_info(filepath: str) -> Optional[Dict]:
    """
    Get basic image information.
    
    Args:
        filepath: Path to image file
        
    Returns:
        Dictionary with width, height, mode, format
    """
    try:
        with Image.open(filepath) as img:
            return {
                'width': img.width,
                'height': img.height,
                'mode': img.mode,
                'format': img.format
            }
    except Exception as e:
        print(f"Error getting image info: {e}")
        return None


def format_supports_alpha(filepath) -> bool:
    """True if the file extension names a format that can store an alpha channel."""
    return Path(filepath).suffix.lower() in ALPHA_CAPABLE_FORMATS


def alpha_save_filetypes(has_alpha: bool) -> List[Tuple[str, str]]:
    """
    Build the filetypes list for a save dialog.

    When the image has real transparency, only alpha-capable formats are
    offered - we refuse to flatten silently rather than quietly discarding
    what the user can see in the preview.
    """
    if has_alpha:
        return [
            ("PNG files", "*.png"),
            ("WebP files", "*.webp"),
            ("TIFF files", "*.tiff"),
        ]
    return [
        ("PNG files", "*.png"),
        ("JPEG files", "*.jpg"),
        ("All files", "*.*"),
    ]


def check_save_format(image: Image.Image, filepath) -> Optional[str]:
    """
    Validate that filepath's format can represent the image.

    Returns None if the save is fine, or an explanatory message if it is not.

    Restricting a save dialog's filetypes list is not sufficient on its own:
    asksaveasfilename lets the user type any extension regardless of the
    dropdown, and the CLI takes its output path straight from a config file.
    This is the check that actually holds the line.
    """
    if not image_has_alpha_channel(image):
        return None
    if not has_actual_transparency(image):
        return None
    if format_supports_alpha(filepath):
        return None
    ext = Path(filepath).suffix.lower() or "(no extension)"
    return (f"This image has transparency, which the {ext} format cannot store. "
            f"Save it as PNG, WebP or TIFF instead.")


def ensure_rgb(image: Image.Image) -> Image.Image:
    """
    Ensure image is in RGB mode.
    
    Args:
        image: PIL Image
        
    Returns:
        Image in RGB mode
    """
    if image.mode != 'RGB':
        return image.convert('RGB')
    return image


class PaletteManager:
    """
    Manages custom palettes with loading, saving, and validation.
    """
    
    def __init__(self, filepath: str = "palette.json"):
        self.filepath = filepath
        self.palettes = []
        self.load()
    
    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple."""
        return hex_to_rgb(hex_color)
    
    def load(self):
        """Keep invalid libraries intact until the user recovers them."""
        try:
            self.palettes = load_palettes_from_file(self.filepath)
            self.load_error = None
        except (OSError, ValueError) as error:
            self.load_error = str(error)
            print(f'Error loading {self.filepath}: {error}')

    def save(self):
        self._commit(self.palettes)

    def _commit(self, palettes):
        check_writable_after_load(self.filepath, self.load_error)
        save_palettes_to_file(palettes, self.filepath)
        self.palettes = palettes
        self.load_error = None

    def add_palette(self, name: str, colors: List[str]):
        updated = self.palettes.copy()
        for index, palette in enumerate(updated):
            if palette['name'] == name:
                updated[index] = dict(palette, colors=list(colors))
                break
        else:
            updated.append({'name': name, 'colors': list(colors)})
        self._commit(updated)

    def remove_palette(self, name: str):
        self._commit([p for p in self.palettes if p['name'] != name])

    def get_palette(self, name: str) -> Optional[Dict]:
        """Get palette by name."""
        for pal in self.palettes:
            if pal['name'] == name:
                return pal
        return None
    
    def get_palette_colors_rgb(self, name: str) -> Optional[List[Tuple[int, int, int]]]:
        """Get palette colors as RGB tuples."""
        pal = self.get_palette(name)
        if pal:
            return palette_from_hex_list(pal['colors'])
        return None
    
    def list_palette_names(self) -> List[str]:
        """Get list of all palette names."""
        return [p['name'] for p in self.palettes]
