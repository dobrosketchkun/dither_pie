"""Shared neural and nearest-neighbor pixelization for images and video frames."""

from threading import Lock
from typing import Optional, Tuple
from PIL import Image

__all__ = ['NeuralPixelizer', 'pixelize_regular']


class NeuralPixelizer:
    """
    Wrapper for neural pixelization model with caching to avoid reloading.
    This prevents the major performance bottleneck in the original code.
    """
    
    _instances = {}
    _lock = Lock()

    @classmethod
    def is_loaded(cls):
        return bool(cls._instances)

    def __new__(cls, device: Optional[str] = None):
        try:
            import torch
        except ModuleNotFoundError as error:
            raise RuntimeError('Neural pixelization requires the neural build or requirements.txt.') from error
        from models.pixelization import Model

        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        with cls._lock:
            if device not in cls._instances:
                model = Model(device=device)
                model.load()
                # Publish a fully initialized instance only. A failed load
                # can then be retried without restarting the desktop app.
                instance = super().__new__(cls)
                instance._model = model
                cls._instances[device] = instance
            return cls._instances[device]

    def pixelize(self, image: Image.Image, max_size: int) -> Image.Image:
        from models.pixelization import resized
        result = self._model.pixelize_image(resized(image, max_size * 4))
        size = self._compute_even_dimensions(*result.size, max_size)
        return result.resize(size, Image.Resampling.NEAREST)

    @staticmethod
    def _compute_even_dimensions(orig_w: int, orig_h: int, max_size: int) -> Tuple[int, int]:
        """Compute even dimensions for video codec compatibility."""
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 2:
            raise ValueError("max_size must be an integer of at least 2")
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError("Image dimensions must be positive")
        if orig_w >= orig_h:
            target_h = max_size if max_size % 2 == 0 else max_size - 1
            target_w = int(round((orig_w / orig_h) * target_h))
            if target_w % 2 != 0:
                target_w += 1
        else:
            target_w = max_size if max_size % 2 == 0 else max_size - 1
            target_h = int(round((orig_h / orig_w) * target_w))
            if target_h % 2 != 0:
                target_h += 1
        return target_w, target_h


def pixelize_regular(image: Image.Image, max_size: int) -> Image.Image:
    """
    Regular pixelization using nearest-neighbor interpolation.
    
    Args:
        image: Input PIL Image
        max_size: Target size for smaller dimension
        
    Returns:
        Pixelized PIL Image with even dimensions
    """
    orig_w, orig_h = image.size
    target_w, target_h = NeuralPixelizer._compute_even_dimensions(orig_w, orig_h, max_size)
    resized = image.resize((target_w, target_h), Image.Resampling.NEAREST)
    # NEAREST never blends, so alpha stays exactly as it was - preserve it.
    # Anything without an alpha channel still comes back as RGB, unchanged.
    if resized.mode == 'RGBA':
        return resized
    return resized.convert('RGB')
