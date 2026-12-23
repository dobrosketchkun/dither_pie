"""Shared neural and nearest-neighbor pixelization for images and video frames."""

import sys
from threading import Lock
from typing import Optional, Tuple
from PIL import Image

__all__ = ['NeuralPixelizer', 'pixelize_regular']

# Measured on CPU with PyTorch 2.16: memory grows by 1.7-2.3 GiB per megapixel
# the network receives, on top of the loaded model.
CPU_GIB_PER_MEGAPIXEL = 2.4
# Measured on an RTX 3060 with PyTorch 2.14 and CUDA 12.6: 3.0-3.4 GiB of video memory reserved per megapixel.
GPU_GIB_PER_MEGAPIXEL = 3.2


def free_memory():
    """Physical memory available right now in bytes, or None when the system does not say."""
    try:
        if sys.platform == 'win32':
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ('total', 'available', 'total_page', 'free_page', 'total_virtual', 'free_virtual', 'extended')
                ]

            status = Status(length=ctypes.sizeof(Status))
            return status.available if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        if sys.platform == 'darwin':
            import subprocess

            lines = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=5).stdout.splitlines()
            page = int(lines[0].split('page size of')[1].split()[0])
            pages = {key: int(value.strip().rstrip('.')) for key, value in (line.split(':') for line in lines[1:] if ':' in line)}
            return page * sum(pages[name] for name in ('Pages free', 'Pages inactive', 'Pages speculative'))
        with open('/proc/meminfo', encoding='ascii') as stream:
            for line in stream:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def check_memory(width, height, max_size, available, per_megapixel=CPU_GIB_PER_MEGAPIXEL,
                 where='on the CPU', free='{:.1f} GB is free', comfortable=None):
    """Refuse a run that cannot fit in free memory. The system would swap until it stalls.

    comfortable is the part of the free memory that runs at full speed, used for the suggested size.
    """
    short, long = sorted((width, height))
    megapixels = (max_size * 4) ** 2 * long / short / 1e6
    needed = megapixels * per_megapixel * 2 ** 30
    if available is None or needed <= available:
        return
    comfortable = available if comfortable is None else comfortable
    fits = int((comfortable / needed) ** 0.5 * max_size) // 2 * 2
    advice = f'Try a shorter edge of {fits} or less.' if fits >= 8 else 'Close other programs first.'
    raise MemoryError(
        f'Neural pixelize at {max_size} needs about {needed / 2 ** 30:.0f} GB of memory {where}. '
        f'{free.format(available / 2 ** 30)}. {advice}'
    )


def check_gpu_memory(width, height, max_size):
    import torch

    video = torch.cuda.mem_get_info()[0]
    # Windows lets a GPU job spill into system memory, where it crawls and then
    # stalls the computer just like a CPU run. Elsewhere video memory is the limit.
    spill = (free_memory() or 0) if sys.platform == 'win32' else 0
    free = f'{video / 2 ** 30:.1f} GB of video memory is free'
    check_memory(width, height, max_size, video + spill, GPU_GIB_PER_MEGAPIXEL, 'on the GPU', free, video)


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
            from .neural_runtime import hint
            raise RuntimeError(f'Neural pixelization requires PyTorch. {hint()}') from error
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
                instance._device = device
                cls._instances[device] = instance
            return cls._instances[device]

    def pixelize(self, image: Image.Image, max_size: int) -> Image.Image:
        from models.pixelization import resized
        device = getattr(self, '_device', None)
        if device == 'cpu':
            check_memory(image.width, image.height, max_size, free_memory())
        elif device == 'cuda':
            check_gpu_memory(image.width, image.height, max_size)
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
