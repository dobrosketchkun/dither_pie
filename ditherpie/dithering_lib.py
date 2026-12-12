"""
A Python library providing dithering strategies, color-reduction, gamma transforms,
and multiple dithering methods, now including a "hybrid dithering" approach.
Use this as a standalone library or import it from your application.
"""

import math
import os
import numpy as np
from enum import Enum
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
from scipy.spatial import KDTree
from scipy.ndimage import uniform_filter, distance_transform_edt
from ditherpie.runtime_config import configure_windows_cpu_detection
configure_windows_cpu_detection()

try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except Exception:
    njit = None
    _NUMBA_AVAILABLE = False


# Pool workers receive a per-process budget in video_processor. Large single
# images may still use the full CPU. Small queries cost more to split than run.
_query_thread_limit = os.cpu_count() or 1


def _query_workers(pixels):
    return max(1, min(_query_thread_limit, len(pixels) // 4096))


# -------------------- Public API --------------------

__all__ = [
    # Enums
    'DitherMode',
    'PixelizeMethod',
    'PaletteSource',
    # Main classes
    'ImageDitherer',
    'ColorReducer',
    'DitherUtils',
    # Strategy base class
    'BaseDitherStrategy',
    # Error diffusion kernel definitions
    'ErrorDiffusionKernel',
    # Individual strategies (for advanced usage)
    'NoDitherStrategy',
    'MatrixDitherStrategy',
    'BayerDitherStrategy',
    'BlueNoiseDitherStrategy',
    'InterleavedGradientNoiseDitherStrategy',
    'ErrorDiffusionDitherStrategy',
    'OstromoukhovDitherStrategy',
    'RiemersmaDitherStrategy',
    'PolkaDotDitherStrategy',
    'WaveletDitherStrategy',
    'AdaptiveVarianceDitherStrategy',
    'PerceptualDitherStrategy',
    'HybridDitherStrategy',
    'HalftoneDitherStrategy',
    # Utility functions
    'generate_blue_noise',
    # Alpha / transparency helpers
    'image_has_alpha_channel',
    'has_actual_transparency',
    'split_alpha',
    'bleed_fill',
    'ALPHA_CAPABLE_FORMATS',
]

# -------------------- Enumerations --------------------

class DitherMode(Enum):
    """Available dithering algorithms."""
    NONE = "none"
    BAYER = "bayer"
    ERROR_DIFFUSION = "error_diffusion"
    RIEMERSMA = "riemersma"
    BLUE_NOISE = "blue_noise"
    INTERLEAVED_GRADIENT_NOISE = "IGN"
    POLKA_DOT = "polka_dot"
    WAVELET = "wavelet"
    ADAPTIVE_VARIANCE = "adaptive_variance"
    PERCEPTUAL = "perceptual"
    HYBRID = "hybrid"
    HALFTONE = "halftone"
    OSTROMOUKHOV = "ostromoukhov"
    COLOR_MATCH = "color_match"
    YLILUOMA = "yliluoma"
    KNOLL = "knoll"
    VOID_CLUSTER = "void_cluster"
    DOT_DIFFUSION = "dot_diffusion"
    CLUSTERED = "clustered"
    STRUCTURE = "structure"
    TEMPORAL = "temporal"


EXTRA_MODES = {DitherMode.COLOR_MATCH, DitherMode.YLILUOMA, DitherMode.KNOLL,
               DitherMode.VOID_CLUSTER, DitherMode.DOT_DIFFUSION, DitherMode.CLUSTERED,
               DitherMode.STRUCTURE, DitherMode.TEMPORAL}


class PixelizeMethod(Enum):
    """Pixelization methods available for image/video processing."""
    NONE = "none"
    REGULAR = "regular"
    NEURAL = "neural"
    SNAPPER = "snapper"


class PaletteSource(Enum):
    """Palette generation sources."""
    MEDIAN_CUT = "median_cut"
    KMEANS = "kmeans"
    UNIFORM = "uniform"
    CUSTOM = "custom"
    FROM_FILE = "file"


# -------------------- Error Diffusion Kernels --------------------

class ErrorDiffusionKernel:
    """
    Predefined error diffusion kernels with weights and metadata.
    
    Each kernel is a dict with:
    - 'weights': List of (dx, dy, weight) tuples for error distribution
    - 'divisor': Sum of weights (for normalization, if not pre-normalized)
    - 'description': Human-readable description
    - 'rows': Number of rows the kernel spans (for documentation)
    """
    
    FLOYD_STEINBERG = {
        'weights': [
            (1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)
        ],
        'divisor': 16,
        'description': 'Classic Floyd-Steinberg (4 neighbors)',
        'rows': 2
    }
    
    JJN = {
        'weights': [
            (1, 0, 7), (2, 0, 5),
            (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
            (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1)
        ],
        'divisor': 48,
        'description': 'Jarvis-Judice-Ninke (12 neighbors, smooth gradients)',
        'rows': 3
    }
    
    STUCKI = {
        'weights': [
            (1, 0, 8), (2, 0, 4),
            (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
            (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)
        ],
        'divisor': 42,
        'description': 'Stucki (12 neighbors, photographic quality)',
        'rows': 3
    }
    
    BURKES = {
        'weights': [
            (1, 0, 8), (2, 0, 4),
            (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2)
        ],
        'divisor': 32,
        'description': 'Burkes (7 neighbors, fast)',
        'rows': 2
    }
    
    ATKINSON = {
        'weights': [
            (1, 0, 1), (2, 0, 1),
            (-1, 1, 1), (0, 1, 1), (1, 1, 1),
            (0, 2, 1)
        ],
        'divisor': 8,  # Only 6/8 distributed, loses 25% error intentionally
        'description': 'Atkinson (6 neighbors, classic Mac look)',
        'rows': 3
    }
    
    SIERRA = {
        'weights': [
            (1, 0, 5), (2, 0, 3),
            (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4), (2, 1, 2),
            (-1, 2, 2), (0, 2, 3), (1, 2, 2)
        ],
        'divisor': 32,
        'description': 'Sierra Full (10 neighbors, high quality)',
        'rows': 3
    }
    
    SIERRA_TWO_ROW = {
        'weights': [
            (1, 0, 4), (2, 0, 3),
            (-2, 1, 1), (-1, 1, 2), (0, 1, 3), (1, 1, 2), (2, 1, 1)
        ],
        'divisor': 16,
        'description': 'Sierra Two-Row (8 neighbors, balanced)',
        'rows': 2
    }
    
    SIERRA_LITE = {
        'weights': [
            (1, 0, 2),
            (-1, 1, 1), (0, 1, 1)
        ],
        'divisor': 4,
        'description': 'Sierra Lite (4 neighbors, fastest)',
        'rows': 2
    }
    
    @classmethod
    def get_kernel(cls, name: str) -> Dict[str, Any]:
        """Get kernel by name."""
        kernels = {
            'floyd_steinberg': cls.FLOYD_STEINBERG,
            'jjn': cls.JJN,
            'stucki': cls.STUCKI,
            'burkes': cls.BURKES,
            'atkinson': cls.ATKINSON,
            'sierra': cls.SIERRA,
            'sierra_two_row': cls.SIERRA_TWO_ROW,
            'sierra_lite': cls.SIERRA_LITE,
        }
        return kernels.get(name, cls.FLOYD_STEINBERG)
    
    @classmethod
    def list_kernels(cls) -> List[str]:
        """List all available kernel names."""
        return ['floyd_steinberg', 'jjn', 'stucki', 'burkes', 'atkinson', 
                'sierra', 'sierra_two_row', 'sierra_lite']


if _NUMBA_AVAILABLE:
    @njit(cache=True)
    def _error_diffusion_numba(work_2d: np.ndarray,
                               palette_arr: np.ndarray,
                               offsets: np.ndarray,
                               weights: np.ndarray,
                               divisor: float,
                               serpentine: bool,
                               mask_2d) -> np.ndarray:
        # mask_2d is a uint8 array (1 = real pixel) or None for "all real".
        # numba specializes per argument type, so the None case compiles with
        # the mask tests removed entirely.
        h = work_2d.shape[0]
        w = work_2d.shape[1]
        palette_len = palette_arr.shape[0]
        offsets_len = offsets.shape[0]

        for y in range(h):
            if serpentine and (y % 2 == 1):
                x_start = w - 1
                x_end = -1
                x_step = -1
                x_direction = -1
            else:
                x_start = 0
                x_end = w
                x_step = 1
                x_direction = 1

            for x in range(x_start, x_end, x_step):
                if mask_2d is not None and mask_2d[y, x] == 0:
                    continue
                r = work_2d[y, x, 0]
                g = work_2d[y, x, 1]
                b = work_2d[y, x, 2]
                if r < 0.0:
                    r = 0.0
                elif r > 255.0:
                    r = 255.0
                if g < 0.0:
                    g = 0.0
                elif g > 255.0:
                    g = 255.0
                if b < 0.0:
                    b = 0.0
                elif b > 255.0:
                    b = 255.0

                best_idx = 0
                best_dist = 1e20
                for i in range(palette_len):
                    dr = r - palette_arr[i, 0]
                    dg = g - palette_arr[i, 1]
                    db = b - palette_arr[i, 2]
                    dist = dr * dr + dg * dg + db * db
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = i

                chosen0 = palette_arr[best_idx, 0]
                chosen1 = palette_arr[best_idx, 1]
                chosen2 = palette_arr[best_idx, 2]
                work_2d[y, x, 0] = chosen0
                work_2d[y, x, 1] = chosen1
                work_2d[y, x, 2] = chosen2

                err0 = r - chosen0
                err1 = g - chosen1
                err2 = b - chosen2

                for k in range(offsets_len):
                    nx = x + offsets[k, 0] * x_direction
                    ny = y + offsets[k, 1]
                    if 0 <= nx < w and 0 <= ny < h:
                        if mask_2d is not None and mask_2d[ny, nx] == 0:
                            # Weight aimed at a non-pixel is dropped, not
                            # redistributed - same as Atkinson deliberately
                            # discarding a share of its error.
                            continue
                        wgt = weights[k] / divisor
                        work_2d[ny, nx, 0] += err0 * wgt
                        work_2d[ny, nx, 1] += err1 * wgt
                        work_2d[ny, nx, 2] += err2 * wgt

        for y in range(h):
            for x in range(w):
                v0 = work_2d[y, x, 0]
                if v0 < 0.0:
                    v0 = 0.0
                elif v0 > 255.0:
                    v0 = 255.0
                work_2d[y, x, 0] = v0

                v1 = work_2d[y, x, 1]
                if v1 < 0.0:
                    v1 = 0.0
                elif v1 > 255.0:
                    v1 = 255.0
                work_2d[y, x, 1] = v1

                v2 = work_2d[y, x, 2]
                if v2 < 0.0:
                    v2 = 0.0
                elif v2 > 255.0:
                    v2 = 255.0
                work_2d[y, x, 2] = v2

        return work_2d


def _mask_to_uint8(mask: Optional[np.ndarray], h: int, w: int) -> Optional[np.ndarray]:
    """
    Coerce an optional boolean mask into the uint8 array the numba kernels take.

    None is passed straight through rather than expanded to an all-ones array:
    numba compiles a separate specialization per argument type, so with a
    literal None the `mask_2d is None` tests inside the kernel fold away at
    compile time and the opaque path keeps its original instruction stream.
    """
    if mask is None:
        return None
    return np.ascontiguousarray(mask, dtype=np.uint8)


# -------------------- Base Classes for Dithering Strategies --------------------

class BaseDitherStrategy:
    """
    Base class for dithering strategies.
    Each strategy must implement a .dither(pixels, palette_arr, image_size) method
    that returns an array of shape (N,3), the same shape as 'pixels'.

    'mask' is an optional (H, W) boolean array marking which pixels are real.
    Strategies that diffuse error must not quantize a masked-out pixel and must
    not push error into one - otherwise error crosses the transparency boundary
    in both directions and corrupts the visible rim of a sprite. Strategies that
    decide each pixel independently can ignore it entirely; the caller overwrites
    masked-out pixels afterwards regardless.

    mask=None means "every pixel is real" and must behave exactly as before.
    """
    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError
    
    @staticmethod
    def get_parameter_info() -> Optional[Dict[str, Any]]:
        """Override to provide configurable parameters metadata."""
        return None
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Override to return current parameter values."""
        return {}


def _palette_query(tree, pixels, k):
    if len(pixels) >= 262144 and os.environ.get('DITHER_PIE_CUDA') == '1':
        from ditherpie.cuda_palette import optional_query
        result = optional_query(pixels, tree, k)
        if result is not None:
            return result
    return tree.query(pixels, k=k, workers=_query_workers(pixels))


class NoDitherStrategy(BaseDitherStrategy):
    """
    No dithering at all; simply assign each pixel to its nearest palette color.
    """
    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        tree = KDTree(palette_arr)
        _, idx = _palette_query(tree, pixels, 1)
        return palette_arr[idx, :]


# -------------------- Matrix-based Dithering (Bayer/Blue-Noise/Polka-Dot) --------------------

class MatrixDitherStrategy(BaseDitherStrategy):
    """
    Matrix-based dithering (Bayer, Blue-noise, polka-dot threshold, etc.).
    We compare the ratio of distances (nearest vs second-nearest color) to
    a threshold from a matrix, deciding which color to pick.
    """
    def __init__(self, threshold_matrix: np.ndarray):
        self.threshold_matrix = threshold_matrix

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        tree = KDTree(palette_arr)
        # nearest 2 palette colors
        distances, indices = _palette_query(tree, pixels, 2)
        dist_sq = distances ** 2
        dist_nearest = dist_sq[:, 0]
        dist_second = dist_sq[:, 1]
        total_dist = dist_nearest + dist_second
        factor = np.divide(dist_nearest, total_dist, out=np.zeros_like(total_dist), where=total_dist != 0)

        # tile threshold matrix
        th_h, th_w = self.threshold_matrix.shape
        tiled = np.tile(self.threshold_matrix,
                        ((h + th_h - 1) // th_h, (w + th_w - 1) // th_w))
        tiled = tiled[:h, :w]
        flat_thresh = tiled.flatten()

        idx_nearest = indices[:, 0]
        idx_second = indices[:, 1]
        use_nearest = (factor <= flat_thresh)
        final_indices = np.where(use_nearest, idx_nearest, idx_second).astype(np.int32)
        return palette_arr[final_indices, :]


def generate_blue_noise(size: int = 64, seed: int = 42) -> np.ndarray:
    """Farthest-point ranks with stable shuffled tie breaking."""
    rng = np.random.RandomState(seed)
    order = np.arange(size * size)
    rng.shuffle(order)
    rows, cols = np.divmod(order, size)
    distance = np.full(order.size, np.inf)
    BN = np.zeros((size, size), dtype=np.float32)
    for rank in range(order.size):
        i = distance.argmax()
        BN[rows[i], cols[i]] = rank / (order.size - 1 + 1e-9)
        distance[i] = -1
        np.minimum(distance, (rows - rows[i]) ** 2 + (cols - cols[i]) ** 2, out=distance)
    return BN


class BayerDitherStrategy(MatrixDitherStrategy):
    """
    Bayer ordered dithering with configurable matrix size.
    Uses threshold matrices to create characteristic crosshatch patterns.
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'size': {
                'type': 'choice',
                'default': '4x4',
                'choices': ['2x2', '4x4', '8x8', '16x16', 'psx4x4'],
                'label': 'Matrix',
                'description': 'Bayer matrix size or PSX 4x4 variant (larger = finer patterns)'
            }
        }
    
    def __init__(self, size: str = '4x4'):
        """
        Initialize Bayer dithering with specified matrix size.
        
        Args:
            size: Matrix size - '2x2', '4x4', '8x8', or '16x16'
        """
        self.size = size
        
        # Select the appropriate Bayer matrix
        if size == '2x2':
            matrix = DitherUtils.BAYER2x2
        elif size == '4x4':
            matrix = DitherUtils.BAYER4x4
        elif size == '8x8':
            matrix = DitherUtils.BAYER8x8
        elif size == '16x16':
            matrix = DitherUtils.BAYER16x16
        elif size in ('psx4x4', 'psx'):
            matrix = DitherUtils.PSX4x4
        else:
            matrix = DitherUtils.BAYER4x4  # Default fallback
        
        super().__init__(matrix)
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'size': self.size}


class BlueNoiseDitherStrategy(MatrixDitherStrategy):
    """
    Blue noise dithering for high-quality spatial distribution.
    Generates a noise pattern that minimizes low-frequency artifacts.
    """
    
    # In-memory cache for generated blue noise matrices
    _cache: Dict[Tuple[int, int], np.ndarray] = {}
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'size': {
                'type': 'int',
                'default': 64,
                'min': 32,
                'max': 128,
                'label': 'Matrix Size',
                'description': 'Size of the blue noise matrix (larger = more detail but slower)'
            },
            'seed': {
                'type': 'int',
                'default': 42,
                'min': 0,
                'max': 9999,
                'label': 'Random Seed',
                'description': 'Seed for noise generation (different seeds = different patterns)'
            }
        }
    
    def __init__(self, size: int = 64, seed: int = 42):
        self.size = size
        self.seed = seed
        
        # Check cache first
        cache_key = (size, seed)
        if cache_key in BlueNoiseDitherStrategy._cache:
            bn = BlueNoiseDitherStrategy._cache[cache_key]
        else:
            # Generate and cache
            bn = generate_blue_noise(size, seed)
            BlueNoiseDitherStrategy._cache[cache_key] = bn
        
        super().__init__(bn)
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'size': self.size, 'seed': self.seed}


class InterleavedGradientNoiseDitherStrategy(BaseDitherStrategy):
    """
    Interleaved Gradient Noise (IGN) dithering.
    Generates deterministic per-pixel thresholds using pixel coordinates.
    """

    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'scale': {
                'type': 'float',
                'default': 1.0,
                'min': 0.1,
                'max': 10.0,
                'step': 0.1,
                'label': 'Scale',
                'description': 'Noise frequency (lower = larger pattern, higher = finer grain)'
            },
            'seed': {
                'type': 'int',
                'default': 0,
                'min': 0,
                'max': 9999,
                'label': 'Seed',
                'description': 'Deterministic offset to shift the pattern'
            }
        }

    def __init__(self, scale: float = 1.0, seed: int = 0):
        self.scale = float(scale)
        self.seed = int(seed)

    @staticmethod
    def _fract(value: np.ndarray) -> np.ndarray:
        return value - np.floor(value)

    def _generate_thresholds(self, image_size: Tuple[int, int]) -> np.ndarray:
        h, w = image_size
        x = np.arange(w, dtype=np.float32)
        y = np.arange(h, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)

        # Classic IGN hash-style pattern in [0, 1)
        xv = (xv + self.seed * 0.37) * self.scale
        yv = (yv + self.seed * 0.73) * self.scale
        t = self._fract(xv * 0.06711056 + yv * 0.00583715)
        return self._fract(t * 52.9829189)

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        tree = KDTree(palette_arr)

        distances, indices = tree.query(pixels, k=2, workers=_query_workers(pixels))
        dist_sq = distances ** 2
        dist_nearest = dist_sq[:, 0]
        dist_second = dist_sq[:, 1]
        total_dist = dist_nearest + dist_second
        factor = np.where(total_dist == 0, 0.0, dist_nearest / total_dist)

        thresholds = self._generate_thresholds((h, w)).flatten()
        idx_nearest = indices[:, 0]
        idx_second = indices[:, 1]
        use_nearest = (factor <= thresholds)
        final_indices = np.where(use_nearest, idx_nearest, idx_second).astype(np.int32)
        return palette_arr[final_indices, :]
    
    def get_current_parameters(self) -> Dict[str, Any]:
        return {'scale': self.scale, 'seed': self.seed}


# -------------------- Unified Error Diffusion Strategy --------------------

class ErrorDiffusionDitherStrategy(BaseDitherStrategy):
    """
    Unified error diffusion strategy supporting multiple classic algorithms.
    All variants use fixed-weight error distribution to neighboring pixels.
    
    Supported variants:
    - floyd_steinberg: 4 neighbors, classic and fast
    - jjn: 12 neighbors, smooth gradients
    - stucki: 12 neighbors, photographic quality
    - burkes: 7 neighbors, balanced speed/quality
    - atkinson: 6 neighbors, classic Mac look (loses 25% error)
    - sierra: 10 neighbors, high quality
    - sierra_two_row: 8 neighbors, balanced
    - sierra_lite: 4 neighbors, fast
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'variant': {
                'type': 'choice',
                'default': 'atkinson',
                'choices': ErrorDiffusionKernel.list_kernels(),
                'label': 'Algorithm',
                'description': 'Error diffusion algorithm variant'
            },
            'serpentine': {
                'type': 'choice',
                'default': 'false',
                'choices': ['true', 'false'],
                'label': 'Serpentine Scan',
                'description': 'Alternates direction each row to reduce artifacts'
            }
        }
    
    def __init__(self, variant: str = 'atkinson', serpentine: str = 'false'):
        """
        Initialize error diffusion with specified variant.
        
        Args:
            variant: Algorithm variant to use
            serpentine: Whether to use serpentine scanning ('true' or 'false')
        """
        self.variant = variant
        self.serpentine = (serpentine == 'true')
        self._kernel = ErrorDiffusionKernel.get_kernel(variant)
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {
            'variant': self.variant,
            'serpentine': 'true' if self.serpentine else 'false'
        }
    
    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        work_2d = pixels.reshape((h, w, 3)).astype(np.float32).copy()
        weights = self._kernel['weights']
        divisor = self._kernel['divisor']

        if _NUMBA_AVAILABLE:
            try:
                palette_f = palette_arr.astype(np.float32, copy=False)
                offsets = np.array([(dx, dy) for dx, dy, _ in weights], dtype=np.int32)
                weight_vals = np.array([wgt for _, _, wgt in weights], dtype=np.float32)
                work_2d = _error_diffusion_numba(
                    work_2d,
                    palette_f,
                    offsets,
                    weight_vals,
                    float(divisor),
                    self.serpentine,
                    _mask_to_uint8(mask, h, w)
                )
                return work_2d.reshape((-1, 3))
            except Exception:
                pass

        tree = KDTree(palette_arr)

        for y in range(h):
            # Serpentine scanning: alternate row direction
            if self.serpentine and (y % 2 == 1):
                x_range = range(w - 1, -1, -1)
                x_direction = -1
            else:
                x_range = range(w)
                x_direction = 1

            for x in x_range:
                if mask is not None and not mask[y, x]:
                    continue
                # Clamp current pixel before palette lookup to avoid runaway drift
                np.clip(work_2d[y, x], 0, 255, out=work_2d[y, x])
                old_val = work_2d[y, x].copy()

                # Find nearest palette color
                _, idx = tree.query(old_val, k=1)
                chosen = palette_arr[idx]
                work_2d[y, x] = chosen

                # Calculate error
                err = old_val - chosen

                # Distribute error using kernel weights
                for dx, dy, weight in weights:
                    # Adjust dx for serpentine scanning
                    actual_dx = dx * x_direction
                    nx = x + actual_dx
                    ny = y + dy

                    if 0 <= nx < w and 0 <= ny < h:
                        if mask is not None and not mask[ny, nx]:
                            continue
                        work_2d[ny, nx] += err * (weight / divisor)

        np.clip(work_2d, 0, 255, out=work_2d)
        return work_2d.reshape((-1, 3))
    

# -------------------- Polka Dot Dithering --------------------

class PolkaDotDitherStrategy(BaseDitherStrategy):
    """
    Polka-dot dithering using circular threshold patterns.
    Creates a repeating pattern of circular dots for a retro printing effect.
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'tile_size': {
                'type': 'int',
                'default': 8,
                'min': 4,
                'max': 32,
                'label': 'Tile Size',
                'description': 'Size of the repeating dot pattern'
            },
            'gamma': {
                'type': 'float',
                'default': 1.5,
                'min': 0.5,
                'max': 3.0,
                'step': 0.1,
                'label': 'Gamma',
                'description': 'Controls dot shape curve (higher = sharper edges)'
            }
        }
    
    def __init__(self, tile_size: int = 8, gamma: float = 1.5):
        self.tile_size = tile_size
        self.gamma = gamma
        self.threshold_matrix = self._generate_polka_dot_matrix(tile_size, gamma)
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'tile_size': self.tile_size, 'gamma': self.gamma}

    def _generate_polka_dot_matrix(self, tile_size: int, gamma: float) -> np.ndarray:
        x = np.arange(tile_size)
        y = np.arange(tile_size)
        xv, yv = np.meshgrid(x, y)
        cx = (tile_size - 1) / 2
        cy = (tile_size - 1) / 2
        dist = np.sqrt((xv - cx) ** 2 + (yv - cy) ** 2)
        max_dist = np.sqrt(cx ** 2 + cy ** 2)
        norm_dist = dist / (max_dist + 1e-9)
        thresh = 1.0 - (norm_dist ** gamma)
        return np.clip(thresh, 0, 1).astype(np.float32)

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        tree = KDTree(palette_arr)
        distances, indices = tree.query(pixels, k=2, workers=_query_workers(pixels))
        dist_sq = distances ** 2
        dist_nearest = dist_sq[:, 0]
        dist_second = dist_sq[:, 1]
        total_dist = dist_nearest + dist_second
        factor = np.where(total_dist == 0, 0.0, dist_nearest / total_dist)

        th_h, th_w = self.threshold_matrix.shape
        tiled = np.tile(self.threshold_matrix,
                        ((h + th_h - 1) // th_h, (w + th_w - 1) // th_w))
        tiled = tiled[:h, :w]
        flat_thresh = tiled.flatten()

        idx_nearest = indices[:, 0]
        idx_second = indices[:, 1]
        use_nearest = (factor <= flat_thresh)
        final_indices = np.where(use_nearest, idx_nearest, idx_second).astype(np.int32)
        return palette_arr[final_indices, :]


# -------------------- Riemersma (Hilbert-based Error Diffusion) --------------------

def _hilbert_order(n: int) -> np.ndarray:
    """
    Generate Hilbert curve ordering for n x n (n=2^k). Return shape (n*n,2).
    """
    order_map = np.zeros((n, n), dtype=np.int32)
    
    def hilbert_xy(index, order_bits):
        s = 1
        x = y = 0
        t = index
        for lvl in range(order_bits):
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            x += s * rx
            y += s * ry
            t //= 4
            s <<= 1
        return x, y

    order_bits = int(math.log2(n))
    N = n * n
    for i in range(N):
        xx, yy = hilbert_xy(i, order_bits)
        order_map[yy, xx] = i
    coords = np.empty((N, 2), dtype=np.int32)
    for rr in range(n):
        for cc in range(n):
            idx = order_map[rr, cc]
            coords[idx] = [rr, cc]
    return coords


def _next_power_of_two(x: int) -> int:
    return 2 ** int(math.ceil(math.log2(x))) if x > 0 else 1


class RiemersmaDitherStrategy(BaseDitherStrategy):
    """
    Hilbert-based error diffusion. Single pass with Floyd–Steinberg-like weights.
    """
    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        pix_2d = pixels.reshape((h, w, 3)).astype(np.float32).copy()
        tree = KDTree(palette_arr)
        dim = _next_power_of_two(max(h, w))
        path = _hilbert_order(dim)
        fs_weights = [7/16, 1/16, 5/16, 3/16]
        N = len(path)
        for i in range(N):
            rr, cc = path[i]
            if rr >= h or cc >= w:
                continue
            if mask is not None and not mask[rr, cc]:
                continue
            old_val = pix_2d[rr, cc].copy()
            _, idx = tree.query(old_val, k=1)
            chosen = palette_arr[idx]
            pix_2d[rr, cc] = chosen
            err = old_val - chosen
            for off, weight in enumerate(fs_weights, start=1):
                j = i + off
                if j < N:
                    rr2, cc2 = path[j]
                    if rr2 < h and cc2 < w:
                        if mask is not None and not mask[rr2, cc2]:
                            continue
                        pix_2d[rr2, cc2] += err * weight
                        np.clip(pix_2d[rr2, cc2], 0, 255, out=pix_2d[rr2, cc2])
        return pix_2d.reshape((-1, 3))


# -------------------- Wavelet-based Dithering --------------------

class WaveletDitherStrategy(BaseDitherStrategy):
    """
    A multi-scale approach that does wavelet decomposition, subband quantization,
    then inverse wavelet, and finally a 2-color nearest selection from the palette.
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'wavelet': {
                'type': 'choice',
                'default': 'haar',
                'choices': ['haar', 'db1', 'db2', 'db4', 'sym2', 'sym4', 'coif1', 'bior1.3', 'bior2.2'],
                'label': 'Wavelet Type',
                'description': 'Type of wavelet basis function'
            },
            'subband_quant': {
                'type': 'int',
                'default': 8,
                'min': 2,
                'max': 32,
                'label': 'Subband Quantization',
                'description': 'Number of quantization levels for wavelet subbands'
            },
            'seed': {
                'type': 'int',
                'default': 42,
                'min': 0,
                'max': 9999,
                'label': 'Random Seed',
                'description': 'Seed for random threshold generation (same seed = same output)'
            }
        }

    def __init__(self, wavelet: str = 'haar', subband_quant: int = 8, seed: int = 42):
        self.wavelet = wavelet
        self.subband_quant = subband_quant
        self.seed = seed

    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'wavelet': self.wavelet, 'subband_quant': self.subband_quant, 'seed': self.seed}

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        rng = np.random.RandomState(self.seed)
        import pywt
        pix_3d = pixels.reshape((h, w, 3)).copy()
        result_3d = np.zeros_like(pix_3d)

        for ch in range(3):
            channel_data = pix_3d[:, :, ch]
            coeffs2 = pywt.dwt2(channel_data, self.wavelet)
            cA, (cH, cV, cD) = coeffs2
            cA_d = self._quant_subband(cA, rng)
            cH_d = self._quant_subband(cH, rng)
            cV_d = self._quant_subband(cV, rng)
            cD_d = self._quant_subband(cD, rng)
            new_coeffs2 = (cA_d, (cH_d, cV_d, cD_d))
            rec_channel = pywt.idwt2(new_coeffs2, self.wavelet)
            rec_channel = rec_channel[:h, :w]
            np.clip(rec_channel, 0, 255, out=rec_channel)
            result_3d[:, :, ch] = rec_channel

        # final pass: pick from palette
        flat_final = result_3d.reshape((-1, 3))
        tree = KDTree(palette_arr)
        distances, indices = tree.query(flat_final, k=2, workers=_query_workers(flat_final))
        dist_sq = distances ** 2
        dn = dist_sq[:, 0]
        ds = dist_sq[:, 1]
        tot = dn + ds
        factor = np.where(tot == 0, 0.0, dn / tot)
        rand_thr = rng.rand(len(flat_final))
        idx_nearest = indices[:, 0]
        idx_second = indices[:, 1]
        use_nearest = (factor <= rand_thr)
        final_idx = np.where(use_nearest, idx_nearest, idx_second)
        return palette_arr[final_idx, :]

    def _quant_subband(self, subband: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        mn = subband.min()
        mx = subband.max()
        if mx == mn:
            return subband.astype(np.float32)
        noise = rng.rand(*subband.shape).astype(np.float32)
        scale = mx - mn
        norm = (subband - mn) / (scale + 1e-9)
        q = norm * self.subband_quant
        q += noise
        q = np.floor(q)
        np.clip(q, 0, self.subband_quant - 1, out=q)
        qn = q / (self.subband_quant - 1 + 1e-9)
        out = qn * scale + mn
        return out.astype(np.float32)


# -------------------- Adaptive Variance Dithering --------------------

class AdaptiveVarianceDitherStrategy(BaseDitherStrategy):
    """
    Adaptive dithering that checks local variance:
      - If the local variance is below a threshold => skip error diffusion
      - If it's above the threshold => do Floyd–Steinberg distribution
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'var_threshold': {
                'type': 'float',
                'default': 300.0,
                'min': 0.0,
                'max': 1000.0,
                'step': 10.0,
                'label': 'Variance Threshold',
                'description': 'Threshold for local variance to trigger error diffusion'
            },
            'window_radius': {
                'type': 'int',
                'default': 1,
                'min': 1,
                'max': 5,
                'label': 'Window Radius',
                'description': 'Radius of window for computing local variance'
            }
        }
    
    def __init__(self, var_threshold: float = 300.0, window_radius: int = 1):
        self.var_threshold = var_threshold
        self.window_radius = window_radius
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'var_threshold': self.var_threshold, 'window_radius': self.window_radius}

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size

        # Compute a local variance map from grayscale
        pix_2d = pixels.reshape((h, w, 3))
        gray_2d = 0.299 * pix_2d[:, :, 0] + 0.587 * pix_2d[:, :, 1] + 0.114 * pix_2d[:, :, 2]

        var_map = self._compute_variance_map(gray_2d)

        # Row-major error diffusion pass
        work_2d = pix_2d.astype(np.float32).copy()
        tree = KDTree(palette_arr)

        for y in range(h):
            for x in range(w):
                if mask is not None and not mask[y, x]:
                    continue
                old_val = work_2d[y, x].copy()
                _, idx = tree.query(old_val, k=1)
                chosen = palette_arr[idx]
                work_2d[y, x] = chosen
                err = old_val - chosen

                # if local variance is high => do small Floyd–Steinberg distribution
                if var_map[y, x] >= self.var_threshold:
                    ok = mask is None
                    if x + 1 < w and (ok or mask[y, x + 1]):
                        work_2d[y, x + 1] += err * (7 / 16)
                    if (y + 1 < h) and (x > 0) and (ok or mask[y + 1, x - 1]):
                        work_2d[y + 1, x - 1] += err * (3 / 16)
                    if y + 1 < h and (ok or mask[y + 1, x]):
                        work_2d[y + 1, x] += err * (5 / 16)
                    if (y + 1 < h) and (x + 1 < w) and (ok or mask[y + 1, x + 1]):
                        work_2d[y + 1, x + 1] += err * (1 / 16)

        np.clip(work_2d, 0, 255, out=work_2d)
        return work_2d.reshape((-1, 3))

    def _compute_variance_map(self, gray_2d: np.ndarray) -> np.ndarray:
        size = 2 * self.window_radius + 1
        g = gray_2d.astype(np.float32)
        mean_sq = uniform_filter(g ** 2, size=size, mode='nearest')
        sq_mean = uniform_filter(g, size=size, mode='nearest') ** 2
        return np.maximum(0.0, mean_sq - sq_mean)


# -------------------- Perceptual Dithering --------------------

class PerceptualDitherStrategy(BaseDitherStrategy):
    """
    A simple demonstration of "perceptual dithering," combining:
      - Row-major error diffusion (like Floyd–Steinberg)
      - A local luminance-based scaling of the error distribution
    """
    def __init__(self, base_weights=None):
        if base_weights is None:
            self.base_weights = [(1, 0, 7/16), (-1, 1, 3/16), (0, 1, 5/16), (1, 1, 1/16)]
        else:
            self.base_weights = base_weights

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        work_2d = pixels.reshape((h, w, 3)).astype(np.float32).copy()
        gray_2d = 0.299 * work_2d[:, :, 0] + 0.587 * work_2d[:, :, 1] + 0.114 * work_2d[:, :, 2]
        tree = KDTree(palette_arr)

        for y in range(h):
            for x in range(w):
                if mask is not None and not mask[y, x]:
                    continue
                old_val = work_2d[y, x].copy()
                _, idx = tree.query(old_val, k=1)
                chosen = palette_arr[idx]
                work_2d[y, x] = chosen
                err = old_val - chosen

                lum = gray_2d[y, x]
                sensitivity = 0.5 + 0.5 * (lum / 255.0)
                for (dx, dy, wgt) in self.base_weights:
                    nx = x + dx
                    ny = y + dy
                    if (0 <= nx < w) and (0 <= ny < h):
                        if mask is not None and not mask[ny, nx]:
                            continue
                        work_2d[ny, nx] += err * (wgt * sensitivity)

        np.clip(work_2d, 0, 255, out=work_2d)
        return work_2d.reshape((-1, 3))


# -------------------- Hybrid Dithering --------------------

class HybridDitherStrategy(BaseDitherStrategy):
    """
    A "hybrid" approach: row-major error diffusion, but only fully diffuse 
    the luminance portion of the error, while reducing the color portion.
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'lum_factor': {
                'type': 'float',
                'default': 1.0,
                'min': 0.0,
                'max': 2.0,
                'step': 0.1,
                'label': 'Luminance Factor',
                'description': 'Strength of luminance error diffusion (1.0 = full, 0.0 = none)'
            },
            'col_factor': {
                'type': 'float',
                'default': 0.2,
                'min': 0.0,
                'max': 2.0,
                'step': 0.1,
                'label': 'Color Factor',
                'description': 'Strength of color error diffusion (lower = less color noise)'
            }
        }

    def __init__(self, lum_factor: float = 1.0, col_factor: float = 0.2):
        self.lum_factor = lum_factor
        self.col_factor = col_factor
        self.fs_offsets = [(1, 0, 7/16), (-1, 1, 3/16), (0, 1, 5/16), (1, 1, 1/16)]
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'lum_factor': self.lum_factor, 'col_factor': self.col_factor}

    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        work_2d = pixels.reshape((h, w, 3)).astype(np.float32).copy()
        
        if _NUMBA_AVAILABLE:
            try:
                palette_f = palette_arr.astype(np.float32, copy=False)
                work_2d = _hybrid_numba(
                    work_2d,
                    palette_f,
                    float(self.lum_factor),
                    float(self.col_factor),
                    _mask_to_uint8(mask, h, w)
                )
                return work_2d.reshape((-1, 3))
            except Exception:
                pass

        tree = KDTree(palette_arr)

        for y in range(h):
            for x in range(w):
                if mask is not None and not mask[y, x]:
                    continue
                old_val = work_2d[y, x].copy()
                _, idx = tree.query(old_val, k=1)
                chosen = palette_arr[idx]
                work_2d[y, x] = chosen

                # compute error
                err = old_val - chosen
                # separate into luminance & color portion
                lum_err_val = 0.299 * err[0] + 0.587 * err[1] + 0.114 * err[2]
                err_lum = np.array([0.299, 0.587, 0.114], dtype=np.float32) * lum_err_val
                err_col = err - err_lum

                # scale them
                final_err = self.lum_factor * err_lum + self.col_factor * err_col

                # distribute
                for (dx, dy, weight) in self.fs_offsets:
                    nx = x + dx
                    ny = y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        if mask is not None and not mask[ny, nx]:
                            continue
                        work_2d[ny, nx] += final_err * weight
        
        np.clip(work_2d, 0, 255, out=work_2d)
        return work_2d.reshape((-1, 3))


# -------------------- Ostromoukhov's Variable Error Diffusion --------------------

class OstromoukhovDitherStrategy(BaseDitherStrategy):
    """
    Ostromoukhov's variable error diffusion algorithm.
    Uses adaptive coefficients based on pixel intensity for better quality
    than fixed Floyd-Steinberg weights.
    
    Reference: Victor Ostromoukhov, "A Simple and Efficient Error-Diffusion Algorithm" (2001)
    """
    
    # Ostromoukhov's coefficient table for intensities 0-255
    COEFFS_TABLE = [
        (13, 0, 5), (13, 0, 5), (21, 0, 10), (7, 0, 4), (8, 0, 5), (47, 3, 28), (23, 3, 13), (15, 3, 8),
        (22, 6, 11), (43, 15, 20), (7, 3, 3), (501, 224, 211), (249, 116, 103), (165, 80, 67), (123, 62, 49), (489, 256, 191),
        (81, 44, 31), (483, 272, 181), (60, 35, 22), (53, 32, 19), (237, 148, 83), (471, 304, 161), (3, 2, 1), (481, 314, 185),
        (354, 226, 155), (1389, 866, 685), (227, 138, 125), (267, 158, 163), (327, 188, 220), (61, 34, 45), (627, 338, 505), (1227, 638, 1075),
        (20, 10, 19), (1937, 1000, 1767), (977, 520, 855), (657, 360, 551), (71, 40, 57), (2005, 1160, 1539), (337, 200, 247), (2039, 1240, 1425),
        (257, 160, 171), (691, 440, 437), (1045, 680, 627), (301, 200, 171), (177, 120, 95), (2141, 1480, 1083), (1079, 760, 513), (725, 520, 323),
        (137, 100, 57), (2209, 1640, 855), (53, 40, 19), (2243, 1720, 741), (565, 440, 171), (2325, 1840, 579), (589, 480, 131), (981, 820, 185),
        (331, 280, 51), (1413, 1220, 255), (355, 310, 57), (1485, 1320, 231), (79, 70, 11), (314, 280, 43), (1101, 1000, 123), (42, 38, 5),
        (481, 440, 53), (229, 210, 23), (1973, 1820, 191), (991, 920, 87), (497, 466, 37), (251, 236, 19), (983, 928, 69), (61, 58, 3),
        (497, 472, 29), (251, 238, 15), (983, 952, 35), (993, 968, 27), (1003, 982, 21), (1013, 992, 19), (1023, 1002, 17), (2033, 2012, 15),
        (513, 506, 5), (1021, 1010, 7), (511, 504, 5), (1021, 1014, 5), (511, 506, 3), (511, 507, 2), (1023, 1018, 3), (2047, 2042, 3),
        (511, 508, 1), (2045, 2044, 1), (1023, 1022, 1), (2047, 2046, 1), (1535, 1534, 1), (511, 511, 0), (1535, 1535, 0), (1023, 1023, 0),
        (511, 511, 0), (511, 511, 0), (1023, 1023, 0), (1535, 1535, 0), (2047, 2047, 0), (511, 511, 0), (511, 511, 0), (511, 511, 0),
        (511, 511, 0), (1023, 1023, 0), (1023, 1023, 0), (1023, 1023, 0), (1023, 1023, 0), (1535, 1535, 0), (1535, 1535, 0), (511, 511, 0),
        (1023, 1023, 0), (1535, 1535, 0), (511, 511, 0), (511, 511, 0), (1023, 1023, 0), (1535, 1535, 0), (2047, 2047, 0), (1535, 1535, 0),
        (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (2047, 2047, 0), (2047, 2047, 0),
        (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0),
        (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (1535, 1535, 0), (2047, 2047, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0),
        (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0),
        (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0),
        (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0),
        (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0),
        (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0),
        (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0),
        (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0),
        (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0),
        (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0),
        (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0),
        (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0),
        (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0),
        (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0),
        (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0), (1535, 1535, 0), (1023, 1023, 0), (2047, 2047, 0)
    ]
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'serpentine': {
                'type': 'choice',
                'default': 'false',
                'choices': ['true', 'false'],
                'label': 'Serpentine Scan',
                'description': 'Alternates direction each row to reduce artifacts'
            }
        }
    
    def __init__(self, serpentine: str = 'false'):
        self.serpentine = (serpentine == 'true')
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {'serpentine': 'true' if self.serpentine else 'false'}
    
    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        work_2d = pixels.reshape((h, w, 3)).astype(np.float32).copy()
        tree = KDTree(palette_arr)
        
        for y in range(h):
            if self.serpentine and (y % 2 == 1):
                x_range = range(w - 1, -1, -1)
                x_direction = -1
            else:
                x_range = range(w)
                x_direction = 1
            
            for x in x_range:
                if mask is not None and not mask[y, x]:
                    continue
                # Clamp current pixel before palette lookup to avoid runaway drift
                np.clip(work_2d[y, x], 0, 255, out=work_2d[y, x])
                old_val = work_2d[y, x].copy()
                _, idx = tree.query(old_val, k=1)
                chosen = palette_arr[idx]
                work_2d[y, x] = chosen
                err = old_val - chosen

                # Get variable coefficients based on pixel intensity (luminance)
                luminance = 0.299 * old_val[0] + 0.587 * old_val[1] + 0.114 * old_val[2]
                intensity_idx = int(np.clip(luminance, 0, 255))
                c0, c1, c2 = self.COEFFS_TABLE[intensity_idx]
                divisor = c0 + c1 + c2

                if divisor == 0:
                    continue

                # Distribute error
                ok = mask is None
                nx = x + x_direction
                if 0 <= nx < w and (ok or mask[y, nx]):
                    work_2d[y, nx] += err * (c0 / divisor)

                if y + 1 < h:
                    nx = x - x_direction
                    if 0 <= nx < w and (ok or mask[y + 1, nx]):
                        work_2d[y + 1, nx] += err * (c1 / divisor)
                    if ok or mask[y + 1, x]:
                        work_2d[y + 1, x] += err * (c2 / divisor)
        
        np.clip(work_2d, 0, 255, out=work_2d)
        return work_2d.reshape((-1, 3))


# -------------------- Ostromoukhov Numba Core --------------------

if _NUMBA_AVAILABLE:
    _OSTRO_COEFFS = np.array(OstromoukhovDitherStrategy.COEFFS_TABLE, dtype=np.int32)
    
    @njit(cache=True)
    def _ostromoukhov_numba(work_2d: np.ndarray,
                            palette_arr: np.ndarray,
                            coeffs: np.ndarray,
                            serpentine: bool,
                            mask_2d) -> np.ndarray:
        # uint8 array (1 = real pixel) or None for "all real".
        # NOTE: this kernel is currently never called - OstromoukhovDitherStrategy
        # runs its pure-Python loop. Kept in sync so wiring it up stays a
        # one-line change.
        h = work_2d.shape[0]
        w = work_2d.shape[1]
        palette_len = palette_arr.shape[0]
        
        for y in range(h):
            if serpentine and (y % 2 == 1):
                x_start = w - 1
                x_end = -1
                x_step = -1
                x_direction = -1
            else:
                x_start = 0
                x_end = w
                x_step = 1
                x_direction = 1
            
            for x in range(x_start, x_end, x_step):
                if mask_2d is not None and mask_2d[y, x] == 0:
                    continue
                r = work_2d[y, x, 0]
                g = work_2d[y, x, 1]
                b = work_2d[y, x, 2]
                if r < 0.0:
                    r = 0.0
                elif r > 255.0:
                    r = 255.0
                if g < 0.0:
                    g = 0.0
                elif g > 255.0:
                    g = 255.0
                if b < 0.0:
                    b = 0.0
                elif b > 255.0:
                    b = 255.0

                best_idx = 0
                best_dist = 1e20
                for i in range(palette_len):
                    dr = r - palette_arr[i, 0]
                    dg = g - palette_arr[i, 1]
                    db = b - palette_arr[i, 2]
                    dist = dr * dr + dg * dg + db * db
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = i
                
                chosen0 = palette_arr[best_idx, 0]
                chosen1 = palette_arr[best_idx, 1]
                chosen2 = palette_arr[best_idx, 2]
                work_2d[y, x, 0] = chosen0
                work_2d[y, x, 1] = chosen1
                work_2d[y, x, 2] = chosen2
                
                err0 = r - chosen0
                err1 = g - chosen1
                err2 = b - chosen2
                
                luminance = 0.299 * r + 0.587 * g + 0.114 * b
                if luminance < 0.0:
                    luminance = 0.0
                elif luminance > 255.0:
                    luminance = 255.0
                intensity_idx = int(luminance)
                c0 = coeffs[intensity_idx, 0]
                c1 = coeffs[intensity_idx, 1]
                c2 = coeffs[intensity_idx, 2]
                divisor = c0 + c1 + c2
                if divisor == 0:
                    continue
                
                nx = x + x_direction
                if 0 <= nx < w and (mask_2d is None or mask_2d[y, nx] != 0):
                    wgt = c0 / divisor
                    work_2d[y, nx, 0] += err0 * wgt
                    work_2d[y, nx, 1] += err1 * wgt
                    work_2d[y, nx, 2] += err2 * wgt

                if y + 1 < h:
                    nx = x - x_direction
                    if 0 <= nx < w and (mask_2d is None or mask_2d[y + 1, nx] != 0):
                        wgt = c1 / divisor
                        work_2d[y + 1, nx, 0] += err0 * wgt
                        work_2d[y + 1, nx, 1] += err1 * wgt
                        work_2d[y + 1, nx, 2] += err2 * wgt

                    if mask_2d is None or mask_2d[y + 1, x] != 0:
                        wgt = c2 / divisor
                        work_2d[y + 1, x, 0] += err0 * wgt
                        work_2d[y + 1, x, 1] += err1 * wgt
                        work_2d[y + 1, x, 2] += err2 * wgt
        
        for y in range(h):
            for x in range(w):
                v0 = work_2d[y, x, 0]
                if v0 < 0.0:
                    v0 = 0.0
                elif v0 > 255.0:
                    v0 = 255.0
                work_2d[y, x, 0] = v0
                
                v1 = work_2d[y, x, 1]
                if v1 < 0.0:
                    v1 = 0.0
                elif v1 > 255.0:
                    v1 = 255.0
                work_2d[y, x, 1] = v1
                
                v2 = work_2d[y, x, 2]
                if v2 < 0.0:
                    v2 = 0.0
                elif v2 > 255.0:
                    v2 = 255.0
                work_2d[y, x, 2] = v2
        
        return work_2d


if _NUMBA_AVAILABLE:
    @njit(cache=True)
    def _hybrid_numba(work_2d: np.ndarray,
                      palette_arr: np.ndarray,
                      lum_factor: float,
                      col_factor: float,
                      mask_2d) -> np.ndarray:
        # uint8 array (1 = real pixel) or None for "all real"; see
        # _error_diffusion_numba for why None rather than an all-ones array.
        h = work_2d.shape[0]
        w = work_2d.shape[1]
        palette_len = palette_arr.shape[0]

        for y in range(h):
            for x in range(w):
                if mask_2d is not None and mask_2d[y, x] == 0:
                    continue
                r = work_2d[y, x, 0]
                g = work_2d[y, x, 1]
                b = work_2d[y, x, 2]
                if r < 0.0:
                    r = 0.0
                elif r > 255.0:
                    r = 255.0
                if g < 0.0:
                    g = 0.0
                elif g > 255.0:
                    g = 255.0
                if b < 0.0:
                    b = 0.0
                elif b > 255.0:
                    b = 255.0

                best_idx = 0
                best_dist = 1e20
                for i in range(palette_len):
                    dr = r - palette_arr[i, 0]
                    dg = g - palette_arr[i, 1]
                    db = b - palette_arr[i, 2]
                    dist = dr * dr + dg * dg + db * db
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = i

                chosen0 = palette_arr[best_idx, 0]
                chosen1 = palette_arr[best_idx, 1]
                chosen2 = palette_arr[best_idx, 2]
                work_2d[y, x, 0] = chosen0
                work_2d[y, x, 1] = chosen1
                work_2d[y, x, 2] = chosen2

                err0 = r - chosen0
                err1 = g - chosen1
                err2 = b - chosen2

                # split error into luminance and color components
                lum_err_val = 0.299 * err0 + 0.587 * err1 + 0.114 * err2
                lum0 = 0.299 * lum_err_val
                lum1 = 0.587 * lum_err_val
                lum2 = 0.114 * lum_err_val
                fe0 = lum_factor * lum0 + col_factor * (err0 - lum0)
                fe1 = lum_factor * lum1 + col_factor * (err1 - lum1)
                fe2 = lum_factor * lum2 + col_factor * (err2 - lum2)

                # Floyd-Steinberg distribution
                if x + 1 < w and (mask_2d is None or mask_2d[y, x + 1] != 0):
                    work_2d[y, x + 1, 0] += fe0 * (7.0 / 16.0)
                    work_2d[y, x + 1, 1] += fe1 * (7.0 / 16.0)
                    work_2d[y, x + 1, 2] += fe2 * (7.0 / 16.0)
                if y + 1 < h:
                    if x - 1 >= 0 and (mask_2d is None or mask_2d[y + 1, x - 1] != 0):
                        work_2d[y + 1, x - 1, 0] += fe0 * (3.0 / 16.0)
                        work_2d[y + 1, x - 1, 1] += fe1 * (3.0 / 16.0)
                        work_2d[y + 1, x - 1, 2] += fe2 * (3.0 / 16.0)
                    if mask_2d is None or mask_2d[y + 1, x] != 0:
                        work_2d[y + 1, x, 0] += fe0 * (5.0 / 16.0)
                        work_2d[y + 1, x, 1] += fe1 * (5.0 / 16.0)
                        work_2d[y + 1, x, 2] += fe2 * (5.0 / 16.0)
                    if x + 1 < w and (mask_2d is None or mask_2d[y + 1, x + 1] != 0):
                        work_2d[y + 1, x + 1, 0] += fe0 * (1.0 / 16.0)
                        work_2d[y + 1, x + 1, 1] += fe1 * (1.0 / 16.0)
                        work_2d[y + 1, x + 1, 2] += fe2 * (1.0 / 16.0)

        for y in range(h):
            for x in range(w):
                v0 = work_2d[y, x, 0]
                if v0 < 0.0:
                    v0 = 0.0
                elif v0 > 255.0:
                    v0 = 255.0
                work_2d[y, x, 0] = v0
                v1 = work_2d[y, x, 1]
                if v1 < 0.0:
                    v1 = 0.0
                elif v1 > 255.0:
                    v1 = 255.0
                work_2d[y, x, 1] = v1
                v2 = work_2d[y, x, 2]
                if v2 < 0.0:
                    v2 = 0.0
                elif v2 > 255.0:
                    v2 = 255.0
                work_2d[y, x, 2] = v2

        return work_2d

# -------------------- Halftone Dithering --------------------

class HalftoneDitherStrategy(BaseDitherStrategy):
    """
    Newspaper-style halftone dithering using variable-sized dots on a regular grid.
    Creates the classic printed newspaper look with dots that vary in size based on brightness.
    """
    
    @staticmethod
    def get_parameter_info() -> Dict[str, Any]:
        """Returns metadata about configurable parameters for this dithering mode."""
        return {
            'cell_size': {
                'type': 'int',
                'default': 8,
                'min': 2,
                'max': 32,
                'label': 'Cell Size',
                'description': 'Distance between dot centers (smaller = finer detail)'
            },
            'angle': {
                'type': 'float',
                'default': 45.0,
                'min': 0.0,
                'max': 90.0,
                'label': 'Screen Angle',
                'description': 'Rotation angle in degrees (45° is classic newspaper)'
            },
            'dot_gain': {
                'type': 'float',
                'default': 1.0,
                'min': 0.5,
                'max': 3.0,
                'step': 0.1,
                'label': 'Dot Gain',
                'description': 'Controls dot growth (1.0 = linear, higher = more contrast)'
            },
            'min_dot_size': {
                'type': 'float',
                'default': 0.0,
                'min': 0.0,
                'max': 0.5,
                'step': 0.05,
                'label': 'Min Dot Size',
                'description': 'Minimum dot threshold (0 = pure white possible)'
            },
            'max_dot_size': {
                'type': 'float',
                'default': 1.0,
                'min': 0.5,
                'max': 1.0,
                'step': 0.05,
                'label': 'Max Dot Size',
                'description': 'Maximum dot threshold (1.0 = pure black possible)'
            },
            'shape': {
                'type': 'choice',
                'default': 'circle',
                'choices': ['circle', 'square', 'diamond'],
                'label': 'Dot Shape',
                'description': 'Shape of halftone dots'
            },
            'sharpness': {
                'type': 'float',
                'default': 1.5,
                'min': 0.5,
                'max': 4.0,
                'step': 0.1,
                'label': 'Sharpness',
                'description': 'Edge sharpness (higher = crisper dots)'
            }
        }
    
    def __init__(self, 
                 cell_size: int = 8,
                 angle: float = 45.0,
                 dot_gain: float = 1.0,
                 min_dot_size: float = 0.0,
                 max_dot_size: float = 1.0,
                 shape: str = "circle",
                 sharpness: float = 1.5):
        self.cell_size = cell_size
        self.angle = angle
        self.dot_gain = dot_gain
        self.min_dot_size = min_dot_size
        self.max_dot_size = max_dot_size
        self.shape = shape
        self.sharpness = sharpness
    
    def get_current_parameters(self) -> Dict[str, Any]:
        """Returns current parameter values."""
        return {
            'cell_size': self.cell_size,
            'angle': self.angle,
            'dot_gain': self.dot_gain,
            'min_dot_size': self.min_dot_size,
            'max_dot_size': self.max_dot_size,
            'shape': self.shape,
            'sharpness': self.sharpness
        }
    
    def dither(self, pixels: np.ndarray, palette_arr: np.ndarray,
               image_size: Tuple[int, int],
               mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = image_size
        
        flat_pixels = pixels.astype(np.float32)
        pix_2d = flat_pixels.reshape((h, w, 3))
        
        # Calculate brightness
        gray = 0.299 * pix_2d[:, :, 0] + 0.587 * pix_2d[:, :, 1] + 0.114 * pix_2d[:, :, 2]
        gray_norm = gray / 255.0
        
        # Find paper (lightest) color
        palette_brightness = 0.299 * palette_arr[:, 0] + 0.587 * palette_arr[:, 1] + 0.114 * palette_arr[:, 2]
        paper_idx = np.argmax(palette_brightness)
        
        tree = KDTree(palette_arr)
        
        halftone_screen, cell_assignments = self._generate_halftone_screen_with_cells(h, w)
        
        # Vectorized cell color computation
        cell_ids_flat = cell_assignments.flatten()
        pixels_flat = pix_2d.reshape(-1, 3)
        
        unique_cells = np.unique(cell_ids_flat)
        num_cells = len(unique_cells)
        
        cell_idx_flat = np.searchsorted(unique_cells, cell_ids_flat)
        
        cell_color_sum = np.zeros((num_cells, 3), dtype=np.float64)
        cell_count = np.bincount(cell_idx_flat, minlength=num_cells)
        
        for c in range(3):
            cell_color_sum[:, c] = np.bincount(cell_idx_flat, weights=pixels_flat[:, c], minlength=num_cells)
        
        cell_avg_colors = cell_color_sum / np.maximum(cell_count[:, np.newaxis], 1)
        
        _, cell_palette_indices = tree.query(cell_avg_colors, k=1)
        
        cell_id_to_palette = np.zeros(unique_cells.max() + 1, dtype=np.int32)
        cell_id_to_palette[unique_cells] = cell_palette_indices.flatten()
        
        darkness = 1.0 - gray_norm
        place_ink = darkness > halftone_screen
        
        result = np.full((h, w), paper_idx, dtype=np.int32)
        result[place_ink] = cell_id_to_palette[cell_assignments[place_ink]]
        
        return palette_arr[result.flatten(), :]
    
    def _generate_halftone_screen_with_cells(self, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate halftone screen and cell assignments."""
        angle_rad = np.radians(self.angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        
        x_rot = x_coords * cos_a - y_coords * sin_a
        y_rot = x_coords * sin_a + y_coords * cos_a
        
        cell_x = np.floor(x_rot / self.cell_size).astype(np.int32)
        cell_y = np.floor(y_rot / self.cell_size).astype(np.int32)
        
        cell_x_offset = cell_x - cell_x.min()
        cell_y_offset = cell_y - cell_y.min()
        max_x = cell_x_offset.max() + 1
        cell_assignments = cell_y_offset * max_x + cell_x_offset
        
        x_in_cell = (x_rot % self.cell_size) / self.cell_size
        y_in_cell = (y_rot % self.cell_size) / self.cell_size
        
        dx = x_in_cell - 0.5
        dy = y_in_cell - 0.5
        
        if self.shape == "circle":
            dist = np.sqrt(dx ** 2 + dy ** 2)
            max_dist = 0.5
        elif self.shape == "square":
            dist = np.maximum(np.abs(dx), np.abs(dy))
            max_dist = 0.5
        elif self.shape == "diamond":
            dist = np.abs(dx) + np.abs(dy)
            max_dist = 1.0
        else:
            dist = np.sqrt(dx ** 2 + dy ** 2)
            max_dist = 0.5
        
        dist_norm = np.clip(dist / max_dist, 0.0, 1.0)
        
        threshold = dist_norm ** (1.0 / self.dot_gain)
        threshold = self.min_dot_size + threshold * (self.max_dot_size - self.min_dot_size)
        
        if self.sharpness != 1.0:
            center = 0.5
            threshold = center + (threshold - center) * self.sharpness
        
        threshold = np.clip(threshold, 0.0, 1.0).astype(np.float32)
        
        return threshold, cell_assignments


# -------------------- Dither Utils --------------------

class DitherUtils:
    """
    Contains threshold matrices for Bayer and helper methods for gamma conversions.
    """

    BAYER2x2 = np.array([
        [0.25, 0.75],
        [1.0, 0.5]
    ], dtype=np.float32)

    BAYER4x4 = np.array([
        [0.03125, 0.53125, 0.15625, 0.65625],
        [0.78125, 0.28125, 0.90625, 0.40625],
        [0.21875, 0.71875, 0.09375, 0.59375],
        [0.96875, 0.46875, 0.84375, 0.34375]
    ], dtype=np.float32)

    BAYER8x8 = np.array([
        [0.015625, 0.515625, 0.140625, 0.640625, 0.046875, 0.546875, 0.171875, 0.671875],
        [0.765625, 0.265625, 0.890625, 0.390625, 0.796875, 0.296875, 0.921875, 0.421875],
        [0.203125, 0.703125, 0.078125, 0.578125, 0.234375, 0.734375, 0.109375, 0.609375],
        [0.953125, 0.453125, 0.828125, 0.328125, 0.984375, 0.484375, 0.84375, 0.34375],
        [0.0625, 0.5625, 0.1875, 0.6875, 0.03125, 0.53125, 0.15625, 0.65625],
        [0.8125, 0.3125, 0.9375, 0.4375, 0.78125, 0.28125, 0.90625, 0.40625],
        [0.25, 0.75, 0.125, 0.625, 0.21875, 0.71875, 0.09375, 0.59375],
        [1.0, 0.5, 0.875, 0.375, 0.96875, 0.46875, 0.84375, 0.34375]
    ], dtype=np.float32)

    BAYER16x16 = np.array([
        [0.00390625, 0.50390625, 0.12890625, 0.62890625, 0.03515625, 0.53515625, 0.16015625, 0.66015625,
         0.01171875, 0.51171875, 0.13671875, 0.63671875, 0.04296875, 0.54296875, 0.16796875, 0.66796875],
        [0.75390625, 0.25390625, 0.87890625, 0.37890625, 0.78515625, 0.28515625, 0.91015625, 0.41015625,
         0.76171875, 0.26171875, 0.88671875, 0.38671875, 0.79296875, 0.29296875, 0.91796875, 0.41796875],
        [0.19140625, 0.69140625, 0.06640625, 0.56640625, 0.22265625, 0.72265625, 0.09765625, 0.59765625,
         0.19921875, 0.69921875, 0.07421875, 0.57421875, 0.23046875, 0.73046875, 0.10546875, 0.60546875],
        [0.94140625, 0.44140625, 0.81640625, 0.31640625, 0.97265625, 0.47265625, 0.84765625, 0.34765625,
         0.94921875, 0.44921875, 0.82421875, 0.32421875, 0.98046875, 0.48046875, 0.85546875, 0.35546875],
        [0.05078125, 0.55078125, 0.17578125, 0.67578125, 0.01953125, 0.51953125, 0.14453125, 0.64453125,
         0.05859375, 0.55859375, 0.18359375, 0.68359375, 0.02734375, 0.52734375, 0.15234375, 0.65234375],
        [0.80078125, 0.30078125, 0.92578125, 0.42578125, 0.76953125, 0.26953125, 0.89453125, 0.39453125,
         0.80859375, 0.30859375, 0.93359375, 0.43359375, 0.77734375, 0.27734375, 0.90234375, 0.40234375],
        [0.23828125, 0.73828125, 0.11328125, 0.61328125, 0.20703125, 0.70703125, 0.08203125, 0.58203125,
         0.24609375, 0.74609375, 0.12109375, 0.62109375, 0.21484375, 0.71484375, 0.08984375, 0.58984375],
        [0.98828125, 0.48828125, 0.86328125, 0.36328125, 0.95703125, 0.45703125, 0.83203125, 0.33203125,
         0.99609375, 0.49609375, 0.87109375, 0.37109375, 0.96484375, 0.46484375, 0.83984375, 0.33984375],
        [0.015625,   0.515625,   0.140625,   0.640625,   0.046875,   0.546875,   0.171875,   0.671875,
         0.0078125,  0.5078125,  0.1328125,  0.6328125,  0.0390625,  0.5390625,  0.1640625,  0.6640625],
        [0.765625,   0.265625,   0.890625,   0.390625,   0.796875,   0.296875,   0.921875,   0.421875,
         0.7578125,  0.2578125,  0.8828125,  0.3828125,  0.7890625,  0.2890625,  0.9140625,  0.4140625],
        [0.203125,   0.703125,   0.078125,   0.578125,   0.234375,   0.734375,   0.109375,   0.609375,
         0.1953125,  0.6953125,  0.0703125,  0.5703125,  0.2265625,  0.7265625,  0.1015625,  0.6015625],
        [0.953125,   0.453125,   0.828125,   0.328125,   0.984375,   0.484375,   0.859375,   0.359375,
         0.9453125,  0.4453125,  0.8203125,  0.3203125,  0.9765625,  0.4765625,  0.8515625,  0.3515625],
        [0.0625,     0.5625,     0.1875,     0.6875,     0.03125,    0.53125,    0.15625,    0.65625,
         0.0546875,  0.5546875,  0.1796875,  0.6796875,  0.0234375,  0.5234375,  0.1484375,  0.6484375],
        [0.8125,     0.3125,     0.9375,     0.4375,     0.78125,    0.28125,    0.90625,    0.40625,
         0.8046875,  0.3046875,  0.9296875,  0.4296875,  0.7734375,  0.2734375,  0.8984375,  0.3984375],
        [0.25,       0.75,       0.125,      0.625,      0.21875,    0.71875,    0.09375,    0.59375,
         0.2421875,  0.7421875,  0.1171875,  0.6171875,  0.2109375,  0.7109375,  0.0859375,  0.5859375],
        [1.0,        0.5,        0.875,      0.375,      0.96875,    0.46875,    0.84375,    0.34375,
         0.9921875,  0.4921875,  0.8671875,  0.3671875,  0.9609375,  0.4609375,  0.8359375,  0.3359375],
    ], dtype=np.float32)

    PSX4x4 = np.array([
        [0.0625, 0.5625, 0.1875, 0.6875],
        [0.8125, 0.3125, 0.9375, 0.4375],
        [0.1875, 0.6875, 0.0625, 0.5625],
        [0.9375, 0.4375, 0.8125, 0.3125]
    ], dtype=np.float32)

    @staticmethod
    def get_threshold_matrix(mode: DitherMode, size: str = '4x4') -> np.ndarray:
        """Get a threshold matrix for a given dithering mode."""
        if mode == DitherMode.NONE:
            return np.ones((1, 1), dtype=np.float32)
        elif mode == DitherMode.BAYER:
            matrices = {
                '2x2': DitherUtils.BAYER2x2,
                '4x4': DitherUtils.BAYER4x4,
                '8x8': DitherUtils.BAYER8x8,
                '16x16': DitherUtils.BAYER16x16,
                'psx4x4': DitherUtils.PSX4x4,
                'psx': DitherUtils.PSX4x4
            }
            return matrices.get(size, DitherUtils.BAYER4x4)
        else:
            raise ValueError(f"Unsupported matrix mode: {mode}")

    @staticmethod
    def srgb_to_linear(c: np.ndarray) -> np.ndarray:
        low = (c <= 0.04045)
        out = np.empty_like(c, dtype=np.float32)
        out[low] = c[low] / 12.92
        out[~low] = ((c[~low] + 0.055) / 1.055) ** 2.4
        return out

    @staticmethod
    def linear_to_srgb(c: np.ndarray) -> np.ndarray:
        low = (c <= 0.0031308)
        out = np.empty_like(c, dtype=np.float32)
        out[low] = c[low] * 12.92
        out[~low] = 1.055 * (c[~low] ** (1.0 / 2.4)) - 0.055
        return out


# -------------------- ColorReducer --------------------

class ColorReducer:
    """
    Class that helps reduce an image to a smaller palette of colors.
    Includes median cut, k-means, uniform, etc.
    """

    @staticmethod
    def find_dominant_channel(colors: List[Tuple[int, int, int]]) -> int:
        rng = [0, 0, 0]
        for channel in range(3):
            vals = [c[channel] for c in colors]
            mn, mx = min(vals), max(vals)
            rng[channel] = mx - mn
        return rng.index(max(rng))

    @staticmethod
    def median_cut(colors: List[Tuple[int, int, int]], depth: int) -> List[Tuple[int, int, int]]:
        if depth <= 0 or len(colors) <= 1:
            if not colors:
                return [(0, 0, 0)]
            avg = tuple(int(sum(c) / len(c)) for c in zip(*colors))
            return [avg]
        channel = ColorReducer.find_dominant_channel(colors)
        colors.sort(key=lambda x: x[channel])
        mid = len(colors) // 2
        return (ColorReducer.median_cut(colors[:mid], depth - 1) +
                ColorReducer.median_cut(colors[mid:], depth - 1))

    @staticmethod
    def reduce_colors(image: Image.Image, num_colors: int,
                      mask: Optional[np.ndarray] = None) -> List[Tuple[int, int, int]]:
        """
        Reduces the given image to 'num_colors' using median-cut.

        mask: optional (H, W) boolean array selecting which pixels may
        contribute. Used to keep invisible pixels from shaping the palette.
        Falls back to the whole image if the mask selects nothing.
        """
        # Sort packed RGB values in NumPy. A Python set of RGB tuples can
        # consume hundreds of MB on a photograph and block Tk through the GIL.
        rgb = image if image.mode == 'RGB' else image.convert('RGB')
        packed = np.asarray(rgb.convert('RGBA')).view('<u4')[..., 0]
        if mask is not None and np.any(mask):
            packed = packed[mask]
        unique = np.unique(packed)
        colors = unique.view(np.uint8).reshape(-1, 4)[:, :3]
        if not len(colors):
            return [(0, 0, 0)]

        def split(group, count):
            if count == 1:
                return [tuple(map(int, group.mean(axis=0)))]
            # Proportional halves support non-power-of-two requests and
            # keep every bucket nonempty, even on flat or tiny images.
            channel = np.ptp(group, axis=0).argmax()
            ordered = group[group[:, channel].argsort(kind='stable')]
            left = count // 2
            mid = len(group) * left // count
            return split(ordered[:mid], left) + split(ordered[mid:], count - left)

        return split(colors, min(len(colors), max(1, num_colors)))

    @staticmethod
    def generate_kmeans_palette(img: Image.Image, num_colors: int,
                                random_state=42,
                                mask: Optional[np.ndarray] = None) -> List[Tuple[int, int, int]]:
        """
        K-means palette. mask: optional (H, W) boolean array selecting which
        pixels may contribute, so invisible pixels cannot claim a cluster.
        """
        arr = np.array(img.convert('RGB'))
        if mask is not None and np.any(mask):
            pix = arr[mask]
        else:
            pix = arr.reshape(-1, 3)
        if len(pix) > 10000:
            rng = np.random.default_rng(random_state)
            pix = pix[rng.choice(len(pix), 10000, replace=False)]
        unique = np.unique(pix, axis=0)
        if len(unique) <= num_colors:
            return [tuple(map(int, color)) for color in unique]
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=num_colors, random_state=random_state)
        km.fit(pix)
        return [tuple(map(int, center)) for center in km.cluster_centers_]

    @staticmethod
    def generate_uniform_palette(num_colors: int) -> List[Tuple[int, int, int]]:
        c = []
        cube = int(math.ceil(num_colors ** (1 / 3)))
        for r in range(cube):
            for g in range(cube):
                for b in range(cube):
                    if len(c) >= num_colors:
                        break
                    rr = int(r * 255 / (cube - 1)) if cube > 1 else 128
                    gg = int(g * 255 / (cube - 1)) if cube > 1 else 128
                    bb = int(b * 255 / (cube - 1)) if cube > 1 else 128
                    c.append((rr, gg, bb))
        return c[:num_colors]


# -------------------- Alpha / Transparency Helpers --------------------

# Modes that carry an alpha channel directly. Palettised images ('P') can also
# carry transparency, but via an info['transparency'] key rather than a band.
_ALPHA_MODES = ('RGBA', 'LA', 'PA')

# File extensions whose format can store an alpha channel. Anything outside this
# set is refused for images that actually have transparency, rather than being
# silently flattened.
ALPHA_CAPABLE_FORMATS = ('.png', '.webp', '.tiff', '.tif', '.gif')


def image_has_alpha_channel(image: Image.Image) -> bool:
    """
    True if the image *could* carry transparency, judged by mode alone.

    Cheap structural check - says nothing about whether any pixel is actually
    non-opaque. Use has_actual_transparency() for that.
    """
    return image.mode in _ALPHA_MODES or 'transparency' in image.info


def has_actual_transparency(image: Image.Image) -> bool:
    """
    True only if the image actually contains non-opaque pixels.

    A fully-opaque RGBA image returns False - being in RGBA mode is not itself
    transparency.

    Threshold is alpha < 255, deliberately wider than the alpha == 0 rule used
    to decide which pixels are real. This function gates code paths that cannot
    represent alpha *at all* (neural pixelization, JPEG export), so any alpha
    information counts, including the partial band of an anti-aliased edge.

    getextrema() is a C-level min/max over a single band, so this is cheap
    enough to call on every image load.
    """
    if not image_has_alpha_channel(image):
        return False
    rgba = image if image.mode == 'RGBA' else image.convert('RGBA')
    return rgba.getchannel('A').getextrema()[0] < 255


def split_alpha(image: Image.Image) -> Tuple[Image.Image, Optional[np.ndarray]]:
    """
    Split an image into (rgb_image, alpha_array).

    Returns alpha=None when the image has no alpha channel *or* is fully
    opaque, which lets callers keep the original RGB-only code path untouched
    for the overwhelmingly common case.

    Normalizes 'P'-with-transparency and 'LA' up to RGBA first, so palettised
    PNGs are handled the same as any other transparent image.
    """
    if not image_has_alpha_channel(image):
        return image.convert('RGB'), None
    rgba = image if image.mode == 'RGBA' else image.convert('RGBA')
    alpha = np.asarray(rgba.getchannel('A'), dtype=np.uint8)
    if alpha.min() == 255:
        # RGBA mode, but nothing is actually transparent.
        return rgba.convert('RGB'), None
    return rgba.convert('RGB'), alpha


def bleed_fill(rgb: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    """
    Replace the RGB of every non-opaque pixel with its nearest opaque
    neighbour's color.

    Transparent pixels carry arbitrary leftover RGB, and a hard discontinuity
    at the sprite edge reads as real detail to any algorithm that looks at a
    neighbourhood: the wavelet transform turns it into spurious high-frequency
    coefficients that ring back into visible pixels, halftone averages it into
    the ink color of every cell straddling the boundary, and the adaptive
    variance map spikes along it. Bleeding makes the transparent region locally
    continuous with the edge so those transforms see no edge at all.

    Returns rgb unchanged if there is nothing to fill or nothing to fill from.
    """
    if opaque.all() or not opaque.any():
        return rgb
    # distance_transform_edt reports the nearest *zero* element, so invert the
    # mask: zeros become the opaque pixels we want to sample from.
    _, indices = distance_transform_edt(
        ~opaque, return_distances=True, return_indices=True
    )
    iy, ix = indices
    out = rgb.copy()
    transparent = ~opaque
    out[transparent] = rgb[iy, ix][transparent]
    return out


# -------------------- Image Ditherer --------------------

class ImageDitherer:
    """
    Orchestrates color reduction (palette building) plus dithering (using a chosen strategy).
    """
    def __init__(self,
                 num_colors: int = 16,
                 dither_mode: Optional[DitherMode] = DitherMode.BAYER,
                 palette: Optional[List[Tuple[int, int, int]]] = None,
                 use_gamma: bool = False,
                 dither_params: Optional[Dict[str, Any]] = None):
        self.num_colors = num_colors
        self.dither_mode = dither_mode
        self.palette = palette
        self.use_gamma = use_gamma
        self.dither_params = dither_params or {}
    
    @staticmethod
    def get_mode_parameters(mode: DitherMode) -> Optional[Dict[str, Any]]:
        """Get parameter metadata for a specific dithering mode."""
        if mode in EXTRA_MODES:
            from ditherpie.experimental_modes import Strategy
            return Strategy.schema(mode.value)
        strategy_map = {
            DitherMode.BAYER: BayerDitherStrategy,
            DitherMode.HALFTONE: HalftoneDitherStrategy,
            DitherMode.POLKA_DOT: PolkaDotDitherStrategy,
            DitherMode.BLUE_NOISE: BlueNoiseDitherStrategy,
            DitherMode.INTERLEAVED_GRADIENT_NOISE: InterleavedGradientNoiseDitherStrategy,
            DitherMode.WAVELET: WaveletDitherStrategy,
            DitherMode.ADAPTIVE_VARIANCE: AdaptiveVarianceDitherStrategy,
            DitherMode.HYBRID: HybridDitherStrategy,
            DitherMode.ERROR_DIFFUSION: ErrorDiffusionDitherStrategy,
            DitherMode.OSTROMOUKHOV: OstromoukhovDitherStrategy,
        }
        strategy_class = strategy_map.get(mode)
        if strategy_class:
            return strategy_class.get_parameter_info()
        return None
    
    @staticmethod
    def mode_has_parameters(mode: DitherMode) -> bool:
        """Check if a dithering mode has configurable parameters."""
        return ImageDitherer.get_mode_parameters(mode) is not None

    def _get_dither_strategy(self, mode: DitherMode) -> BaseDitherStrategy:
        """Create the appropriate dithering strategy for the given mode."""
        # Map of modes to strategy classes
        if mode in EXTRA_MODES:
            from ditherpie.experimental_modes import Strategy
            return Strategy(mode.value, self.dither_params, self.use_gamma, getattr(self, 'frame_index', 0))
        strategy_classes = {
            DitherMode.NONE: NoDitherStrategy,
            DitherMode.BAYER: BayerDitherStrategy,
            DitherMode.BLUE_NOISE: BlueNoiseDitherStrategy,
            DitherMode.INTERLEAVED_GRADIENT_NOISE: InterleavedGradientNoiseDitherStrategy,
            DitherMode.POLKA_DOT: PolkaDotDitherStrategy,
            DitherMode.ERROR_DIFFUSION: ErrorDiffusionDitherStrategy,
            DitherMode.RIEMERSMA: RiemersmaDitherStrategy,
            DitherMode.WAVELET: WaveletDitherStrategy,
            DitherMode.ADAPTIVE_VARIANCE: AdaptiveVarianceDitherStrategy,
            DitherMode.PERCEPTUAL: PerceptualDitherStrategy,
            DitherMode.HYBRID: HybridDitherStrategy,
            DitherMode.HALFTONE: HalftoneDitherStrategy,
            DitherMode.OSTROMOUKHOV: OstromoukhovDitherStrategy,
        }
        
        strategy_class = strategy_classes.get(mode)
        if strategy_class is None:
            raise ValueError(f"Unrecognized DitherMode: {mode}")
        
        # Get parameter info and merge with user params
        param_info = strategy_class.get_parameter_info() if hasattr(strategy_class, 'get_parameter_info') else None
        
        if param_info:
            # Build settings from defaults + user overrides
            settings = {key: info['default'] for key, info in param_info.items()}
            settings.update(self.dither_params)
            return strategy_class(**settings)
        else:
            return strategy_class()

    def _snap_transparent(self, out_8: np.ndarray, rgb_original_8: np.ndarray,
                          opaque: np.ndarray, palette_arr: np.ndarray) -> np.ndarray:
        """
        Overwrite fully-transparent pixels with the nearest palette color to
        whatever RGB was hiding under them.

        Without this the output would keep its original under-alpha RGB, so a
        file described as an N-color image would in fact contain hundreds of
        colors - visible the moment anyone flattens, composites or color-counts
        it. Snapping (rather than zeroing) keeps the hidden data roughly shaped
        like the image, so flattening degrades gracefully instead of producing
        a black silhouette.

        Runs in the same color space the palette lives in, i.e. inside the
        gamma bracket, so the linear -> sRGB conversion applies to these pixels
        exactly as it does to the dithered ones.
        """
        transparent = ~opaque
        if not transparent.any():
            return out_8
        px = rgb_original_8[transparent].astype(np.float32)
        if self.use_gamma:
            px = np.clip(DitherUtils.srgb_to_linear(px / 255.0) * 255.0, 0, 255)
        _, idx = KDTree(palette_arr).query(px, k=1, workers=_query_workers(px))
        out_8[transparent] = palette_arr[idx]
        return out_8

    def apply_dithering(self, image: Image.Image) -> Image.Image:
        # Split alpha off up front. alpha is None both for images with no alpha
        # channel and for fully-opaque ones, in which case everything below
        # behaves exactly as it always has and an RGB image is returned.
        rgb_image, alpha = split_alpha(image)
        opaque = None if alpha is None else (alpha > 0)

        arr_srgb_8 = np.array(rgb_image, dtype=np.uint8)
        # Keep the un-bled original: the snap needs the RGB that was actually
        # under the alpha, not the bleed used to feed the dither.
        rgb_original_8 = arr_srgb_8
        if opaque is not None:
            arr_srgb_8 = bleed_fill(arr_srgb_8, opaque)

        # Public palettes are always sRGB, including palettes generated here.
        # Gamma only changes the working space used to choose palette colors.
        if self.palette is None:
            self.palette = ColorReducer.reduce_colors(rgb_image, self.num_colors,
                                                      mask=opaque)
        if self.use_gamma:
            arr_for_dith = DitherUtils.srgb_to_linear(
                arr_srgb_8.astype(np.float32) / 255.0
            ) * 255.0
        else:
            arr_for_dith = arr_srgb_8

        # Convert palette to appropriate color space
        palette_arr = np.array(self.palette, dtype=np.float32)
        if self.use_gamma:
            palette_01 = palette_arr / 255.0
            palette_lin_01 = DitherUtils.srgb_to_linear(palette_01)
            palette_arr = np.clip(palette_lin_01 * 255.0, 0, 255).astype(np.float32)
        
        h, w, _ = arr_for_dith.shape
        flat_pixels = arr_for_dith.reshape((-1, 3)).astype(np.float32)

        if not self.dither_mode:
            self.dither_mode = DitherMode.NONE

        strategy = self._get_dither_strategy(self.dither_mode)
        # Error-diffusing strategies use the mask to avoid quantizing invisible
        # pixels and to keep error from crossing the transparency boundary.
        # Pointwise ones ignore it; either way the snap below has the last word.
        if len(palette_arr) == 1:
            dithered_flat = np.broadcast_to(palette_arr, flat_pixels.shape).copy()
        else:
            dithered_flat = strategy.dither(flat_pixels, palette_arr, (h, w), mask=opaque)
        # Keep linear values as floats until the final sRGB encoding. Eight-bit
        # linear quantization destroys dark palette colors in particular.
        out_arr_lin_8 = dithered_flat.reshape((h, w, 3))

        if opaque is not None:
            out_arr_lin_8 = self._snap_transparent(
                out_arr_lin_8, rgb_original_8, opaque, palette_arr
            )

        if self.use_gamma:
            out_lin_01 = out_arr_lin_8.astype(np.float32) / 255.0
            out_srgb_01 = DitherUtils.linear_to_srgb(np.clip(out_lin_01, 0, 1))
            out_srgb_8 = np.rint(np.clip(out_srgb_01 * 255.0, 0, 255)).astype(np.uint8)
            result = Image.fromarray(out_srgb_8, 'RGB')
        else:
            result = Image.fromarray(out_arr_lin_8.astype(np.uint8), 'RGB')

        if alpha is None:
            return result
        # Original alpha copied through verbatim - never dithered, never
        # thresholded, never renormalized.
        result.putalpha(Image.fromarray(alpha, 'L'))
        return result
