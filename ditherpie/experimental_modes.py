"""Additional palette strategies. All paths return original palette entries."""

from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import cKDTree

from ditherpie.color_tools import coordinates


RANK = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])


@lru_cache(maxsize=8)
def void_cluster(seed, size=32):
    """Rank a periodic mask by removing clusters and filling voids."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(size * size, bool)
    mask[rng.choice(mask.size, mask.size // 10, replace=False)] = True
    mask = mask.reshape(size, size)

    def candidate(bits, remove):
        density = gaussian_filter(bits.astype(float), 1.5, mode='wrap')
        return (
            np.where(bits, density, -np.inf).argmax()
            if remove
            else np.where(bits, np.inf, density).argmin()
        )

    for _ in range(mask.size):
        old = candidate(mask, True)
        mask.flat[old] = False
        new = candidate(mask, False)
        mask.flat[new] = True
        if old == new:
            break
    ranks = np.empty(mask.shape)
    sparse = mask.copy()
    for rank in reversed(range(mask.sum())):
        idx = candidate(sparse, True)
        sparse.flat[idx] = False
        ranks.flat[idx] = rank
    for rank in range(mask.sum(), mask.size):
        idx = candidate(mask, False)
        mask.flat[idx] = True
        ranks.flat[idx] = rank
    return (ranks + 0.5) / mask.size


def dot_diffusion(pixels, colors, shape, mask):
    h, w = shape
    work = pixels.copy().reshape(h, w, 3)
    tree = cKDTree(colors)
    order = np.tile(RANK, ((h + 3) // 4, (w + 3) // 4))[:h, :w].copy()
    if mask is not None:
        order[~mask] = -1
    for rank in range(16):
        y, x = np.where(order == rank)
        before = work[y, x]
        after = colors[tree.query(before)[1]]
        work[y, x] = after
        targets = []
        weights = np.zeros(len(x))
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            yy, xx = y + dy, x + dx
            valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            valid[valid] = order[yy[valid], xx[valid]] > rank
            weight = 1 if dx and dy else 2
            weights[valid] += weight
            targets.append((yy[valid], xx[valid], valid, weight))
        error = (before - after) / np.maximum(weights[:, None], 1)
        for yy, xx, valid, weight in targets:
            work[yy, xx] += error[valid] * weight
    return work.reshape(-1, 3)


def mix(p, colors, nearest, rank):
    """Yliluoma-style two-color plans, bounded to the six closest candidates."""
    score = ((colors[nearest[:, 0]] - p) ** 2).sum(1)
    result = nearest[:, 0].copy()
    for a, b in combinations(nearest.T, 2):
        delta = colors[b] - colors[a]
        norm = (delta**2).sum(1)
        ratio = (
            np.rint(np.clip(((p - colors[a]) * delta).sum(1) / np.maximum(norm, 1e-9), 0, 1) * 16) / 16
        )
        cost = ((colors[a] + ratio[:, None] * delta - p) ** 2).sum(1) + 0.08 * norm * ratio * (1 - ratio)
        use = cost < score
        score[use] = cost[use]
        result[use] = np.where(rank < ratio, b, a)[use]
    return result


def knoll(p, colors, tree, rank):
    error = np.zeros_like(p)
    plan = []
    for _ in range(16):
        idx = tree.query(p + error * 0.75)[1]
        plan.append(idx)
        error += p - colors[idx]
    plan = np.stack(plan, axis=1)
    light = colors @ [0.2126, 0.7152, 0.0722]
    order = light[plan].argsort(axis=1, kind='stable')
    rows = np.arange(len(p))
    return plan[rows, order[rows, (rank * 16).astype(int)]]


class Strategy:
    def __init__(self, mode, settings, linear, frame):
        self.mode = mode
        self.settings = settings
        self.linear = linear
        self.frame = frame

    @staticmethod
    def schema(name):
        if name == 'color_match':
            return {
                'space': dict(
                    type='choice',
                    default='OKLab',
                    label='Matching space',
                    choices=['RGB', 'Linear RGB', 'CIELAB', 'OKLab'],
                )
            }
        if name == 'void_cluster':
            return {'seed': dict(type='int', min=0, max=9999, default=42, label='Seed')}
        if name == 'temporal':
            return {
                'strength': dict(type='float', min=0, max=1, default=0.5, label='Temporal variation')
            }
        return None

    def dither(self, pixels, palette_arr, image_size, mask=None):
        h, w = image_size
        colors = palette_arr
        if self.mode == 'dot_diffusion':
            return dot_diffusion(pixels, colors, image_size, mask)
        if self.mode == 'color_match':
            from ditherpie.dithering_lib import DitherUtils

            space = self.settings.get('space', 'OKLab')

            def convert(values):
                if self.linear:
                    values = DitherUtils.linear_to_srgb(values / 255) * 255
                return coordinates(values, space)

            tree = cKDTree(convert(colors))
            result = np.empty_like(pixels)
            for i in range(0, len(pixels), 65536):
                part = pixels[i : i + 65536]
                result[i : i + len(part)] = colors[tree.query(convert(part))[1]]
            return result
        tree = cKDTree(colors)
        matrix = (RANK + 0.5) / 16
        if self.mode == 'void_cluster':
            matrix = void_cluster(self.settings.get('seed', 42))
        if self.mode == 'clustered':
            y, x = np.indices((8, 8))
            matrix = (
                ((x - 3.5) ** 2 + (y - 3.5) ** 2).ravel().argsort(kind='stable').argsort().reshape(8, 8)
                + 0.5
            ) / 64
        if self.mode == 'temporal':
            matrix = (matrix + self.frame * 0.61803398875 * self.settings.get('strength', 0.5)) % 1
        if self.mode == 'structure':
            lum = pixels.reshape(h, w, 3) @ [0.2126, 0.7152, 0.0722]
            edge = np.hypot(sobel(lum, 0), sobel(lum, 1)).ravel()
        out = np.empty_like(pixels)
        for i in range(0, len(pixels), 32768):
            p = pixels[i : i + 32768]
            y, x = np.divmod(np.arange(i, i + len(p)), w)
            rank = matrix[y % len(matrix), x % len(matrix)]
            if self.mode == 'knoll':
                idx = knoll(p, colors, tree, rank)
            elif self.mode == 'yliluoma':
                idx = mix(p, colors, tree.query(p, k=min(len(colors), 6))[1], rank)
            else:
                dist, nn = tree.query(p, k=2)
                factor = dist[:, 0] / np.maximum(1e-9, dist.sum(1))
                if self.mode == 'structure':
                    factor *= np.exp(-edge[i : i + len(p)] / 180)
                idx = np.where(factor > rank, nn[:, 1], nn[:, 0])
            out[i : i + len(p)] = colors[idx]
        return out
