"""Opt-in palette queries for exact 8-bit RGB. No mandatory torch import."""

from multiprocessing import current_process
import numpy as np


def query(points, tree, k):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    palette = torch.tensor(tree.data, dtype=torch.float32, device='cuda')
    bias = (palette * palette).sum(1)
    distances = np.empty((len(points), k), dtype=np.float64)
    indices = np.empty((len(points), k), dtype=np.intp)
    # Integer products and sums are exactly representable in float32.
    # Request an extra neighbor to identify all ambiguous palette choices.
    count = min(k + 1, len(palette))
    for i in range(0, len(points), 65536):
        part = points[i : i + 65536]
        x = torch.as_tensor(part, device='cuda', dtype=torch.float32)
        scores = torch.addmm(bias, x, palette.T, alpha=-2)
        scores, ids = scores.topk(count, largest=False, sorted=True)
        ties = (scores[:, 1:] == scores[:, :-1]).any(1).cpu().numpy()
        sl = slice(i, i + len(part))
        indices[sl] = ids[:, :k].cpu().numpy()
        squared = (scores[:, :k] + (x * x).sum(1, keepdim=True)).cpu().numpy()
        distances[sl] = np.sqrt(squared, dtype=np.float64)
        if ties.any():
            # Keep the original SciPy ordering, including ties at the cutoff.
            d, idx = tree.query(part[ties], k=list(range(1, k + 1)))
            indices[sl][ties] = idx
            distances[sl][ties] = d
    if k == 1:
        return distances[:, 0], indices[:, 0]
    return distances, indices


def optional_query(points, tree, k):
    if current_process().name != 'MainProcess' or not 2 <= len(tree.data) <= 256:
        return None
    for a in (points, tree.data):
        if a.min() < 0 or a.max() > 255 or not np.equal(a, np.rint(a)).all():
            return None
    try:
        return query(points, tree, k)
    except (ImportError, RuntimeError, OSError):
        return None
