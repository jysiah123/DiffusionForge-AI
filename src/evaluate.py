"""Evaluation: how close are generated points to the true shape distribution?"""
import numpy as np


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer distance between two point sets (lower is better).

    For every point in each set, distance to the nearest point in the other
    set, averaged both ways. A perfect generator scores near the noise level
    of the data itself (~0.01-0.02 here).
    """
    distances = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))
    return float(0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean()))
