"""Synthetic 2D shape distributions used as the diffusion model's data.

Each shape is a probability distribution over (x, y) points. The model never
sees a picture of a shape -- it only sees individual noisy points and must
learn the distribution well enough to generate new points from pure noise.
"""
import numpy as np

SHAPE_NAMES = ["circle", "star", "heart", "spiral"]


def shape_points(shape_id: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n clean points from one shape distribution."""
    if shape_id == 0:  # circle
        angle = rng.uniform(0, 2 * np.pi, n)
        radius = 0.8 + rng.normal(0, 0.02, n)
        return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])

    if shape_id == 1:  # five-pointed star outline
        vertices = []
        for i in range(10):
            angle = np.pi / 2 + i * np.pi / 5
            radius = 0.9 if i % 2 == 0 else 0.38
            vertices.append([radius * np.cos(angle), radius * np.sin(angle)])
        vertices = np.array(vertices)
        segment = rng.integers(0, 10, n)
        u = rng.uniform(0, 1, n)[:, None]
        points = vertices[segment] * (1 - u) + vertices[(segment + 1) % 10] * u
        return points + rng.normal(0, 0.015, points.shape)

    if shape_id == 2:  # heart (classic parametric curve)
        t = rng.uniform(0, 2 * np.pi, n)
        x = 16 * np.sin(t) ** 3
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        points = np.column_stack([x, y]) / 17.0
        points[:, 1] += 0.05
        return points + rng.normal(0, 0.015, points.shape)

    # spiral
    t = rng.uniform(0, 1, n)
    angle = 3 * np.pi * t
    radius = 0.10 + 0.70 * t
    points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    return points + rng.normal(0, 0.015, points.shape)


def sample_batch(n: int, rng: np.random.Generator):
    """Sample a mixed batch of clean points and their shape labels."""
    labels = rng.integers(0, len(SHAPE_NAMES), n)
    points = np.zeros((n, 2))
    for shape_id in range(len(SHAPE_NAMES)):
        mask = labels == shape_id
        if mask.any():
            points[mask] = shape_points(shape_id, int(mask.sum()), rng)
    return points, labels
