"""Unit tests. Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import SHAPE_NAMES, sample_batch, shape_points
from src.diffusion import DiffusionSchedule, sample
from src.evaluate import chamfer_distance
from src.model import INPUT_DIM, NoisePredictor, featurize


class TestData(unittest.TestCase):
    def test_shapes_are_bounded(self):
        rng = np.random.default_rng(0)
        for shape_id in range(len(SHAPE_NAMES)):
            points = shape_points(shape_id, 500, rng)
            self.assertEqual(points.shape, (500, 2))
            self.assertLess(np.abs(points).max(), 1.2)

    def test_batch_labels(self):
        points, labels = sample_batch(256, np.random.default_rng(0))
        self.assertEqual(points.shape, (256, 2))
        self.assertTrue(set(labels) <= set(range(len(SHAPE_NAMES))))


class TestDiffusion(unittest.TestCase):
    def test_alpha_bars_decrease(self):
        schedule = DiffusionSchedule()
        self.assertTrue(np.all(np.diff(schedule.alpha_bars) < 0))
        self.assertLess(schedule.alpha_bars[-1], 0.2)  # ends near pure noise

    def test_add_noise_at_final_step_is_mostly_noise(self):
        schedule = DiffusionSchedule()
        rng = np.random.default_rng(0)
        x0 = np.ones((1000, 2))
        x_t = schedule.add_noise(x0, np.full(1000, schedule.T - 1),
                                 rng.normal(size=(1000, 2)))
        self.assertLess(abs(x_t.mean()), 0.45)

    def test_featurize_shape(self):
        features = featurize(np.zeros((8, 2)), np.zeros(8, dtype=int),
                             np.zeros(8, dtype=int))
        self.assertEqual(features.shape, (8, INPUT_DIM))

    def test_sample_shape(self):
        rng = np.random.default_rng(0)
        model = NoisePredictor(hidden=32, depth=2, rng=rng)
        points, snapshots = sample(model, DiffusionSchedule(), 0, 50, rng=rng,
                                   snapshot_timesteps=(199, 0))
        self.assertEqual(points.shape, (50, 2))
        self.assertEqual(set(snapshots), {199, 0})


class TestEvaluate(unittest.TestCase):
    def test_chamfer_of_identical_sets_is_zero(self):
        points = np.random.default_rng(0).normal(size=(100, 2))
        self.assertAlmostEqual(chamfer_distance(points, points), 0.0)


if __name__ == "__main__":
    unittest.main()
