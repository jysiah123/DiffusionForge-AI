"""DiffusionForge-AI: train a diffusion model from scratch and generate shapes.

Run:  python main.py            (full training, about a minute)
      python main.py --quick    (fast smoke test, lower quality)
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import SHAPE_NAMES, shape_points
from src.diffusion import DiffusionSchedule, sample, train
from src.evaluate import chamfer_distance
from src.model import NoisePredictor

COLORS = ["#AB0520", "#0C234B", "#E05260", "#378DBD"]  # cardinal / navy palette
RESULTS = Path("results")


def plot_generated(generated):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, points, name, color in zip(axes.flat, generated, SHAPE_NAMES, COLORS):
        ax.scatter(points[:, 0], points[:, 1], s=4, c=color, alpha=0.7)
        ax.set_title(f"generated: {name}", fontsize=13)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("DiffusionForge-AI: shapes generated from pure noise", fontsize=15)
    fig.tight_layout()
    fig.savefig(RESULTS / "generated_shapes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reverse_process(snapshots):
    timesteps = sorted(snapshots, reverse=True)
    fig, axes = plt.subplots(1, len(timesteps), figsize=(3 * len(timesteps), 3.2))
    for ax, t in zip(axes, timesteps):
        points = snapshots[t]
        ax.scatter(points[:, 0], points[:, 1], s=3, c="#AB0520", alpha=0.6)
        ax.set_title("pure noise" if t == max(timesteps) else f"t = {t}", fontsize=12)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Reverse diffusion: noise becomes a heart", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(RESULTS / "reverse_process.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss(losses):
    window = 100
    smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(smoothed, c="#0C234B")
    ax.set_xlabel("training step"); ax.set_ylabel("noise-prediction MSE")
    ax.set_title("Training loss (100-step moving average)")
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "training_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train DiffusionForge-AI")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="1500 steps, for a fast test")
    args = parser.parse_args()
    steps = 1500 if args.quick else args.steps

    rng = np.random.default_rng(args.seed)
    schedule = DiffusionSchedule(timesteps=200)
    model = NoisePredictor(hidden=128, depth=3, rng=rng)

    print(f"Training diffusion model ({steps} steps, pure NumPy)...")
    start = time.time()
    losses = train(model, schedule, steps=steps, rng=rng)
    print(f"Training done in {time.time() - start:.0f}s. Generating shapes...")

    RESULTS.mkdir(exist_ok=True)
    generated = [sample(model, schedule, label, 1500, rng=rng)[0]
                 for label in range(len(SHAPE_NAMES))]
    _, snapshots = sample(model, schedule, 2, 1200, rng=rng,
                          snapshot_timesteps=(199, 150, 100, 50, 0))

    print("\nChamfer distance to true shape (lower = better):")
    metrics = {}
    for label, name in enumerate(SHAPE_NAMES):
        reference = shape_points(label, 1000, rng)
        score = chamfer_distance(generated[label][:1000], reference)
        baseline = chamfer_distance(rng.normal(size=(1000, 2)), reference)
        metrics[name] = {"chamfer": round(score, 4),
                         "gaussian_baseline": round(baseline, 4),
                         "improvement_x": round(baseline / score, 1)}
        print(f"  {name:<7} model {score:.4f}   random noise {baseline:.4f}"
              f"   ({baseline / score:.1f}x better)")

    plot_generated(generated)
    plot_reverse_process(snapshots)
    plot_loss(losses)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nSaved plots + metrics to results/")


if __name__ == "__main__":
    main()
