"""DDPM diffusion process: forward noising, training, and reverse sampling.

Implements Ho, Jain & Abbeel (2020), "Denoising Diffusion Probabilistic
Models", from the equations:

  Forward:  q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) I)
  Loss:     E[ || epsilon - eps_theta(x_t, t, label) ||^2 ]
  Reverse:  x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t)
                       * eps_theta(x_t, t, label)) + sqrt(beta_t) * z
"""
import numpy as np

from src.data import sample_batch
from src.model import NoisePredictor, featurize


class DiffusionSchedule:
    """Linear beta schedule over T diffusion timesteps."""

    def __init__(self, timesteps: int = 200, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.T = timesteps
        self.betas = np.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = np.cumprod(self.alphas)

    def add_noise(self, x0, t, noise):
        """Sample x_t directly from x_0 in closed form (the reparameterization trick)."""
        return (np.sqrt(self.alpha_bars[t])[:, None] * x0
                + np.sqrt(1 - self.alpha_bars[t])[:, None] * noise)


def train(model: NoisePredictor, schedule: DiffusionSchedule, steps: int = 8000,
          batch_size: int = 512, rng=None, log_every: int = 1000):
    """Train the noise predictor. Returns the per-step loss history."""
    rng = rng or np.random.default_rng(0)
    losses = []
    for step in range(steps):
        x0, labels = sample_batch(batch_size, rng)
        t = rng.integers(0, schedule.T, batch_size)
        noise = rng.normal(size=x0.shape)
        x_t = schedule.add_noise(x0, t, noise)

        # Cosine learning-rate decay from 2e-3 to 1e-4.
        lr = 1e-4 + 1.9e-3 * 0.5 * (1 + np.cos(np.pi * step / steps))
        loss = model.train_step(featurize(x_t, t, labels), noise, lr)
        losses.append(loss)
        if log_every and (step % log_every == 0 or step == steps - 1):
            recent = np.mean(losses[-100:])
            print(f"  step {step:>5}/{steps}  loss {recent:.4f}")
    return losses


def sample(model: NoisePredictor, schedule: DiffusionSchedule, label: int, n: int,
           rng=None, snapshot_timesteps=()):
    """Generate n points of one shape by reversing the diffusion from pure noise.

    Returns the final points, plus a dict of intermediate snapshots if requested.
    """
    rng = rng or np.random.default_rng(0)
    x = rng.normal(size=(n, 2))  # start from pure Gaussian noise
    labels = np.full(n, label)
    snapshots = {}
    for t in reversed(range(schedule.T)):
        t_batch = np.full(n, t)
        predicted_noise = model.forward(featurize(x, t_batch, labels))
        mean = (x - schedule.betas[t] / np.sqrt(1 - schedule.alpha_bars[t])
                * predicted_noise) / np.sqrt(schedule.alphas[t])
        if t > 0:
            x = mean + np.sqrt(schedule.betas[t]) * rng.normal(size=x.shape)
        else:
            x = mean
        if t in snapshot_timesteps:
            snapshots[t] = x.copy()
    return x, snapshots
