"""The noise-prediction network: an MLP with manual backpropagation and Adam.

No PyTorch, no TensorFlow, no autograd. Every gradient below is derived and
coded by hand, including the SiLU activation derivative.
"""
import numpy as np

TIME_EMBED_DIM = 16
NUM_SHAPES = 4
INPUT_DIM = 2 + TIME_EMBED_DIM + NUM_SHAPES  # noisy point + time + shape label


def timestep_embedding(t: np.ndarray, dim: int = TIME_EMBED_DIM) -> np.ndarray:
    """Sinusoidal embedding so the network knows how noisy its input is."""
    half = dim // 2
    freqs = np.exp(-np.log(10000) * np.arange(half) / half)
    args = t[:, None] * freqs[None, :]
    return np.hstack([np.sin(args), np.cos(args)])


def featurize(points: np.ndarray, t: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Build network inputs from noisy points, timesteps, and shape labels."""
    one_hot = np.eye(NUM_SHAPES)[labels]
    return np.hstack([points, timestep_embedding(t), one_hot])


class NoisePredictor:
    """MLP that predicts the noise epsilon added to a point: eps_theta(x_t, t, label)."""

    def __init__(self, hidden: int = 128, depth: int = 3, rng=None):
        rng = rng or np.random.default_rng(0)
        dims = [INPUT_DIM] + [hidden] * depth + [2]
        self.W = [rng.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1]))
                  for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        # Adam optimizer state
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.step_count = 0
        self._activations = []
        self._pre_activations = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._activations = [x]
        self._pre_activations = []
        h = x
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]
            self._pre_activations.append(z)
            h = z / (1 + np.exp(-z))  # SiLU activation
            self._activations.append(h)
        return h @ self.W[-1] + self.b[-1]

    def train_step(self, x: np.ndarray, target_noise: np.ndarray, lr: float) -> float:
        """One gradient step on the epsilon-prediction MSE loss. Returns the loss."""
        prediction = self.forward(x)
        error = prediction - target_noise
        loss = float(np.mean(error ** 2))

        grad = 2 * error / error.size
        grad_W = [None] * len(self.W)
        grad_b = [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            grad_W[i] = self._activations[i].T @ grad
            grad_b[i] = grad.sum(axis=0)
            if i > 0:
                grad = grad @ self.W[i].T
                z = self._pre_activations[i - 1]
                sigmoid = 1 / (1 + np.exp(-z))
                silu_derivative = sigmoid * (1 + z * (1 - sigmoid))
                grad = grad * silu_derivative

        self.step_count += 1
        for params, grads, m, v in [(self.W, grad_W, self.mW, self.vW),
                                    (self.b, grad_b, self.mb, self.vb)]:
            for i in range(len(params)):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                m_hat = m[i] / (1 - 0.9 ** self.step_count)
                v_hat = v[i] / (1 - 0.999 ** self.step_count)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return loss
