# DiffusionForge-AI

**A conditional diffusion model (DDPM) built from scratch in pure NumPy** — no
PyTorch, no TensorFlow, no autograd. It learns to turn pure Gaussian noise
into a requested shape: circle, star, heart, or spiral.

This is the same family of math behind modern image generators, implemented
in 2D so every equation is visible and every gradient is derived by hand.

![Generated shapes](results/generated_shapes.png)

## Results

Generated points vs. the true shape distribution, measured by symmetric
Chamfer distance (lower is better). The baseline is what you get by
"generating" random Gaussian noise with no model at all.

| Shape  | DiffusionForge | Random noise baseline | Improvement |
|--------|---------------:|----------------------:|------------:|
| Circle | 0.0118 | 0.3232 | 27.4x |
| Star   | 0.0264 | 0.3149 | 11.9x |
| Heart  | 0.0164 | 0.3103 | 18.9x |
| Spiral | 0.0259 | 0.3717 | 14.3x |

![Reverse diffusion process](results/reverse_process.png)

## How it works

**Forward process.** Clean points `x_0` are gradually destroyed over
`T = 200` steps by adding Gaussian noise. Thanks to the reparameterization
trick, any noise level can be sampled in closed form:

```
q(x_t | x_0) = N( sqrt(alpha_bar_t) * x_0,  (1 - alpha_bar_t) * I )
```

**Training.** A neural network `eps_theta(x_t, t, label)` learns to predict
the exact noise that was added, minimizing:

```
L = E[ || epsilon - eps_theta(x_t, t, label) ||^2 ]
```

The network is a 3-hidden-layer MLP (128 units, SiLU activations) with a
sinusoidal timestep embedding and a one-hot shape label, trained with a
hand-coded Adam optimizer and manual backpropagation.

**Generation.** Start from pure noise and run the learned reverse process
200 steps, removing a little predicted noise at a time, until a shape
condenses out of the noise:

```
x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta(x_t, t, label))
          + sqrt(beta_t) * z
```

## Run it

```bash
pip install -r requirements.txt
python main.py            # full training, about a minute
python main.py --quick    # fast smoke test
python -m unittest discover -s tests -v
```

Outputs land in `results/`: generated shapes, the reverse-process
visualization, the training-loss curve, and `metrics.json`.

## Project structure

```
main.py              train, generate, evaluate, plot
src/data.py          shape distributions (circle, star, heart, spiral)
src/model.py         noise-prediction MLP, manual backprop + Adam
src/diffusion.py     beta schedule, forward noising, training, sampling
src/evaluate.py      Chamfer distance evaluation
tests/               unit tests
```

## Experiments to try

- Add a fifth shape (try a crescent or the letter "A") in `src/data.py`
- Swap the linear beta schedule for a cosine schedule and compare Chamfer scores
- Train longer / wider and watch the spiral — the hardest shape — sharpen
- Remove the shape label and see what the unconditional model generates

## Honest limitations

This is a 2D toy version of diffusion: real image models use U-Nets,
classifier-free guidance, and billions of parameters. The point here is that
the core probabilistic machinery — forward process, epsilon prediction,
reverse sampling — is implemented correctly from the paper's equations, with
nothing hidden inside a framework.

## Reference

Ho, Jain & Abbeel (2020), *Denoising Diffusion Probabilistic Models*,
NeurIPS 2020. https://arxiv.org/abs/2006.11239

## License

MIT
