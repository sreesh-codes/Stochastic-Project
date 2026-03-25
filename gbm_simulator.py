"""Geometric Brownian Motion simulator for Monte Carlo price paths."""

import numpy as np


def simulate_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int = 42,
) -> np.ndarray:
    """Simulate stock price paths using Geometric Brownian Motion.

    Uses the exact discretisation::

        S_{t+dt} = S_t * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)

    where ``Z ~ N(0, 1)``.

    Args:
        S0: Initial stock price.
        r: Risk-free interest rate (annualised).
        sigma: Annualised volatility.
        T: Time to maturity in years.
        n_steps: Number of time steps per path.
        n_paths: Number of Monte Carlo paths to simulate.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        numpy array of shape ``(n_paths, n_steps + 1)``.
        Column 0 is ``S0`` for all paths.
    """
    np.random.seed(seed)

    dt = T / n_steps
    prices = np.zeros((n_paths, n_steps + 1))
    prices[:, 0] = S0

    Z = np.random.standard_normal((n_paths, n_steps))

    for t in range(1, n_steps + 1):
        prices[:, t] = prices[:, t - 1] * np.exp(
            (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[:, t - 1]
        )

    return prices
