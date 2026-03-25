"""European option pricing via Monte Carlo simulation."""

import numpy as np

from src.gbm_simulator import simulate_gbm


def mc_call_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int = 10_000,
    n_steps: int = 252,
    seed: int = 42,
) -> dict:
    """Price a European call option via Monte Carlo simulation.

    Generates GBM paths internally, computes discounted payoffs,
    and returns the price with a 95 % confidence interval.

    Args:
        S0: Current stock price.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        sigma: Annualised volatility.
        T: Time to maturity in years.
        n_paths: Number of Monte Carlo paths. Defaults to 10 000.
        n_steps: Number of time steps per path. Defaults to 252.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        Dictionary with keys ``mc_price``, ``std_error``,
        ``ci_lower``, and ``ci_upper`` (95 % confidence interval).

    Raises:
        ValueError: If ``sigma <= 0``, ``T <= 0``, or ``n_paths < 100``.
    """
    # ── Input validation ─────────────────────────────────────────────
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if T <= 0:
        raise ValueError(f"T (time to maturity) must be positive, got {T}")
    if n_paths < 100:
        raise ValueError(
            f"n_paths must be at least 100 for meaningful results, got {n_paths}"
        )

    # 1. Simulate paths  →  shape (n_paths, n_steps + 1)
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_paths, seed)

    # 2. Terminal prices (last column)
    S_T = paths[:, -1]

    # 3. Call payoffs
    payoffs = np.maximum(S_T - K, 0)

    # 4. Discounted statistics
    discount = np.exp(-r * T)
    mc_price = float(discount * np.mean(payoffs))
    std_error = float(discount * np.std(payoffs) / np.sqrt(n_paths))

    # 5. 95 % confidence interval  (mean ± 1.96 * SE)
    ci_lower = float(mc_price - 1.96 * std_error)
    ci_upper = float(mc_price + 1.96 * std_error)

    return {
        "mc_price": mc_price,
        "std_error": std_error,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def monte_carlo_call_price(
    simulated_prices: np.ndarray, K: float, r: float, T: float
) -> dict:
    """Price a European call from pre-generated Monte Carlo terminal prices.

    Args:
        simulated_prices: Array of shape ``(n_steps + 1, n_simulations)``.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        T: Time to maturity in years.

    Returns:
        Dictionary with keys ``price``, ``std_error``, and ``payoffs``.
    """
    terminal_prices = simulated_prices[-1]
    payoffs = np.maximum(terminal_prices - K, 0)
    discounted = np.exp(-r * T) * payoffs
    price = np.mean(discounted)
    std_error = np.std(discounted) / np.sqrt(len(discounted))
    return {"price": float(price), "std_error": float(std_error), "payoffs": payoffs}


def monte_carlo_put_price(
    simulated_prices: np.ndarray, K: float, r: float, T: float
) -> dict:
    """Price a European put from pre-generated Monte Carlo terminal prices.

    Args:
        simulated_prices: Array of shape ``(n_steps + 1, n_simulations)``.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        T: Time to maturity in years.

    Returns:
        Dictionary with keys ``price``, ``std_error``, and ``payoffs``.
    """
    terminal_prices = simulated_prices[-1]
    payoffs = np.maximum(K - terminal_prices, 0)
    discounted = np.exp(-r * T) * payoffs
    price = np.mean(discounted)
    std_error = np.std(discounted) / np.sqrt(len(discounted))
    return {"price": float(price), "std_error": float(std_error), "payoffs": payoffs}
