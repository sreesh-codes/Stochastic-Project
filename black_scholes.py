"""Closed-form Black-Scholes pricing and Greeks for European options."""

import numpy as np
from scipy.stats import norm


def _validate_inputs(sigma: float, T: float) -> None:
    """Raise ValueError if sigma or T are non-positive."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if T <= 0:
        raise ValueError(f"T (time to maturity) must be positive, got {T}")


def bs_call_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """Black-Scholes closed-form price for a European call option.

    Args:
        S0: Current stock price.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        sigma: Annualised volatility.
        T: Time to maturity in years.

    Returns:
        Call option price.

    Raises:
        ValueError: If ``sigma <= 0`` or ``T <= 0``.
    """
    _validate_inputs(sigma, T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def bs_put_price(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """Black-Scholes closed-form price for a European put option.

    Args:
        S0: Current stock price.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        sigma: Annualised volatility.
        T: Time to maturity in years.

    Returns:
        Put option price.

    Raises:
        ValueError: If ``sigma <= 0`` or ``T <= 0``.
    """
    _validate_inputs(sigma, T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1))


def bs_greeks(S0: float, K: float, r: float, sigma: float, T: float) -> dict:
    """Compute the Black-Scholes Greeks for a European call option.

    Args:
        S0: Current stock price.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        sigma: Annualised volatility.
        T: Time to maturity in years.

    Returns:
        Dictionary with keys ``delta``, ``gamma``, ``vega``, and
        ``theta`` (expressed per trading day).

    Raises:
        ValueError: If ``sigma <= 0`` or ``T <= 0``.
    """
    _validate_inputs(sigma, T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    delta = float(norm.cdf(d1))
    gamma = float(norm.pdf(d1) / (S0 * sigma * np.sqrt(T)))
    vega = float(S0 * norm.pdf(d1) * np.sqrt(T))

    # Annual theta converted to per-day (÷ 252)
    theta_annual = (
        -(S0 * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * norm.cdf(d2)
    )
    theta = float(theta_annual / 252)

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
    }
